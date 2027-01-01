"""Full decoder lowering, physical bindings and optional Apple10 differential tests."""
import ast
from collections import Counter
from dataclasses import replace
from pathlib import Path
import platform
import sys

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block, mixing_block

from selkie.models.synthetic import sparse_decoder, shortlist_decoder
from selkie import (
    DEFAULT_REGISTRY, EmitterEntry, OpKind, Qwen4Config, VerificationError,
    compile_model_metal4, fuse_model, llama3_8b,
    materialize_model_metal4_plan, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp,
    register_emitter, register_epoch_pass, verify_fused_graph,
)
from selkie import dsl
from selkie.backends.metal4.qwen4_plan import build_qwen4_execution_plans
from selkie.cli import _imports
from selkie.lower.execution_plan import BarrierKind, LaunchNode, StorageClass, verify_execution_plan

_MODELS = (qwen4_35b_a3b, qwen4_mtp, sparse_decoder, shortlist_decoder, llama3_8b, qwen3_30b_a3b)


@pytest.fixture(scope="module")
def tiny_qwen():
    return qwen4_35b_a3b(Qwen4Config.tiny())


def _check_plans(compiled):
    assert compiled.plans
    for plan in compiled.plans:
        verify_execution_plan(plan)
        assert plan.kernels and all(k.msl_source for k in plan.kernels)


def _scratch(compiled):
    return sum(s.nbytes for s in compiled.slots if s.storage is StorageClass.SCRATCH_TEMP)


@pytest.mark.parametrize("builder", _MODELS)
def test_full_decoders_and_anonymous_lowering(builder):
    model = builder()
    graph = fuse_model(model, ar_inplace=True)
    verify_fused_graph(graph)
    assert sorted(i for f in graph.ops for i in f.member_indices) == list(range(len(model.ops)))
    direct = compile_model_metal4(model)
    hybrid = compile_model_metal4(model, mode="hybrid_icb4")
    for compiled in (direct, hybrid):
        _check_plans(compiled)
        assert replace(compiled.graph, cache_pressure=None) == graph
        assert compiled.graph.cache_pressure is not None
        verify_fused_graph(compiled.graph)
        assert _scratch(compiled) < 8 * 1024**2
    renamed = replace(model, name="anon_opaque_model_99")
    anonymous = compile_model_metal4(renamed)
    assert anonymous.graph == replace(direct.graph, model=renamed)
    assert anonymous.named_plans == direct.named_plans
    if builder is qwen4_35b_a3b:
        ar = direct.execution_plan
        reference = build_qwen4_execution_plans(Qwen4Config()).named_plans["target_ar"][0]
        assert sum(isinstance(op, LaunchNode) for e in ar.epochs for op in e.ops) == 616
        assert sum(e.pre_barrier != BarrierKind.NONE for e in ar.epochs) == 615
        assert len(ar.kernels) == 23 and [s.kind for s in ar.segments] == ["direct"]
        assert ar.kernels == reference.kernels and ar.epochs == reference.epochs
    if builder in (sparse_decoder, shortlist_decoder, llama3_8b, qwen3_30b_a3b):
        prefix = "selkie_shortlist_lm_head" if builder is shortlist_decoder else "selkie_lm_head"
        entries = {k.entry_name for k in direct.execution_plan.kernels}
        assert {prefix + "_panel", prefix + "_reduce"} <= entries
        assert any(s.kind == "icb" for s in hybrid.execution_plan.segments)
    if builder is sparse_decoder:
        visits = Counter(v.shared_pack_id for v in model.visits)
        assert len(model.visits) == 48 and len(visits) == 48
        assert set(visits.values()) == {1}
        expected = [key for p in model.weight_packs for w in p.weights
                    for key in direct.weight_descs[w.name].slot_names]
        actual = [s.name for s in direct.slots if s.storage is StorageClass.WEIGHT_RO]
        assert len(actual) == len(set(actual)) and set(actual) == set(expected)


def test_all_standalone_emitters():
    patterns = {p for e in DEFAULT_REGISTRY.entries if e.priority == 10 for p in e.patterns}
    inference_ops = set(OpKind) - {OpKind.CustomOp}
    assert len(inference_ops) == 23
    assert {"op:" + k.value for k in inference_ops} <= patterns
    seen = set()
    for model in (qwen4_35b_a3b(Qwen4Config.tiny()), qwen4_mtp(Qwen4Config.tiny()),
                  stencil_block(), mixing_block(), shortlist_decoder(tiny=True), _tiny_decoder("llama"),
                  _tiny_decoder("qwen3"), _micro_model()):
        compiled = compile_model_metal4(model, enabled_rules=())
        _check_plans(compiled)
        assert all(f.pattern in patterns and len(f.ops) == 1 for f in compiled.graph.ops)
        seen.update(op.op for op in model.ops)
        assert compiled.requires_features == any("features" in op.inputs for op in model.pre_ops)
    assert seen == inference_ops


def test_shortlist_scratch_and_debug():
    for tiny in (False, True):
        model = shortlist_decoder(tiny=tiny)
        narrow = compile_model_metal4(model, debug_logits=False)
        dense = compile_model_metal4(model, disabled_rules=("shortlist_lm_head",))
        assert "debug_logits" not in narrow.slot_ids
        assert all("debug" not in k.msl_source for p in narrow.plans for k in p.kernels)
        panel = next(op for e in narrow.execution_plan.epochs for op in e.ops
                     if op.op_id.startswith("selkie_shortlist_lm_head_panel"))
        gather = next(op for op in model.ops if op.op is OpKind.ShortlistGather)
        assert panel.grid[0] == (gather.outputs[0].shape[-1] + 31) // 32
        assert not any("shortlist_lm_head" in k.entry_name for k in dense.execution_plan.kernels)
        if not tiny:
            assert _scratch(narrow) < _scratch(dense) // 2
        _check_plans(dense)


def _biased_head(codec):
    from selkie.ir import WeightSpec

    model = _tiny_decoder("llama")
    norm, head, *tail = model.post_ops
    attrs = dict(head.attrs, codec=codec, bias=True, softcap=30.)
    head = replace(head, weights=(*head.weights, "bias"), attrs=tuple(sorted(attrs.items())))
    pack = model.weight_packs[-1]
    group = {"nvfp4": 16, "mxfp8": 32, "q4_g64": 64}.get(codec, 0)
    weights = tuple(replace(w, codec=codec, group_size=group) if w.name == "lm_head" else w
                    for w in pack.weights)
    pack = replace(pack, weights=(*weights, WeightSpec("bias", (model.vocab,), "f32")))
    return replace(model, weight_packs=(*model.weight_packs[:-1], pack), post_ops=(norm, head, *tail))


@pytest.mark.parametrize("codec", ("bf16", "f32", "q4_g64", "w8a8", "nvfp4", "mxfp8"))
def test_biased_panel_head(codec):
    compiled = compile_model_metal4(_biased_head(codec), debug_logits=False)
    _check_plans(compiled)
    assert compiled.weight_descs["lm_head"].physical_codec == codec
    plan = compiled.execution_plan
    panel = next(op for e in plan.epochs for op in e.ops if op.op_id.startswith("selkie_lm_head_panel"))
    names = {plan.slots[b.slot_id].name for b in panel.bindings}
    assert {"bias", *compiled.weight_descs["lm_head"].slot_names} <= names
    assert "debug_logits" not in compiled.slot_ids


@pytest.mark.parametrize("path", ("lower/fusion.py", "backends/metal4/registry.py",
                                  "backends/metal4/compile_model.py"))
def test_structural_dispatch_only(path):
    source = (Path(__file__).resolve().parents[1] / path).read_text()
    tree = ast.parse(source)
    package = "selkie." + path.rpartition("/")[0].replace("/", ".")
    forbidden = {"experiments", "ops", "mlx", "torch", "cuda", "jax", "triton"}
    for _, target in _imports(tree, package):
        assert target.split(".")[0] not in forbidden and "metal4_nax" not in target.split(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "name":
            assert ast.unparse(node.value).split(".")[-1] not in {"model", "spec", "c", "config"}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            # The shared control buffer has a fixed ABI name across all decoders.
            if node.value != "qwen4_ctrl":
                assert not any(s in node.value.lower() for s in ("qwen4", "llama", "qwen3"))
        if isinstance(node, ast.Compare) and any(isinstance(v, ast.Constant) and type(v.value) is int
                                                for v in (node.left, *node.comparators)):
            assert not any(isinstance(v, ast.Name) and v.id in {"layer", "layer_idx", "ordinal", "visit_id"}
                           for v in (node.left, *node.comparators))


def test_delta_gate_binding_follows_ssa(tiny_qwen):
    from selkie.backends.metal4.qwen4_plan import pack_qwen4_native_weights
    from selkie.backends.metal4_nax.qwen4_engine import load_qwen4_weights_from_mapping
    from selkie.tests.test_qwen4_direct_m4 import _Allocator, _tensors

    config = Qwen4Config.tiny()
    model = tiny_qwen
    logical, _ = _tensors(config)
    native = pack_qwen4_native_weights(load_qwen4_weights_from_mapping(config, logical, xp=np),
                                       ext=_Allocator())

    def gate_args(spec, weights=None):
        compiled = compile_model_metal4(spec, buckets=(1,), weights=weights)
        return next(op.bindings for e in compiled.execution_plan.epochs for op in e.ops
                    if op.op_id.startswith("q4_delta_conv_silu"))

    for weights in (None, logical):
        assert gate_args(model, weights) == gate_args(_swap_gates(model), weights)
    normal, flipped = gate_args(model, native), gate_args(_swap_gates(model), native)
    a, b = [i for i, (x, y) in enumerate(zip(normal, flipped, strict=True)) if x != y]
    assert replace(normal[a], arg_index=b) == flipped[b]
    assert replace(normal[b], arg_index=a) == flipped[a]
    # Equal-sized non-gate projections cannot be rebound in an immutable pack.
    for left, right in (("l0.gate_proj.weight", "l0.up_proj.weight"),
                        ("l3.k_proj.weight", "l3.v_proj.weight")):
        changed = _cert_relabel(model, {left: right, right: left})
        with pytest.raises(VerificationError, match="incompatible native weights"):
            compile_model_metal4(changed, weights=native, buckets=(1,))


def test_tied_head_and_registry_extensions():
    model = _tiny_decoder("llama")
    packs = tuple(replace(p, weights=tuple(replace(w, tied_to="embed_tokens") if w.name == "lm_head" else w
                                           for w in p.weights)) for p in model.weight_packs)
    model = replace(model, weight_packs=packs)
    base = DEFAULT_REGISTRY.clone()
    pattern = "op:EmbeddingLookup"
    original = next(e for e in base.entries if pattern in e.patterns)
    reports = []

    def inspect_epochs(epochs, ctx):
        reports.append(custom.coverage_report(ctx.graph, ctx))
        return epochs

    override = EmitterEntry("custom_embedding", (pattern,), 200, original.matcher, original.emitter)
    fork = register_emitter(override, registry=base)
    custom = register_epoch_pass("inspect", inspect_epochs, registry=fork)
    compiled = compile_model_metal4(model, registry=custom)
    _check_plans(compiled)
    assert compiled.weight_descs["lm_head"].slot_names == ("embed_tokens",)
    assert "lm_head" not in compiled.slot_ids
    assert base == DEFAULT_REGISTRY and override not in base.entries and not fork.epoch_passes
    assert len(reports) == len(compiled.plans)
    assert all(all(r.values()) and ("custom_embedding",) in r.values() for r in reports)
    ambiguous = register_emitter(replace(override, name="other"), registry=fork)
    with pytest.raises(VerificationError, match="tied emitters"):
        compile_model_metal4(model, registry=ambiguous)


def test_overlay_fallback_and_storage_controls(tiny_qwen):
    model = tiny_qwen
    unsupported = dict(
        batch=dsl.BatchTopology(2, 4),
        sync_contracts=(dsl.SyncContract("input", "barrier_device", ("embedding",), ("init",)),),
        projection_splits=(dsl.ProjectionSplitContract("l3.index_q", 24, 8,
                           (("query", 0, 16), ("key", 16, 8))),),
        attention_tiles=(dsl.AttentionTileContract("l3.attention", 4, 1),),
        moe_routing=(dsl.MoeRoutingContract("l0.experts", 4, 2, "softmax_topk"),),
        partitions=(dsl.StratifiedPartition("lm_head", "rows", ((0, 64, "bf16", "float32"),
                                                                 (64, 128, "bf16", "float32"))),))
    for field, value in unsupported.items():
        with pytest.raises(VerificationError, match="unsupported Metal overlay"):
            materialize_model_metal4_plan(model, dsl.DeploymentOverlay(**{field: value}))
    overlay = dsl.DeploymentOverlay(precision=dsl.PrecisionContract("opt_in_quality_gated", max_delta_mbpb=.5))
    generic = materialize_model_metal4_plan(model, overlay, debug_logits=False, ar_inplace=False,
                                            pack_state_slabs=False, enabled_rules=())
    _check_plans(generic)
    assert generic.graph.overlay == overlay and "debug_logits" not in generic.slot_ids
    assert all(p.physical is not None for p in generic.plans)
    assert not generic.graph.ar_inplace
    certified = compile_model_metal4(model, debug_logits=False, pack_state_slabs=False, ar_inplace=False)
    assert "debug_logits" in certified.slot_ids
    _check_plans(certified)
    for spec in (model, _tiny_decoder("llama")):
        for policy in (dsl.DeploymentOverlay(), overlay, dsl.DeploymentOverlay(batch=dsl.BatchTopology(1, 4))):
            _check_plans(compile_model_metal4(spec, policy, buckets=(1,)))


def test_overlay_physical_codec_policy():
    from selkie.tests.test_models_m2 import _fixture

    policy = dsl.PrecisionContract("opt_in_quality_gated", max_delta_mbpb=.5)
    for spec in (_tiny_decoder("llama", "q4_g64"), qwen4_35b_a3b(Qwen4Config.tiny(codec="q4_g64"))):
        empty = dsl.DeploymentOverlay()
        for overlay in (empty, replace(empty, precision=replace(empty.precision), batch=dsl.BatchTopology(1))):
            _check_plans(compile_model_metal4(spec, overlay, buckets=(1,)))
        with pytest.raises(VerificationError, match="emulated precision"):
            compile_model_metal4(spec, dsl.DeploymentOverlay(precision=dsl.PrecisionContract()), buckets=(1,))
        with pytest.raises(VerificationError, match="emulated precision"):
            compile_model_metal4(spec, dsl.DeploymentOverlay(precision=policy), buckets=(1,))
        allowed = dsl.DeploymentOverlay(precision=replace(policy, allow_emulated=True))
        _check_plans(compile_model_metal4(spec, allowed, buckets=(1,)))

    # A dense reference fixture for a packed matrix changes its physical codec.
    model = _biased_head("w8a8")
    weights = _fixture(model)
    with pytest.raises(VerificationError, match="quality budgets"):
        compile_model_metal4(model, dsl.DeploymentOverlay(precision=dsl.PrecisionContract()),
                             weights=weights, buckets=(1,))
    compiled = compile_model_metal4(model, dsl.DeploymentOverlay(precision=policy),
                                     weights=weights, buckets=(1,))
    assert compiled.weight_descs["lm_head"].physical_codec == "f32"


def test_linear_bias_retains_supplied_precision():
    from selkie.tests.test_models_m2 import _fixture

    model = _biased_head("bf16")
    pack = model.weight_packs[-1]
    pack = replace(pack, weights=(*pack.weights[:-1], replace(pack.weights[-1], codec="bf16")))
    model = replace(model, weight_packs=(*model.weight_packs[:-1], pack))
    weights = _fixture(model)
    compiled = compile_model_metal4(model, weights=weights, buckets=(1,))
    assert compiled.weight_descs["bias"].physical_codec == "f32"
    assert compiled.weight_descs["lm_head"].physical_codec == "bf16"
    data = compiled.bindings[compiled.slot_ids["bias"]][-1]
    np.testing.assert_allclose(np.frombuffer(data, np.float32), weights["bias"], atol=1e-7, rtol=1e-6)
    # Raw uint16 BF16 biases must decode to float32 in the NumPy oracle, never add raw bit patterns.
    from selkie.numpy_ref import eval_op
    lin = next(op for op in model.ops if op.op is OpKind.Linear and dict(op.attrs).get("bias"))
    raw_bias = (np.array([-1.0, 1.0] + [0.0] * (model.vocab - 2), np.float32).view(np.uint32) >> 16).astype(np.uint16)
    zeros_w = np.zeros((model.vocab, model.d_model), np.float32)
    zeros_x = np.zeros((1, 4, model.d_model), np.float32)
    out = eval_op(lin, {lin.inputs[0]: zeros_x}, {lin.weights[0]: zeros_w, lin.weights[1]: raw_bias})[lin.outputs[0].name]
    np.testing.assert_allclose(out[0, 0, :2], [-1.0, 1.0], atol=0.0)


def test_round_local_prefill_without_device():
    from selkie.lower.execution_plan import FillNode
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    spec = shortlist_decoder(tiny=True, max_len=16, max_verify_m=4)
    raw = _fixture(spec)
    weights = {
        w.name: (np.clip(np.rint(raw[w.name] * 127.0), -127, 127).astype(np.int8),
                 np.full(w.shape[0], 1.0 / 127.0, np.float32))
        if w.codec == "w8a8" else raw[w.name]
        for p in spec.weight_packs for w in p.weights
    }
    ext = _HostOracle()
    compiled = compile_model_metal4(spec, weights=weights, ext=ext, pack_state_slabs=False,
                                   disabled_rules=("fanout_linear", "dense_swiglu"))
    slot, offset, size = compiled.logical_slot_map["gru"]
    for plan in compiled.plans:
        assert any(isinstance(op, FillNode) and (op.slot_id, op.offset, op.nbytes) == (slot, offset, size)
                   for op in plan.epochs[0].ops)
    with compiled.open_episode() as ep:
        tokens = [7, 12, 33, 14, 9]
        result = ep.prefill(tokens, capture_logits=True)
        assert ep.pos == len(tokens) and result.logits.shape == (1, len(tokens), spec.vocab)
        assert ext.submissions == [("target_ar", 1)] * len(tokens)
        assert set(ext.preparations) == {("target_ar", 1)}
        with pytest.raises(VerificationError, match="logits"):
            ep.read_logits(2)
    # Custom buckets=(4,) without a target_ar bucket must still step 1 token/round via target_vacr.
    ext4 = _HostOracle()
    compiled4 = compile_model_metal4(spec, weights=weights, ext=ext4, buckets=(4,))
    assert "target_ar" not in compiled4.named_plans
    with compiled4.open_episode() as ep4:
        res4 = ep4.prefill([7, 12, 33], capture_logits=True)
        assert ep4.pos == 3 and res4.logits.shape == (1, 3, spec.vocab)
        assert ext4.submissions == [("target_vacr", 4)] * 3


def test_logits_scope_and_cleanup_without_device():
    from contextlib import nullcontext
    from types import SimpleNamespace
    from selkie.backends.metal4.compile_model import Metal4ModelEpisode
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    class WriteOracle(_HostOracle):
        def write_slot_range(self, ep, slot, offset, data):
            if slot == 1:
                super().write_slot_range(ep, slot, offset, data)

    spec = _tiny_decoder("llama")
    compiled = compile_model_metal4(spec, weights=_fixture(spec), ext=WriteOracle())
    with compiled.open_episode() as ep:
        with pytest.raises(VerificationError, match="logits"):
            ep.read_logits()
        ep.verify_candidates([1, 2, 3], capture_logits=True)
        assert ep.read_logits(3).shape == (1, 3, spec.vocab)
        for count in (0, 4, True, 1.5):
            with pytest.raises(VerificationError, match="logits"):
                ep.read_logits(count)
        ep.commit_candidates(())
        with pytest.raises(VerificationError, match="logits"):
            ep.read_logits()
        ep.step_ar(7, capture_logits=True)
        ep.step_ar(8)
        with pytest.raises(VerificationError, match="logits"):
            ep.read_logits()
        ep.step_ar(9, capture_logits=True)
        key = spec.state_slots[0].name
        ep.write_state(key, ep.read_state(key))
        with pytest.raises(VerificationError, match="logits"):
            ep.read_logits()
    assert ep.close() is ep.wipe_receipt

    lease = nullcontext(SimpleNamespace(closed=False, wipe_receipt=None))
    ep = Metal4ModelEpisode(compiled.runner(), compiled, lease)
    with pytest.raises(VerificationError, match="missing Metal cleanup receipt"):
        ep.close()
    assert ep.close() is None

    config = Qwen4Config.tiny()
    draft = qwen4_mtp(config)
    features = np.zeros((1, config.streams * config.d_model), dtype=np.float32)
    with compile_model_metal4(draft, weights=_fixture(draft), ext=WriteOracle()).open_episode() as ep:
        ep.write_features(features)
        ep.step_ar(7, capture_logits=True)
        ep.write_features(features)
        with pytest.raises(VerificationError, match="logits"):
            ep.read_logits()


def test_generation_pipeline_without_device():
    from selkie.tests.test_models_m2 import _fixture
    from selkie.tests.test_qwen4_direct_m4 import _HostOracle

    spec = _tiny_decoder("llama")
    ext = _HostOracle()
    engine = compile_model_metal4(spec, weights=_fixture(spec), ext=ext).runner()
    prompt = list(range(6))
    result = engine.generate_ar(prompt, 4, profile="hw")
    assert result.tokens == [6, 7, 8, 9]
    assert ext.preparations == ext.submissions == [("target_vacr", 4)]*2 + [("target_ar", 1)]*3
    t = result.telemetry
    assert t["rounds"] == t["emitted"] == 3 and t["E_L"] == 1.
    assert t["mean_exposed_prepare_us"] == 0. and t["mean_commit_cpu_us"] == 1.
    assert t["mean_prepare_encode_us"] == pytest.approx(4 / 3)
    assert t["external_queue_crossings"] == t["wipe_receipt"].verify_zero_status == 0
    assert engine.generate_ar(prompt, 4, pipelined=False, eos_ids=(7,)).tokens == [6, 7]
    assert engine.generate_ar(prompt, 5, max_len=7).tokens == [6, 7]
    assert engine.generate_ar(prompt, 0).telemetry["rounds"] == 0
    with pytest.raises(TypeError):
        engine.generate_ar(prompt, 2, pipelined=0)


def _swap_gates(spec):
    first, *rest = spec.visits
    delta = next(op for op in first.ops if op.op is OpKind.GatedDeltaNet)
    x, a, b, *tree = delta.inputs
    swapped = replace(delta, inputs=(x, b, a, *tree))
    ops = tuple(swapped if op is delta else op for op in first.ops)
    return replace(spec, visits=(replace(first, ops=ops), *rest))


def _tiny_decoder(family, codec="bf16"):
    sizes = dict(layers=1, d_model=64, n_heads=2, head_dim=32, kv_heads=1,
                 vocab=96, max_len=16, max_verify_m=4, codec=codec)
    if family == "llama":
        return llama3_8b(**sizes, ffn_dim=128)
    return qwen3_30b_a3b(**sizes, experts=4, top_k=2, expert_dim=64)


def _micro_model():
    from selkie.ir import OpNode, TensorSpec

    model = _tiny_decoder("llama")
    norm, head, *rest = model.post_ops
    x, = norm.outputs

    def node(kind, name, inputs, **attrs):
        return OpNode(name, kind, inputs, (replace(x, name=name),), attrs=tuple(sorted(attrs.items())))

    epoch = node(OpKind.RegionEpoch, "region", (x.name,), disjoint_effects=True, mode="serial")
    carrier = node(OpKind.DeferredCarrier, "carrier", ("region",), g2_guard=True,
                   partial_monoid="max_abs_bits", payload="x", slice_dep=(0,))
    partials = TensorSpec("partials", "u32", (*x.shape[:-1], 4))
    carrier = replace(carrier, outputs=(*carrier.outputs, partials))
    join = node(OpKind.JoinReduce, "joined", ("carrier", "embedding"), fanin=2, mode="tree", slots=1)
    return replace(model, post_ops=(norm, epoch, carrier, join, replace(head, inputs=("joined",)), *rest))


def _sparse_moe_case(codec):
    from selkie.numeric import swar_e4m3fn_pack
    from selkie.numpy_ref import quantize_int8
    from selkie.tests.test_models_m2 import _fixture

    spec = sparse_decoder(tiny=True, max_len=16, max_verify_m=4)
    if codec == "mxfp8":
        def convert(w):
            return (replace(w, codec=codec, group_size=32, repack_role=w.repack_role.replace("nvfp4", codec))
                    if w.codec == "nvfp4" else w)

        def edit(op):
            return (replace(op, attrs=tuple(sorted(dict(op.attrs, codec=codec).items())))
                    if op.op is OpKind.GroupedMoE else op)

        spec = replace(spec, weight_packs=tuple(replace(p, weights=tuple(map(convert, p.weights)))
                                                for p in spec.weight_packs),
                       visits=tuple(replace(v, ops=tuple(map(edit, v.ops))) for v in spec.visits))
    weights = _fixture(spec)
    rng = np.random.default_rng(8)
    for pack in spec.weight_packs:
        for w in pack.weights:
            x = weights[w.name]
            if codec == "float":
                continue
            if w.codec == "w8a8":
                weights[w.name] = quantize_int8(x)
            elif w.codec == "nvfp4":
                codes = rng.integers(256, size=(*w.shape[:-1], w.shape[-1]//2), dtype=np.uint8)
                scales = rng.uniform(16, 48, (*w.shape[:-1], w.shape[-1]//16))
                weights[w.name] = codes, swar_e4m3fn_pack(scales), np.linspace(.8, 1.2, w.shape[0], dtype="f4")
            elif w.codec == "mxfp8":
                scales = rng.integers(120, 123, size=(*w.shape[:-1], w.shape[-1]//32), dtype=np.uint8)
                weights[w.name] = swar_e4m3fn_pack(x * 64), scales
    return spec, weights


def _oracle(spec, weights, state, pos, tokens, parents=None, features=None, *, shortlist=False):
    from selkie.numpy_ref import eval_numpy_outputs
    from selkie.tests.test_models_m2 import _input

    m = len(tokens)
    inputs = _input([*tokens, *([0] * (spec.max_verify_m - m))], pos, active=m)
    if parents is not None:
        inputs["ancestors"][:m] = parents
    if features is not None:
        inputs["features"] = np.zeros((1, spec.max_verify_m, features.shape[-1]), np.float32)
        inputs["features"][:, :m] = features
    extra = ("logits", "selected") + (("short_logits", "short_ids") if shortlist else ())
    results, out = eval_numpy_outputs(spec, weights, inputs, state, extra_outputs=extra)
    out.update(results)
    if shortlist:
        # Debug rows are indexed by vocabulary ID, while softmax counts duplicates.
        debug = np.full_like(out["logits"], -np.inf)
        b, row, col = np.where(out["short_ids"] >= 0)
        debug[b, row, out["short_ids"][b, row, col]] = out["short_logits"][b, row, col]
        out["logits"] = debug
    return {name: value[:, :m] for name, value in out.items()}


_TREE = (-1, 0, 0, 2)
_PATH = (0, 2, 3)
_CANDIDATES = (12, 55, 33, 22)


@pytest.fixture(scope="module")
def live_metal():
    from selkie.backends.metal4 import load_metal4_ext

    ext = load_metal4_ext()
    assert not ext.is_quarantined()
    if not ext.device_info()["supports_apple10"]:
        pytest.skip("requires Apple10")
    return ext


_apple10 = pytest.mark.skipif(
    sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0] or 0) < 26,
    reason="requires macOS 26 Apple10",
)


def _check_cleanup(ep):
    from selkie.tests.test_qwen4_direct_m4 import _wipe

    assert ep.closed and ep.session.external_queue_crossings == 0
    _wipe(ep.wipe_receipt)


def _committed(ep):
    return {s.name: ep.read_state(s.name) for s in ep.bundle.spec.state_slots if s.lifetime == "episode"}


@_apple10
@pytest.mark.parametrize("codec", ["bf16", "q4_g64"])
@pytest.mark.parametrize("swap", [False, True])
def test_live_renamed_qwen4(live_metal, codec, swap):
    from selkie.backends.metal4.qwen4_plan import Qwen4NativeMetal4Engine
    from selkie.backends.metal4_nax.qwen4_engine import load_qwen4_weights_from_mapping
    from selkie.tests.test_qwen4_direct_m4 import _tensors

    config = Qwen4Config.tiny(codec=codec)
    spec = replace(qwen4_35b_a3b(config), name="anon_opaque_model_99")
    weights, _ = _tensors(config)
    reference = weights.copy()
    if swap:
        spec = _swap_gates(spec)
        a, b = "l0.a.weight", "l0.b.weight"
        reference[a], reference[b] = weights[b], weights[a]
    native = Qwen4NativeMetal4Engine(load_qwen4_weights_from_mapping(config, reference, xp=np),
                                     ext=live_metal)
    runner = compile_model_metal4(spec, weights=weights, ext=live_metal).runner()

    def compare(actual, expected):
        # Both plans invoke the same native kernels. Compare the serialized BF16 payload.
        assert np.isfinite(actual.logits).all()
        np.testing.assert_array_equal(actual.logits.view(np.uint16), expected.logits.view(np.uint16))
        assert actual.next_token == expected.next_token
        assert actual.ctrl.verify_preds == expected.ctrl.verify_preds

    with runner.open_episode() as ep, native.open_episode() as ref:
        compare(ep.step_ar(7, capture_logits=True), native.step_ar(ref, 7, capture_logits=True))
        before = _committed(ep)
        for path in ((), _PATH):
            compare(ep.verify_candidates(_CANDIDATES, parents=_TREE, capture_logits=True),
                    native.verify_candidates(ref, _CANDIDATES, parents=_TREE, capture_logits=True))
            assert _committed(ep) == before
            assert ep.commit_candidates(path) == native.commit_candidates(ref, path) == len(path)
            assert ep.pos == ref.pos == 1 + len(path)
            assert _committed(ep) == {name: ref.read(name) for name in before}
            if not path:
                assert _committed(ep) == before
        assert _committed(ep) != before
        compare(ep.step_ar(31, capture_logits=True), native.step_ar(ref, 31, capture_logits=True))
    _check_cleanup(ep)
    _check_cleanup(ref)


def _match_outputs(result, expected, tol=5e-3):
    valid = np.isfinite(expected["logits"])
    assert np.isneginf(result.logits[~valid]).all()
    assert np.max(np.abs(result.logits[valid] - expected["logits"][valid])) < tol
    ids = expected["selected"][0]
    np.testing.assert_array_equal(result.ctrl.verify_preds[:len(ids)], ids)
    if len(ids) == 1:
        assert result.next_token == expected["output_ids"][0, 0] == ids[0]
    if "short_logits" in expected:
        scores = expected["short_logits"][0]
        probs = 1. / np.exp(scores - scores.max(-1, keepdims=True)).sum(-1)
        np.testing.assert_allclose(result.ctrl.verify_probs[:len(ids)], probs, rtol=.002, atol=1e-6)
        if len(ids) == 1:
            assert result.ctrl.target_p_top1 == pytest.approx(probs[0], rel=.002)


@_apple10
@pytest.mark.parametrize("family,codec,unfused", [
    ("llama", "bf16", False), ("llama", "q4_g64", False), ("llama", "bf16", True),
    ("qwen3", "bf16", False), ("qwen3", "q4_g64", False),
    ("sparse_moe", "float", False), ("sparse_moe", "nvfp4", False), ("sparse_moe", "mxfp8", False),
    ("sparse_moe", "float", True), ("qwen4", "bf16", True), ("mtp", "bf16", False),
    ("micro", "bf16", True), ("mtp", "bf16", True), ("mtp_hybrid", "bf16", False),
])
def test_live_numpy_tree(live_metal, family, codec, unfused):
    from selkie.numeric import bf16_fence_np
    from selkie.tests.test_models_m2 import _empty, _fixture

    features = None
    mode = "direct_m4"
    if family == "mtp_hybrid":
        family, mode = "mtp", "hybrid_icb4"
    if family == "sparse_moe":
        spec, weights = _sparse_moe_case(codec)
    elif family in ("qwen4", "mtp"):
        config = Qwen4Config.tiny()
        spec = qwen4_mtp(config) if family == "mtp" else qwen4_35b_a3b(config)
        weights = {k: bf16_fence_np(v) for k, v in _fixture(spec).items()}
        if family == "mtp":
            shape = (1, 6, config.streams * config.d_model)
            features = bf16_fence_np(np.random.default_rng(42).normal(0, .04, shape))
    else:
        spec = _micro_model() if family == "micro" else _tiny_decoder(family, codec)
        weights = _fixture(spec)
    state = _empty(spec)
    compiled = compile_model_metal4(spec, weights=weights, ext=live_metal, mode=mode,
                                    enabled_rules=() if unfused else None)
    tol = .02 if family in ("qwen4", "mtp") else 5e-3

    def rows(start, count=1):
        return None if features is None else features[:, start:start+count]

    with compiled.open_episode() as ep:
        if features is not None:
            ep.write_features(rows(0))
        _match_outputs(ep.step_ar(7, capture_logits=True),
                       _oracle(spec, weights, state, 0, [7], features=rows(0)), tol)
        before = _committed(ep)
        # The NumPy oracle auto-commits a greedy prefix, so verify on a private copy.
        expected = _oracle(spec, weights, {k: v.copy() for k, v in state.items()},
                           1, _CANDIDATES, _TREE, rows(1, 4))
        for path in ((), _PATH):
            if features is not None:
                ep.write_features(rows(1, 4))
            result = ep.verify_candidates(_CANDIDATES, parents=_TREE, capture_logits=True)
            _match_outputs(result, expected, tol)
            assert _committed(ep) == before
            assert ep.commit_candidates(path) == len(path)
            assert ep.pos == 1 + len(path)
            if not path:
                assert _committed(ep) == before
        assert _committed(ep) != before
        for pos, row in enumerate(_PATH, 1):
            _oracle(spec, weights, state, pos, [_CANDIDATES[row]], features=rows(1+row))
        if features is not None:
            ep.write_features(rows(5))
        _match_outputs(ep.step_ar(31, capture_logits=True),
                       _oracle(spec, weights, state, 4, [31], features=rows(5)), tol)
        if family == "qwen4":
            # Cross the eight-token budget and rank three complete index blocks
            # on a tree whose sibling rows cannot contribute to the same block.
            for pos in range(5, 10):
                ep.step_ar(pos)
                _oracle(spec, weights, state, pos, [pos])
            expected = _oracle(spec, weights, state, 10, _CANDIDATES, _TREE)
            _match_outputs(ep.verify_candidates(_CANDIDATES, parents=_TREE, capture_logits=True),
                           expected, tol)
            assert ep.commit_candidates(()) == 0
    _check_cleanup(ep)


@_apple10
def test_live_draft_prefill_fifo_wrap(live_metal):
    from selkie.tests.test_models_m2 import _fixture

    spec = shortlist_decoder(tiny=True, max_len=16, max_verify_m=4)
    runner = compile_model_metal4(spec, weights=_fixture(spec), ext=live_metal).runner()
    capacity = next(s.shape[-1] for s in spec.state_slots if s.kind == "ring_fifo")
    tokens = [7, 12, 33, 14, 9, 10]

    def run(prefill):
        with runner.open_episode() as ep:
            ep.write_state("cursor", np.array([capacity - 2], np.int32))
            if prefill:
                result = ep.prefill(tokens, capture_logits=True)
                logits = result.logits
            else:
                rounds = [ep.step_ar(token, capture_logits=True) for token in tokens]
                result = rounds[-1]
                logits = np.concatenate([r.logits for r in rounds], axis=1)
            assert ep.pos == len(tokens)
            assert np.frombuffer(ep.read_state("cursor"), np.int32).item() == len(tokens) - 2
            state = _committed(ep)
        _check_cleanup(ep)
        return logits, result.next_token, state

    actual, last, committed = run(True)
    expected, next_token, reference = run(False)
    np.testing.assert_allclose(actual, expected, atol=5e-3, rtol=5e-3)
    assert last == next_token and committed == reference


@_apple10
@pytest.mark.parametrize("disabled", [(), ("shortlist_lm_head",)])
def test_live_draft_shortlist(live_metal, disabled):
    from selkie.tests.test_models_m2 import _empty, _fixture

    spec = shortlist_decoder(tiny=True, max_len=16, max_verify_m=4)
    weights, state = _fixture(spec), _empty(spec)
    gather = next(op for op in spec.ops if op.op is OpKind.ShortlistGather)
    weights[gather.weights[0]][:4] = (-1, spec.vocab, 7, 7)
    compiled = compile_model_metal4(spec, weights=weights, ext=live_metal, disabled_rules=disabled)
    assert any(f.pattern == "shortlist_lm_head" for f in compiled.graph.ops) == (not disabled)
    with compiled.open_episode() as ep:
        state["cursor"].fill(state["fifo"].shape[-1] - 1)
        ep.write_state("cursor", state["cursor"])
        for pos, token in enumerate((7, 12, 33)):
            # A stale GRU would change the next prediction. FIFO duplicates count toward mass.
            ep.write_state("gru", np.ones((1, spec.d_model), dtype="f4"))
            expected = _oracle(spec, weights, state, pos, [token], shortlist=True)
            _match_outputs(ep.step_ar(token, capture_logits=True), expected)
            for key in ("fifo", "cursor", "tokens_seen"):
                assert ep.read_state(key) == state[key].tobytes()
        before = _committed(ep)
        expected = _oracle(spec, weights, state, 3, _CANDIDATES, _TREE, shortlist=True)
        _match_outputs(ep.verify_candidates(_CANDIDATES, parents=_TREE, capture_logits=True), expected)
        assert ep.commit_candidates(()) == 0 and _committed(ep) == before
    _check_cleanup(ep)


@_apple10
def test_live_hybrid_generation(live_metal):
    from selkie.tests.test_models_m2 import _empty, _fixture
    from selkie.tests.test_qwen4_direct_m4 import _wipe

    spec = _tiny_decoder("llama")
    weights, state = _fixture(spec), _empty(spec)
    runner = compile_model_metal4(spec, weights=weights, ext=live_metal, mode="hybrid_icb4").runner()
    assert any(s.kind == "icb" for p in runner.compiled.plans for s in p.segments)
    prompt = [7, 12, 33]
    expected = []
    for pos in range(len(prompt) + 3):
        token = prompt[pos] if pos < len(prompt) else expected[-1]
        out = _oracle(spec, weights, state, pos, [token])
        if pos >= len(prompt)-1:
            expected.append(int(out["selected"].item()))
    result = runner.generate_ar(prompt, 4, profile="hw")
    assert result.tokens == expected
    t = result.telemetry
    assert t["rounds"] == t["emitted"] == 3 and t["E_L"] == 1
    assert t["external_queue_crossings"] == 0
    assert min(t["gpu_ms_per_round"], t["wall_ms_per_round"], t["wall_tok_s"], t["gpu_tok_s"]) > 0
    assert t["mean_cpu_encode_us"] == pytest.approx(t["mean_prepare_encode_us"] + t["mean_commit_cpu_us"])
    assert 0 <= t["mean_exposed_prepare_us"] <= t["mean_prepare_encode_us"]
    assert np.isfinite(t["mean_host_gap_us"])
    _wipe(result.wipe_receipt)


def test_full_model_slc_cache_pressure_reversal():
    """Verify 1-layer hot-SLC vs 48-layer cold-weight SLC reversal without chip-name branching."""
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.fusion import (
        CachePressureReport, estimate_model_cache_pressure, fuse_model,
        price_fusion_candidate, select_model_split_factor, verify_fused_graph,
    )

    hw = reference_hw_knowledge("m5_ultra_80c")
    full_moe = sparse_decoder()
    tiny_1l = llama3_8b(layers=1, d_model=128, n_heads=2, head_dim=64, kv_heads=1,
                        ffn_dim=256, vocab=128, max_len=16, max_verify_m=4)

    # Full 48L Sparse MoE streams cold weights > 128 MiB SLC and has ~80+ MiB KV cache.
    full_rep = estimate_model_cache_pressure(full_moe, hw)
    assert full_rep.outer_cache_bytes == 128 * 2**20
    assert full_rep.cold_weight_saturated is True
    assert full_rep.round_weight_traffic_bytes == full_rep.model_weight_bytes
    shared = estimate_model_cache_pressure(stencil_block(shared=True), hw)
    assert shared.round_weight_traffic_bytes > shared.model_weight_bytes
    assert full_rep.headroom_bytes == 0

    # 1-layer isolated hot-SLC profile (zero external pressure, 1 layer).
    hot_1l_rep = estimate_model_cache_pressure(tiny_1l, hw, external_cache_pressure_bytes=0)
    assert hot_1l_rep.cold_weight_saturated is False
    assert hot_1l_rep.headroom_bytes > 120 * 2**20

    # 1-layer isolated timing where slots=16 saves ~11.4% (4.0 us/layer) over slots=2
    # (1.57 MiB partials at s=16 -> 98 KiB/split/layer; 40 sliding layers = 126 MiB @ s=16 vs 15.7 MiB @ s=2).
    per_split_bytes = 98_304  # 16 * 98,304 = 1.57 MiB/layer
    iso_us = lambda s: {2: 35.0, 4: 34.2, 8: 33.4, 16: 31.0}[s]

    best_1l, cost_1l = select_model_split_factor(
        tiny_1l, hw, candidates=(2, 4, 8, 16),
        partial_bytes_per_split_per_layer=per_split_bytes,
        isolated_layer_us=iso_us, layers=1, external_cache_pressure_bytes=0,
    )
    assert best_1l == 16 and cost_1l.cache_hit_fraction == 1.0 and cost_1l.slc_eviction_penalty_us == 0.0
    baseline = price_fusion_candidate(hot_1l_rep, hw, partials_per_layer_bytes=2 * per_split_bytes, layers=1)
    assert cost_1l.net_delta_us == pytest.approx(
        iso_us(16) + cost_1l.partial_traffic_us - iso_us(2) - baseline.partial_traffic_us)
    assert cost_1l.recommended

    best_48l, cost_48l = select_model_split_factor(
        full_moe, hw, candidates=(2, 4, 8, 16),
        partial_bytes_per_split_per_layer=per_split_bytes,
        isolated_layer_us=iso_us, layers=40,
    )
    # Four splits save 32 us in isolation and add 27.38 us of cold traffic.
    assert best_48l == 4
    assert cost_48l.partial_traffic_us > 0 and cost_48l.slc_eviction_penalty_us > 0
    assert cost_48l.net_delta_us == pytest.approx(-4.621870186) and cost_48l.recommended
    cost_s16_48l = price_fusion_candidate(
        full_rep, hw, partials_per_layer_bytes=16 * per_split_bytes,
        layers=40, isolated_speedup_us=40 * (iso_us(2) - iso_us(16)),
    )
    assert cost_s16_48l.cache_hit_fraction == 0.0
    assert cost_s16_48l.slc_eviction_penalty_us == pytest.approx(99.161525552)
    assert cost_s16_48l.net_delta_us > 0.0 and not cost_s16_48l.recommended

    # External cache pressure monotonically flips the split choice even on a 40-layer synthetic budget.
    best_zero_ext, _ = select_model_split_factor(
        tiny_1l, hw, candidates=(2, 16),
        partial_bytes_per_split_per_layer=per_split_bytes,
        isolated_layer_us=iso_us, layers=40, external_cache_pressure_bytes=0,
    )
    best_high_ext, _ = select_model_split_factor(
        tiny_1l, hw, candidates=(2, 16),
        partial_bytes_per_split_per_layer=per_split_bytes,
        isolated_layer_us=iso_us, layers=40, external_cache_pressure_bytes=128 * 2**20,
    )
    assert best_zero_ext == 16 and best_high_ext == 2

    # Opaque TargetProfile key renaming must produce bit-identical pricing (zero chip-name branching).
    from selkie.target import REFERENCE_TARGET_PROFILES
    prof = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    renamed_prof = replace(prof, key=replace(prof.key, arch="opaque_arch_99", sku="opaque_sku_99"))
    assert estimate_model_cache_pressure(full_moe, renamed_prof) == full_rep
    assert select_model_split_factor(
        full_moe, renamed_prof, candidates=(2, 4, 8, 16),
        partial_bytes_per_split_per_layer=per_split_bytes,
        isolated_layer_us=iso_us, layers=40,
    ) == (best_48l, cost_48l)

    # FusedGraph attaches and verifies CachePressureReport; tampered reports fail closed.
    fg = fuse_model(full_moe, profile_or_hw=hw)
    assert fg.cache_pressure == full_rep
    verify_fused_graph(fg)
    compiled = compile_model_metal4(full_moe, profile_or_hw=hw)
    assert compiled.graph.cache_pressure == full_rep
    for field, value in (
        ("model_weight_bytes", full_rep.model_weight_bytes + 1),
        ("round_weight_traffic_bytes", full_rep.round_weight_traffic_bytes + 1),
        ("total_kv_bytes", full_rep.total_kv_bytes + 1),
        ("attention_layers", full_rep.attention_layers + 1),
        ("cold_weight_saturated", False), ("cold_weight_saturated", 1),
        ("headroom_bytes", 12345), ("headroom_bytes", False),
        ("outer_cache_bytes", -1), ("external_cache_pressure_bytes", -1),
    ):
        with pytest.raises(VerificationError, match="cache pressure"):
            verify_fused_graph(replace(fg, cache_pressure=replace(full_rep, **{field: value})))


def _cert_map_ops(model, edit):
    return replace(model, pre_ops=tuple(map(edit, model.pre_ops)), post_ops=tuple(map(edit, model.post_ops)),
                   visits=tuple(replace(v, ops=tuple(map(edit, v.ops))) for v in model.visits))


def _cert_relabel(model, names):
    def rename(key):
        return names.get(key, key)

    packs = tuple(replace(p, weights=tuple(replace(w, name=rename(w.name)) for w in p.weights))
                  for p in model.weight_packs)
    return _cert_map_ops(replace(model, weight_packs=packs),
                         lambda op: replace(op, weights=tuple(map(rename, op.weights))))


@pytest.mark.parametrize("name,key,value", [
    ("pre_fc_norm_embedding", "scale_offset", 0.),
    ("pre_fc_norm_hidden", "bf16_before_scale", True),
    ("l0.attn_hc.hc_norm", "scale_offset", 0.),
    ("l0.mlp_hc.hc_norm", "bf16_before_scale", True),
    ("l2.attn_hc.hc_norm", "scale_offset", 0.),
    ("l0.delta_norm", "scale_offset", 1.),
    ("l0.delta_norm", "bf16_before_scale", False),
    ("l0.delta_norm", "per_head", True),
    ("l0.delta_conv", "tap_order", "reverse"),
])
def test_native_certification_checks_numerical_attributes(name, key, value, tiny_qwen):
    from selkie.backends.metal4.registry import certified_layout

    model = qwen4_mtp(Qwen4Config.tiny()) if name.startswith("pre_fc") else tiny_qwen
    target, = (op for op in model.ops if op.op_id == name)
    assert dict(target.attrs)[key] != value
    attrs = tuple(sorted(dict(target.attrs, **{key: value}).items()))
    changed = _cert_map_ops(model, lambda op: replace(op, attrs=attrs) if op is target else op)
    graph = fuse_model(model)
    assert certified_layout(graph, None, model.max_len) is not None
    # Check the certificate independently even if a fusion rule or verifier also rejects the edit.
    assert certified_layout(replace(graph, model=changed), None, model.max_len) is None
    generic = compile_model_metal4(changed, buckets=(1,))
    assert any(k.entry_name == "selkie_rmsnorm" for k in generic.execution_plan.kernels)


def test_native_certification_delta_group_preserves_per_head_math():
    from selkie.numpy_ref import eval_op

    c = Qwen4Config.tiny()
    model = qwen4_35b_a3b(c)
    norm = next(op for op in model.ops if op.op is OpKind.RMSNorm and dict(op.attrs)["gate"] == "sigmoid")
    attrs = dict(norm.attrs)
    assert (attrs["dim"], attrs["group_size"], attrs["per_head"]) == (c.H_v * c.D_v, c.D_v, False)
    old = replace(norm, attrs=tuple(sorted(dict(attrs, dim=c.D_v, group_size=0, per_head=True).items())))
    rng = np.random.default_rng(573)
    out, = norm.outputs
    inputs = {k: rng.standard_normal(out.shape, dtype=np.float32) for k in norm.inputs}
    gains = {norm.weights[0]: rng.standard_normal(c.D_v, dtype=np.float32)}
    np.testing.assert_allclose(eval_op(norm, inputs, gains)[out.name], eval_op(old, inputs, gains)[out.name],
                               rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("edit", ["rename", "swap_names", "reorder", "rename_reorder", "swap_operands"])
def test_native_certification_assembles_logical_rows_from_ssa(edit, tiny_qwen):
    from selkie.backends.metal4.registry import certified_layout
    from selkie.tests.test_qwen4_direct_m4 import _tensors

    config = Qwen4Config.tiny()
    model = tiny_qwen
    logical, _ = _tensors(config)
    a, b = "l0.a.weight", "l0.b.weight"
    if edit in ("rename", "rename_reorder", "swap_names"):
        names = ({a: b, b: a} if edit == "swap_names" else {k: f"weight_{i}" for i, k in enumerate(logical)})
        model = _cert_relabel(model, names)
        logical = {names.get(k, k): v for k, v in logical.items()}
    if edit in ("reorder", "rename_reorder"):
        model = replace(model, weight_packs=tuple(replace(p, weights=p.weights[::-1])
                                                   for p in model.weight_packs))
    if edit == "swap_operands":
        model = _swap_gates(model)

    compiled = compile_model_metal4(model, weights=logical, buckets=(1,))
    shape_only = certified_layout(compiled.graph, None, model.max_len)
    assert shape_only is not None
    assert all(mapping == {"a": "a", "b": "b"} for mapping in shape_only.gates.values())
    for transform in compiled.graph.weight_transforms:
        slot, = compiled.weight_descs[transform.target_name].slot_names
        offsets = [shape_only.views[k][0][1] for k in transform.sources]
        assert offsets[0] == 0 and all(x < y for x, y in zip(offsets, offsets[1:]))
        expected = np.concatenate([logical[k] for k in transform.sources])
        actual = compiled.bindings[compiled.slot_ids[slot]][2]
        # Compare serialized row layout after encoding the already rounded fixture.
        assert actual == (expected.view(np.uint32) >> 16).astype("<u2").tobytes()


def _stacked_join_case(tail):
    """Supply a fixed external x through a test-only RegionEpoch input adapter."""
    from selkie.ir import OpNode, TensorSpec

    model = _tiny_decoder("llama")
    shape = (1, model.max_verify_m, *tail)
    count, width = 11, int(np.prod(tail))
    stacked = TensorSpec("stacked", "f32", (count, *shape))
    joined = TensorSpec("joined", "f32", shape)
    source = OpNode("source", OpKind.RegionEpoch, ("x",), (stacked,),
                    attrs=(("disjoint_effects", True), ("mode", "serial")))
    join = OpNode("join", OpKind.JoinReduce, ("stacked",), (joined,),
                  attrs=(("fanin", 3), ("mode", "tree"), ("slots", 1)))
    # The join is the final scratch writer. The commit only reads pending state.
    model = replace(model, post_ops=(*model.post_ops[:-1], source, join, model.post_ops[-1]))
    data = np.arange(np.prod(stacked.shape), dtype="f4").reshape(stacked.shape)

    def emit_source(region, ctx):
        stride = max(ctx.bucket, shape[1]) * width
        assert ctx.tape.sizes["stacked"] == (count * stride * data.itemsize + 127) & ~127
        ctx.tape.emit("test_stack", (count, ctx.bucket, 1), (width, 1, 1),
                      [("dst", "float", "stacked", True)], f"""
            if (tg.y>=M) return;
            uint ix=tg.y*{width}u+li;
            dst[tg.x*{stride}u+ix]=float(tg.x*{shape[1]*width}u+ix);
        """)

    registry = register_emitter(name="stack_input", patterns=("op:RegionEpoch",), priority=200,
                                matcher=lambda f, ctx: f.ops == (source,), emitter=emit_source)
    return model, registry, data


@pytest.mark.parametrize("tail", [(), (17,)], ids=["rank2", "rank3"])
def test_stacked_join(tail):
    from selkie.numpy_ref import eval_numpy_outputs
    from selkie.tests.test_models_m2 import _empty, _fixture, _input

    model, registry, data = _stacked_join_case(tail)
    compiled = compile_model_metal4(model, registry=registry, buckets=(1, 4, 8))
    _check_plans(compiled)
    for name in ("target_ar", "target_verify", "target_vacr"):
        for plan in compiled.named_plans[name]:
            kernel, = (k for k in plan.kernels if k.entry_name == "selkie_join_reduce")
            width = int(np.prod(tail))
            stride = max(plan.bucket_m, model.max_verify_m) * width
            assert f"src[i*{stride}ul+ix]" in kernel.msl_source
            assert f"uint ix=r*{width}u+j;" in kernel.msl_source
            op, = (op for e in plan.epochs for op in e.ops if op.kernel_id == kernel.kernel_id)
            dst = op.bindings[1]
            assert dst.byte_offset + plan.bucket_m * width * data.itemsize <= plan.slots[dst.slot_id].nbytes
    _, outputs = eval_numpy_outputs(model, _fixture(model), dict(_input(_CANDIDATES), x=data),
                                    _empty(model), extra_outputs=("joined",))
    np.testing.assert_allclose(outputs["joined"], data.sum(0), atol=1e-5)


@pytest.mark.parametrize("shape", [(4,), (2, 4), (1, 3)])
def test_invalid_stacked_join(shape):
    from selkie.ir import TensorSpec

    model, registry, _ = _stacked_join_case(())
    *head, src, join, commit = model.post_ops
    if shape != (1, 3):
        src = replace(src, outputs=(TensorSpec("stacked", "f32", (11, *shape)),))
    join = replace(join, outputs=(TensorSpec("joined", "f32", shape),))
    model = replace(model, post_ops=(*head, src, join, commit))
    with pytest.raises(VerificationError, match="invalid stacked join shape"):
        compile_model_metal4(model, registry=registry, buckets=(1,))


@_apple10
@pytest.mark.parametrize("tail", [(), (17,)], ids=["rank2", "rank3"])
def test_live_stacked_join(live_metal, tail):
    from selkie.numpy_ref import eval_numpy_outputs
    from selkie.tests.test_models_m2 import _empty, _fixture, _input

    model, registry, data = _stacked_join_case(tail)
    weights = _fixture(model)
    compiled = compile_model_metal4(model, registry=registry, weights=weights, ext=live_metal)
    with compiled.open_episode() as ep:
        for name, m in (("target_ar", 1), ("target_verify", 4)):
            if m == 1:
                ep.step_ar(_CANDIDATES[0])
            else:
                ep.verify_candidates(_CANDIDATES)
            plan, = compiled.named_plans[name]
            join = next(op for e in plan.epochs for op in e.ops if op.op_id.startswith("selkie_join_reduce"))
            dst = join.bindings[1]
            _, outputs = eval_numpy_outputs(model, weights, dict(_input(_CANDIDATES, active=m), x=data),
                                            _empty(model), extra_outputs=("joined",))
            expected = outputs["joined"][:, :m]
            raw = ep.session.read_slot_range(dst.slot_id, dst.byte_offset, expected.nbytes)
            np.testing.assert_allclose(np.frombuffer(raw, "f4").reshape(expected.shape), expected, atol=1e-5)
        ep.commit_candidates(())
    _check_cleanup(ep)


@pytest.mark.parametrize("codec", ["nvfp4", "mxfp8", "q4_g64"])
@pytest.mark.parametrize("word", ["u1", "<u4"])
def test_packed_linear_word_width(codec, word):
    from selkie.numeric import swar_e4m3fn_pack
    from selkie.numpy_ref import eval_op

    model = _biased_head(codec)
    node = model.post_ops[1]
    n, k = model.vocab, model.d_model
    rows = np.ones((1, model.max_verify_m, k), np.float32)
    expected = np.full(n, k, np.float32)
    if codec == "mxfp8":
        codes = swar_e4m3fn_pack(np.ones((n, k), np.float32))
        planes = (np.full((n, k//32), 127, np.uint8),)
    else:
        codes = np.full((n, k//2), 0x22 if codec == "nvfp4" else 0x11, np.uint8)
        if codec == "nvfp4":
            gains = np.linspace(.5, 1.5, n, dtype="f4")
            planes = (swar_e4m3fn_pack(np.ones((n, k//16), np.float32)), gains * 2688)
            expected *= gains
        else:
            planes = (np.ones((n, k//64), np.float32),)
    node = replace(node, attrs=tuple(sorted(dict(node.attrs, softcap=0.).items())))
    values = eval_op(node, {node.inputs[0]: rows},
                     {node.weights[0]: (codes.view(word), *planes), "bias": np.zeros(n, np.float32)})
    actual = values[node.outputs[0].name]
    np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape), rtol=5e-3)


def test_weight_only_w8a8_and_sparse_ranking():
    from selkie.numpy_ref import ref_sparse_indexer_indices

    model = qwen4_35b_a3b(Qwen4Config.tiny())
    names = {w for op in model.ops if op.op in (OpKind.TopKRouter, OpKind.HyperConnection)
             for w in op.weights}
    packs = tuple(replace(p, weights=tuple(replace(w, codec="w8a8") if w.name in names else w
                                            for w in p.weights)) for p in model.weight_packs)
    compiled = compile_model_metal4(replace(model, weight_packs=packs), enabled_rules=(), buckets=(1,))
    sources = {k.entry_name: k.msl_source for k in compiled.execution_plan.kernels}
    for kernel in ("selkie_hc_down", "selkie_hc_alpha", "selkie_hc_read", "selkie_router_logits"):
        assert "device const char *" in sources[kernel]
        assert "fma(" in sources[kernel] and "int q=" not in sources[kernel]
    scores = np.array([np.nan, 3., np.inf, 3., -np.inf, -1.])
    ids, _ = ref_sparse_indexer_indices(scores, 12, block_size=2, budget=10)
    np.testing.assert_array_equal(ids, [1, 3, 5, 0, 2])
    assert "finite_bits(other)" in sources["selkie_index_select"]


def test_w8a8_accumulator_boundary():
    from types import SimpleNamespace
    from selkie.backends.metal4.registry import PhysicalWeightDesc, _g_dot

    def dot(k):
        desc = PhysicalWeightDesc("w", "w8a8", "f32", "col_panel64", ("codes", "scales"), shape=(1, k))
        ctx = SimpleNamespace(weights={"w": desc}, weight_args=lambda key: desc.slot_names)
        return _g_dot(ctx, "w", "w", "j", "src[i]", "value")

    limit = 2**31 // 128**2
    assert "int sum=0" in dot(limit-1)[1]
    with pytest.raises(VerificationError, match="int32 accumulator overflow"):
        dot(limit)


def test_stacked_region_epoch_rejected():
    """Stacked partial tensors forwarded through RegionEpoch must fail closed."""
    from selkie.ir import OpNode, TensorSpec

    base, _, _ = _stacked_join_case(())
    join_idx = next(i for i, op in enumerate(base.post_ops) if op.op is OpKind.JoinReduce)
    join_op = base.post_ops[join_idx]
    src_name = join_op.inputs[0]
    src_spec = next(t for op in base.ops for t in op.outputs if t.name == src_name)
    fwd_spec = TensorSpec("forwarded_stacked", src_spec.dtype, src_spec.shape)
    epoch_op = OpNode("fwd_epoch", OpKind.RegionEpoch, (src_name,), (fwd_spec,),
                      attrs=(("disjoint_effects", True), ("mode", "serial")))
    new_join = replace(join_op, inputs=("forwarded_stacked",))
    bad = replace(base, post_ops=(*base.post_ops[:join_idx], epoch_op, new_join,
                                  *base.post_ops[join_idx + 1:]))
    # Stub only the input adapter so fwd_epoch reaches default _g_forward and fails closed.
    src_op = base.post_ops[join_idx - 1]
    reg = register_emitter(name="stack_noop", patterns=("op:RegionEpoch",), priority=200,
                           matcher=lambda f, ctx: f.ops == (src_op,), emitter=lambda f, ctx: None)
    with pytest.raises(VerificationError, match="stacked layout forwarding"):
        compile_model_metal4(bad, registry=reg, buckets=(4,))
