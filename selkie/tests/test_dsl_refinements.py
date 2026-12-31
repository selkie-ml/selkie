"""Portable DSL acceptance, purity and per-field rejection tests."""
from dataclasses import fields, is_dataclass, replace

import pytest
from selkie.tests.graphs import stencil_block

import selkie
from selkie import dsl
from selkie.contracts import VerificationError
from selkie.ir import WeightSpec, WipeSpan
from selkie.model_sim import weight_nbytes
from selkie.regions import View
from selkie.verifier import _check_pure_descriptor


def _descriptor_cases():
    # A real non-default instance of each type and a rejected value for every field.
    yield dsl.CODEC_REGISTRY["w4a8"], dict(
        name="q4_g64", bits=8, group_size=64, scale_bytes=-1, bias_bytes=4,
        row_align=0, signed=False, layout_tag="affine_uint4")
    precision = dsl.PrecisionContract("opt_in_quality_gated", allow_emulated=True,
                                      max_kl_mbpb=.1, max_delta_mbpb=1., weight_transform="hadamard_128")
    yield precision, dict(mode="unrestricted", row_invariant=1, allow_emulated=0, inherit_model_codecs=True,
                          max_kl_mbpb=float("nan"), max_delta_mbpb=-1, weight_transform="unknown")
    part = dsl.StratifiedPartition("head", "rows", ((0, 3, "w8a8", "float32"),
                                                    (3, 8, "q4_g64", "float16")))
    yield part, dict(weight_name="", axis="channels", spans=((1, 2, "bf16", "float32"),))
    edge = dsl.SyncContract("split", "concurrent_region", ("gate",), ("attention",), est_bw_gbs=40,
                            views=(View("projected", 0, 48), View("projected", 48, 16)))
    yield edge, dict(edge_id="", kind="unknown", producers=(), consumers=("gate",),
                     fan_in=0, n_winners=False, state_bytes=-1, est_bw_gbs=float("inf"), views=(object(),))
    route = dsl.MoeRoutingContract("router", 8, 2, "softmax_topk", False, (.2,), 1)
    yield route, dict(op_id="", experts=1, top_k=9, score_fn="argmax", renormalize=1, prune_taus=(1.1,),
                      k_min=3, root_protected=False, causal_prefix_only=False)
    stats = dsl.estimate_unique_experts(2, 1, 8, expert_counts=(1, 7), expert_weight_bytes=512)
    yield stats, dict(active_rows=6, unique_experts=0, mean_run_len=8, max_run_len=3,
                      expert_weight_bytes=-1, rounded_run_tiles=1)
    batch = dsl.BatchTopology(2, 4, "shared_prefix_ro", heterogeneous_pos=True,
                              parents_per_stream=((-1, 0, 1, 2), (-1, 0, 0, 2)))
    yield batch, dict(max_streams=0, verify_width_per_stream=17, prefix_mode="shared_prefix_rw",
                      stream_isolation="shared", heterogeneous_pos=1, parents_per_stream=((-1,),))
    left, right = WipeSpan("EPISODE_RW", 0, 128), WipeSpan("EPISODE_RW", 128, 256)
    proof = dsl.BatchIsolationProof(((left,), (right,)), (WipeSpan("EPISODE_RW", 0, 256),), 64)
    yield proof, dict(stream_wipes=((left,), (left,)), episode_wipe=(left,), shared_prefix_bytes=-1)
    yield dsl.LoopTopology((0, 1, 1)), dict(shared_pack_ids=(0, -1))
    split = dsl.ProjectionSplitContract("proj", 32, 8, (("qkv", 0, 24), ("gate", 24, 8)))
    yield split, dict(source_op="", total_width=33, channel_align=16, slices=(("gate", 0, 32),))
    tile = dsl.AttentionTileContract("attention", 4, 8, True, True, 512)
    yield tile, dict(op_id="", tile_m=0, kv_splits=33, shared_kv_across_m=0, sram_alias_kv=1, sram_bytes=0)
    proposer = dsl.ProposerTier(1, "neural", 3, 1.5, "draft")
    yield proposer, dict(tier_id=-1, kind="unknown", max_width=0, latency_us=float("inf"), model_name=42)
    spec = dsl.SpeculationTopology("custom", 4, 3, "coupled", (proposer,), (.5, .4, .25), 3.)
    yield spec, dict(tree_kind="unknown", max_verify_m=3, depth=4, verify_mode="unknown",
                     tiers=(proposer, proposer), accept_rates_by_depth=(.5, .2, -1.), expected_active_m=5.)
    provenance = dsl.ProvenanceTag("bf16", "w8a8", ("split_codes",), "calibration", True)
    yield provenance, dict(origin_dtype="", prior_codec=" ", repack_chain=("",),
                           calibration_digest="\n", allow_lossy_repack=1)
    pack = dsl.PiecePack(("codes", "scales"), 4.5, 256, False, 8, 16, .05)
    yield pack, dict(piece_names=("codes", "codes"), bits_per_weight=float("inf"), lut_bytes=-1,
                     is_lossless_repack=True, tile_m_min=0, tile_k_multiple=True, max_kl_mbpb=-1.)
    lowering = dsl.ExecutionCodecLowering("packed", "projection", pack, provenance, "int8_mma",
                                          dsl.FidelityTier.BOUNDED_METRIC)
    yield lowering, dict(lowering_id="", target_family=" ", piece_pack=provenance, provenance=pack,
                         exec_dtype="unknown", expected_codec_receipts=(1,),
                         exactness_tier=dsl.FidelityTier.DISTRIBUTION_EXACT)
    yield dsl.CodecProvenanceReceipt(1, "a", "b", "c", "plain"), dict(
        slot_id=-1, l1_h="", l2_h="", l3_h="", coord_frame="", shared_prefix_ro=1, codec_name=1)
    binding = dsl.VisitBinding((1, 3), "projection", "packed", "shared_prefix", "key")
    yield binding, dict(visit_span=(1, 1), target_family="", lowering_id="", prefix_class="unknown", role="")
    shared_tile = dsl.SharedPrefixAttnTile("attention", kv_tile=64, q_rows_per_tile=4)
    yield shared_tile, dict(op_id="", shared_only=1, kv_tile=0, q_rows_per_tile=True,
                            require_positive_prefix_span=0, fallback_kernel_family="",
                            prefix_kv_splits=0, suffix_mode="unknown", partial_accum_dtype="bf16")
    overlay = dsl.DeploymentOverlay(precision, (edge,), (part,), (route,), batch, (split,), (tile,), spec,
                                    codec_lowerings=(lowering,), visit_bindings=(binding,),
                                    shared_prefix_attn_tiles=(shared_tile,))
    yield overlay, dict(precision=None, sync_contracts=(edge, edge), partitions=(part, part),
                        moe_routing=[route], batch=object(), projection_splits=(part,),
                        attention_tiles=(tile, tile), speculation=proposer, observable_contract=spec,
                        codec_lowerings=(lowering, replace(lowering, exec_dtype="scalar")),
                        visit_bindings=(binding, binding), codec_receipts=(1,),
                        shared_prefix_attn_tiles=(shared_tile, replace(shared_tile, kv_tile=32)))
    yield dsl.SeqSpan(1, 3), dict(lo=4, hi=0)
    segment = dsl.SegmentDemand("y", 6)
    yield segment, dict(segment="", mask=-1)
    yield dsl.AxisDemand((segment,)), dict(segments=(segment, segment), streams=0, route_guard=-1,
                                           history_view=1, usage="unknown")
    window = dsl.WorkWindow("project", 1, 3, 6)
    yield window, dict(op_id="", lo=2, hi=1, mask=1, pos_base=-1, expert_mask=-1, parents=(0,))
    yield dsl.HistoryView("kv", 4, 8, 4, 4, 2), dict(
        slot="", prefix=0, cap=4, shared_length=5, private_length=0, streams=0, read_only=False)
    rect = dsl.ProjectionRectangle("project", 6, 0, 32)
    yield rect, dict(op_id="", mask=0, col_off=-1, col_w=0)
    c = dsl.ObservableContract("single_shot_eval_no_kv", 3, last=0, values=(("y", 6),))
    yield c, dict(mode=None, n=0, prefix=-1, last=4, final=0, parents=(False,), possible_tips=0,
                  labels=8, safety=(("y", 8),), values=(("", 6),), diagnostics=(("y", -1),),
                  aliases=[], prefix_ro=1, compact=1, full=1, local_scan=1, coupled=(1,),
                  unproved_panels=1, channel_align=0, max_lags=(("x", -1),), trainable=(1,),
                  streams=0, finite_scope="unknown")
    cert = dsl.DemandCertificate(c.values, (("project", (6,)),), (), (), (("project", 6),), ())
    yield cert, dict(rows=[], reads=(1,), commits=[], hidden=[], effects=[], checks=[], saved=[],
                     live_vjp=(1,), grad_weights=(1,), forward_edges=[], training_fingerprint=1,
                     zero_grad_weights=(1,), zero_loss=0)
    op = selkie.OpNode("project", selkie.OpKind.Linear, ("x",),
                       (selkie.TensorSpec("y", "f32", (1, 3, 32)),), ("w",))
    recipe = dsl.CausalOpRecipe(op, (6,), (), "x", (32,))
    yield recipe, dict(source=None, read_masks=(True,), expert_order=["x"], quant_input=1,
                       matrix_widths=(None,))
    span = (WipeSpan("ssa:y", 0, 384),)
    plan = dsl.CausalSlicePlan(c, cert, (window,), (rect,), ((("project", 0), 6),), (), (),
                               (("project", "w"),), (("ssa:y", 384),), span, span, span, (),
                               "channel_first", recipes=(recipe,))
    yield plan, dict(contract=None, certificate=None, windows=(rect,), rectangles=(window,),
                     transfers=[], barriers=[], state_reads=[], weight_transfers=[], allocations=[],
                     round_wipe=(1,), episode_wipe=(1,), zero_verify=(1,), history=(window,),
                     split_mode="unknown", witness=None, recipes=(op,), training_graph=object())
    delta = dsl.AlgebraicCostDelta(128, 64, 0, 32)
    yield delta, dict(flops=True, intermediate_bytes=1.5, persistent_bytes="0",
                      weight_traffic_bytes=None)
    profile = dsl.SiliconCostProfile("generic_target", 500.0, 12.0, 20.0, 0.5, 4.0)
    yield profile, dict(sku="", dram_rw_gbs=0.0, min_matrix_tops=-1.0, alu_f32_tops=float("nan"),
                        issue_us=-0.1, serial_drain_us=float("inf"))
    receipt = profile.evaluate_gate(dsl.AlgebraicRuleId.PENDING_VIEW, "k", delta, io_saved=64)
    yield receipt, dict(rule_id="C.pending_view", operand="", delta=None, io_saved_bytes=-1,
                        extra_bytes=True, extra_alu_ops=-1, issues=-1, drains=1.5,
                        penalty_ns=-1.0, net_traffic_bytes=1.0, estimated_ns_saved=float("nan"),
                        aligned=1, admitted=0)
    policy = dsl.AlgebraicExposurePolicy(stage=2, chain_only=True, indexed_loads=True)
    yield policy, dict(stage=3, max_fidelity="Exact0ULP", observe="unknown", fp32_dot_limit=1.0,
                       canonical_kernel=1, finite_vjp=0, chain_only=1, indexed_loads=0,
                       tile=0, gather_penalty=0)
    witness = dsl.AlgebraicRewriteWitness(
        dsl.AlgebraicRuleId.PENDING_VIEW, ("op0",), ("identity_view",), "k", (0, "src"),
        slot="ssa:k", capacity=0, cost_gate=receipt)
    yield witness, dict(rule_id="unknown", before_ops=(), after_ops=("",), operand="",
                        dimensions=(1.5,), fidelity="Exact0ULP", envelope=-1.0, slot=1,
                        capacity=-1, cost_gate=object())
    alloc = selkie.Allocation("ssa:y", "device", 384, 64, "round_temp", True)
    alg_cert = dsl.AlgebraicExposureCertificate(
        (witness,), (("y", 6),), (alloc,), span, span, span, policy, profile)
    yield alg_cert, dict(rewrites=(op,), checks=(("", 1),), allocations=(span,), round_wipe=(1,),
                         episode_wipe=(1,), zero_verify=(1,), policy=None, cost_profile=None,
                         verified=1, witness_digest=123)
    mix_op = selkie.OpNode("mix0", selkie.OpKind.CrossBlockMix, ("a", "b"),
                           (selkie.TensorSpec("m0", "f32", (4, 16)),), ("q0",),
                           attrs=(("S", 2), ("mode", "softmax_read")))
    bank = dsl.GeneratorBank((mix_op,), 4, 16)
    yield bank, dict(messages=(1,), rows=0, width=-1, stable=1, ordered=0,
                     required_materializations=(1,))
    site = dsl.ArithmeticSite(dsl.AlgebraicRuleId.INVERSE_FRAME, frames=("plain", "H_128", "plain"),
                              width=128)
    yield site, dict(op="E.inverse_pair", codec="", observed_intermediate=1, frozen=0,
                     frames=(1,), permutation=(True,), scale=float("nan"), shift=float("inf"),
                     width=-1)


_L1_CASES = tuple(_descriptor_cases())


@pytest.mark.parametrize("record,mutations", _L1_CASES, ids=[type(x).__name__ for x, _ in _L1_CASES])
def test_l1_field_rejection_and_purity(record, mutations):
    _check_pure_descriptor(record)
    assert type(record).__dataclass_params__.frozen and not hasattr(record, "__dict__")
    assert replace(record) == record
    assert {field.name for field in fields(record)} == mutations.keys()
    for name, invalid in mutations.items():
        with pytest.raises(VerificationError):
            replace(record, **{name: invalid})


def test_l1_closed_schema_and_lazy_exports():
    assert {type(x) for x, _ in _L1_CASES} == {
        cls for cls in vars(dsl).values() if is_dataclass(cls) and cls.__module__ == dsl.__name__}
    for name in dsl.__all__:
        assert getattr(selkie, name) is getattr(dsl, name)
    with pytest.raises(AttributeError):
        getattr(selkie, "UndeclaredOverlay")
    forged = dsl.DeploymentOverlay()
    object.__setattr__(forged, "batch", object())
    with pytest.raises(VerificationError):
        _check_pure_descriptor(forged)


def test_lowering_lazy_exports():
    from selkie.lower import dsl as lowering
    from selkie.lower.execution_plan import GridPolicy
    assert selkie.GridPolicy is GridPolicy
    for name in lowering.__all__:
        assert getattr(selkie, name) is getattr(lowering, name)


def test_l1_codec_storage_matches_dense_and_packed_weights():
    assert set(dsl.CODEC_REGISTRY) == {
        "bf16", "fp16", "f32", "fp8_e4m3fn", "w8a8", "w4a8", "q4_g64", "nvfp4", "mxfp8"}
    for codec in dsl.CODEC_REGISTRY:
        weight = WeightSpec("head", (3, 128), codec)
        assert dsl.codec_weight_nbytes(weight.shape, codec) == weight_nbytes(weight)
    assert dsl.codec_weight_nbytes((3, 128), "w8a8") == 64 * 128 + 3 * 4
    assert dsl.codec_weight_nbytes((3, 128), "w4a8") == 3 * (64 + 8)
    assert dsl.codec_weight_nbytes((3, 128), "q4_g64", "float16") == 3 * (64 + 8)
    assert dsl.codec_weight_nbytes((3, 128), "q4_g64") == 3 * (64 + 16)
    assert dsl.CODEC_REGISTRY["w4a8"].signed and not dsl.CODEC_REGISTRY["q4_g64"].signed
    with pytest.raises(TypeError):
        dsl.CODEC_REGISTRY["new"] = dsl.CODEC_REGISTRY["bf16"]


@pytest.mark.parametrize("args", [
    ((), "bf16"), ((True, 128), "bf16"), ((1, 63), "q4_g64"),
    ((2, 7), "w4a8"), ((2, 64), "unknown"), ((1, 64), "q4_g64", "fp8_e4m3fn"),
])
def test_l1_invalid_codec_or_shape(args):
    with pytest.raises(VerificationError):
        dsl.codec_weight_nbytes(*args)


def test_l1_partition_axes_and_alignment():
    spans = ((0, 1, "w8a8", "float32"), (1, 4, "q4_g64", "float16"))
    rows = dsl.StratifiedPartition("head", "rows", spans)
    assert rows.total_extent == 4
    assert rows.partition_weight_nbytes((4, 64)) == 64 * 64 + 4 + 3 * 36
    for axis in ("experts", "visits"):
        part = replace(rows, axis=axis)
        assert part.partition_weight_nbytes((4, 5, 64)) == 64 * 64 + 5 * 4 + 3 * 5 * 36
    with pytest.raises(VerificationError):
        rows.partition_weight_nbytes((5, 64))
    for start in (0, 2):
        with pytest.raises(VerificationError):
            replace(rows, spans=(spans[0], (start, 4, "bf16", "float32")))


def test_l1_expert_occupancy_and_per_expert_tile_rounding():
    balanced = dsl.estimate_unique_experts(2, 1, 8, expert_counts=(4, 4), expert_weight_bytes=512)
    skewed = dsl.estimate_unique_experts(2, 1, 8, expert_counts=(1, 7), expert_weight_bytes=512)
    assert balanced == dsl.ExpertLoadStats(8, 2, 4, 4, 1024, 2)
    assert skewed == dsl.ExpertLoadStats(8, 2, 4, 7, 1024, 3)
    assert dsl.estimate_unique_experts(8, 4, 0) == dsl.ExpertLoadStats(0, 0, 0, 0, 0, 0)
    assert dsl.estimate_unique_experts(128, 4, 16).unique_experts == pytest.approx(4 * 16 ** .58)
    assert dsl.estimate_unique_experts(128, 4, 16, alpha=.5, prune_survival=.5).unique_experts == 8
    assert dsl.estimate_unique_experts(8, 4, 16).unique_experts == 8
    for args in (dict(alpha=2), dict(tile_rows=0), dict(prune_survival=1.1), dict(expert_counts=(1,)),
                 dict(expert_counts=(9, 0)), dict(expert_counts=(8, 8)), dict(expert_weight_bytes=-1)):
        with pytest.raises(VerificationError):
            dsl.estimate_unique_experts(2, 1, 8, **args)


def test_l1_tree_and_loop_derivation():
    for parents in ((0, 0), (-1, -1), (-1, 1), (-1, 2), (-1, True)):
        with pytest.raises(VerificationError):
            dsl.validate_parents_per_stream((parents,), 1, 2)
    loop = dsl.derive_loop_topology(stencil_block(shared=True))
    assert loop.shared_pack_ids == (0, 1, 1, 2)
    assert loop.unique_pack_ids == (0, 1, 2)
    assert loop.reuse_distances == (0, 0, 1, 0)
    assert dsl.LoopTopology((4, 8, 3, 4, 4)).reuse_distances == (0, 0, 0, 3, 1)
    spec = dsl.SpeculationTopology("chain", 4, 3, "greedy", (dsl.ProposerTier(0, "lookup", 3),),
                                   (.5, .4, .25))
    assert spec.expected_accept_len == pytest.approx(1 + .5 + .2 + .05)
    with pytest.raises(VerificationError):
        replace(spec, tree_kind="star")


@pytest.mark.parametrize("kwargs", [dict(row_invariant=False), dict(max_kl_mbpb=.1),
                                   dict(max_delta_mbpb=.1), dict(weight_transform="hadamard_128")])
def test_l1_exact_mode_is_lossless(kwargs):
    with pytest.raises(VerificationError):
        dsl.PrecisionContract(**kwargs)


@pytest.mark.parametrize("record,field,value", [
    ("memory", "unified_host_memory", 1),
    ("law", "fused_epilogue", 0),
    ("sync", "exec_war_drain_us", -.1),
    ("sync", "exec_war_drain_us", float("nan")),
    ("sync", "exec_war_drain_us", True),
    ("sync", "ltw_max_coherent_bytes", -1),
    ("sync", "ltw_max_coherent_bytes", 128.),
    ("sync", "bw_concurrency_cap", 0.),
    ("sync", "bw_concurrency_cap", 1.001),
    ("sync", "bw_concurrency_cap", float("inf")),
])
def test_deployment_hw_fields_fail_closed(record, field, value):
    from dataclasses import replace
    from selkie.hw_knowledge import reference_hw_knowledge

    hw = reference_hw_knowledge("m5_ultra_80c")
    obj = {"memory": hw.memory, "law": hw.execution.staging_laws[0], "sync": hw.sync}[record]
    with pytest.raises(ValueError):
        replace(obj, **{field: value})
    with pytest.raises(ValueError):
        type(obj).from_dict(obj.to_dict() | {field: value})


def test_deployment_hw_nested_legacy_roundtrip():
    from dataclasses import replace
    from selkie.hw_knowledge import HardwareKnowledge, reference_hw_knowledge
    from selkie.target import HARDWARE_PROFILES

    hw = reference_hw_knowledge("m5_ultra_80c")
    assert hw.sync.ltw_max_coherent_bytes == 393_216
    assert hw.memory.unified_host_memory and HARDWARE_PROFILES["m4_max_40c"].knowledge.memory.unified_host_memory
    assert not HARDWARE_PROFILES["a100_sm80"].knowledge.memory.unified_host_memory
    sync = replace(hw.sync, exec_war_drain_us=0., bw_concurrency_cap=.7)
    assert sync.effective_exec_war_drain_us == 0.
    assert hw.sync.effective_exec_war_drain_us == hw.sync.serial_drain_us
    laws = tuple(replace(law, fused_epilogue=True) for law in hw.execution.staging_laws)
    edited = replace(hw, sync=sync, execution=replace(hw.execution, staging_laws=laws))
    data = edited.to_dict()
    assert HardwareKnowledge.from_dict(data) == edited
    del data["memory"]["unified_host_memory"]
    for field in ("exec_war_drain_us", "ltw_max_coherent_bytes", "bw_concurrency_cap"):
        del data["sync"][field]
    for law in data["execution"]["staging_laws"]:
        del law["fused_epilogue"]
    lifted = HardwareKnowledge.from_dict(data)
    assert lifted == replace(hw, memory=replace(hw.memory, unified_host_memory=False),
                             sync=replace(hw.sync, ltw_max_coherent_bytes=0))
    data["sync"]["unknown"] = 0
    with pytest.raises(ValueError):
        HardwareKnowledge.from_dict(data)


def test_deployment_subbyte_and_shared_kv_boundaries():
    from dataclasses import replace
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.hw_solver import WorkloadQuery, select_attention_splits, solve_hardware_plan

    hw = reference_hw_knowledge("m5_ultra_80c")
    q = WorkloadQuery(M=1, N=65, K=2304, allowed_dtypes=("s4",), split_k_candidates=(1,))
    for k, expected in ((256, 0), (288, 8064), (2304, 8064)):
        result = solve_hardware_plan(hw, replace(q, K=k))
        assert dict(result.rationale)["coalescing_bytes"] == expected
    args = dict(kv_heads=8, seq_len=2048)
    assert select_attention_splits(hw, **args, m=8, tile_m=8) == 2
    assert select_attention_splits(hw, **args, m=8, tile_m=4) == 5
    assert select_attention_splits(hw, **args, m=8, tile_m=8, has_sram_fold=False) == 10


def test_deployment_fused_staging_and_panel_advantage():
    from dataclasses import replace
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.hw_solver import WorkloadQuery, solve_hardware_plan
    from selkie.model_sim import col_panel64_penalty

    hw = reference_hw_knowledge("m5_ultra_80c")
    for m in (1, 8, 16):
        assert col_panel64_penalty(hw, m, fused_epilogue=True) == pytest.approx(.437 / .531)
    assert col_panel64_penalty(hw, 17, fused_epilogue=True) > 1
    assert col_panel64_penalty(hw, 8) > 1
    discrete = replace(hw, memory=replace(hw.memory, unified_host_memory=False))
    assert col_panel64_penalty(discrete, 8, fused_epilogue=True) == 1
    nt = next(l for l in hw.execution.staging_laws if l.packing == "prepacked")
    paths = (replace(nt, fused_epilogue=False), replace(nt, layout="col_panel64", fused_epilogue=True))
    measured = replace(hw, execution=replace(hw.execution, staging_laws=paths))
    query = WorkloadQuery(M=8, packing="prepacked", allowed_dtypes=("s8",))
    assert solve_hardware_plan(measured, query).layout == "col_panel64"
    assert solve_hardware_plan(measured, replace(query, fused_epilogue=False)).layout == "nt"


def test_deployment_capability_paths_avoid_chip_literals():
    import ast
    import inspect
    import re
    from selkie import model_sim
    from selkie.optimize import optimize

    chip = re.compile(r"^(apple\d*|sm_?\d+|m[345](_.*)?|v[56]e|tpu_v[56]e_.*)$", re.I)
    for module in (model_sim, inspect.getmodule(optimize)):
        tree = ast.parse(inspect.getsource(module))
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name != "_catalog":
                assert not any(isinstance(n, ast.Constant) and isinstance(n.value, str)
                               and chip.match(n.value) for n in ast.walk(fn)), fn.name


def test_deployment_capability_invariance_across_references():
    from dataclasses import replace
    from selkie.dsl import BatchTopology, DeploymentOverlay
    from selkie.hw_knowledge import REFERENCE_HW_NAMES
    from selkie.lower.hw_solver import WorkloadQuery, solve_hardware_plan
    from selkie.model_sim import resolve_profile, simulate_model
    from selkie.models import shortlist_decoder
    from selkie.optimize import optimize, _default_codecs, _weight_layouts
    from selkie.schedule import schedule_arch, schedule_backend
    from selkie.target import REFERENCE_TARGET_PROFILES

    spec = shortlist_decoder(max_batch=2)
    overlay = DeploymentOverlay(batch=BatchTopology(2, 4))
    for name in REFERENCE_HW_NAMES:
        p = REFERENCE_TARGET_PROFILES[name]
        opaque = replace(p, key=replace(p.key, arch="anonymous", sku="opaque",
                                        backend="unknown", device_uuid="new"))
        raw = resolve_profile(p.hw)
        assert schedule_arch(raw) == schedule_arch(p)
        assert schedule_backend(raw) == schedule_backend(p)
        assert _default_codecs(opaque) == _default_codecs(p)
        assert _weight_layouts(opaque, 8) == _weight_layouts(p, 8)
        q = WorkloadQuery(M=1, N=65, allowed_dtypes=tuple(sorted({a.b_dtype for a in p.hw.atoms})))
        assert solve_hardware_plan(opaque, q) == solve_hardware_plan(p, q)
        before = simulate_model(spec, p, overlay=overlay)
        for profile in (opaque, raw):
            assert simulate_model(spec, profile, overlay=overlay) == replace(before, target_sku=profile.key.sku)
        assert optimize(spec, opaque, m=8).best == optimize(spec, p, m=8).best


@pytest.mark.parametrize("name", ["m5_ultra_80c", "h100_sm90", "tpu_v5e_1"])
def test_deployment_prices_mixed_weights_batch_and_route_survival(name):
    from dataclasses import replace
    from selkie.dsl import (BatchTopology, DeploymentOverlay, MoeRoutingContract,
                            PrecisionContract, StratifiedPartition)
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.model_sim import simulate_model, weight_nbytes
    from selkie.models import sparse_decoder

    spec = stencil_block(max_batch=2, vocab=32768, precision="bf16")
    hw = reference_hw_knowledge(name)
    overlay = DeploymentOverlay(precision=PrecisionContract("opt_in_quality_gated", max_delta_mbpb=1.),
                                batch=BatchTopology(2, 4))
    before = simulate_model(spec, hw, overlay=overlay)
    explicit = simulate_model(stencil_block(max_batch=2, vocab=32768, precision="bf16"), hw, m=4, overlay=replace(overlay, batch=None))
    assert before.m == 4 and before.state_bytes == explicit.state_bytes
    assert before.scratch_bytes == explicit.scratch_bytes
    assert before.wall_ms_per_round == explicit.wall_ms_per_round
    assert before.tok_per_s == explicit.tok_per_s
    assert before.gpu_tok_per_s == explicit.gpu_tok_per_s
    assert before.tok_per_s == pytest.approx(2000 / before.wall_ms_per_round)
    head = next(w for p in spec.weight_packs for w in p.weights if w.repack_role == "lm_head")
    partition = StratifiedPartition(head.name, "rows", (
        (0, 64, "w8a8", "float32"), (64, spec.vocab, "w4a8", "float32")))
    mixed = simulate_model(spec, hw, overlay=replace(overlay, partitions=(partition,)))
    assert mixed.weight_bytes == before.weight_bytes - weight_nbytes(head) + partition.partition_weight_nbytes(head.shape)
    assert mixed.lm_head < before.lm_head and mixed.moe == before.moe
    route = MoeRoutingContract("l0.experts", 4, 2, "sigmoid_bias", prune_taus=(.6,))
    pruned = simulate_model(spec, hw, overlay=replace(overlay, moe_routing=(route,)))
    assert pruned.moe < before.moe and pruned.dense == before.dense
    roots = replace(overlay, batch=BatchTopology(2, 1))
    assert simulate_model(spec, hw, overlay=roots).moe == simulate_model(
        spec, hw, overlay=replace(roots, moe_routing=(route,))).moe


def test_deployment_loop_reuse_requires_resident_pack():
    from dataclasses import replace
    from selkie.dsl import DeploymentOverlay
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.models import sparse_decoder
    from selkie.model_sim import simulate_model

    spec = stencil_block(shared=True)
    hw = reference_hw_knowledge("m5_ultra_80c")
    levels = tuple(replace(l, full_hit_bytes=1, partial_hit_tail_bytes=1)
                   if l.kind == "hw_cache" else l for l in hw.memory.levels)
    cold = replace(hw, memory=replace(hw.memory, levels=levels))
    args = dict(m=1, overlay=DeploymentOverlay())
    assert simulate_model(spec, hw, **args).dense < simulate_model(spec, cold, **args).dense


def _verify_mutations(value, bad):
    assert {f.name for f in fields(value)} == bad.keys()
    for name, invalid in bad.items():
        with pytest.raises(ValueError):
            replace(value, **{name: invalid})


def test_controls_layout_and_reject_corruption():
    from struct import unpack_from
    from selkie.lower.dsl import StreamControlBlock, TopologyControlBlock
    from selkie.lower.execution_plan import RoundControlBlock

    stream = StreamControlBlock(pos=7, active_M=3, bucket_M=4, tree_depth=1, seed=17, ring_cursor=7,
                                tokens=(42, 33, 9), anc=(-1, 0, 0), row_pos=(7, 8, 8),
                                tree_mask=(1, 3, 5))
    control = TopologyControlBlock((stream,))
    raw = control.pack()
    assert len(raw) == 384 and unpack_from("<3Q", raw, 256) == (1, 3, 5)
    assert TopologyControlBlock.unpack(raw) == control
    legacy = control.to_legacy_rcb()
    assert RoundControlBlock.unpack(legacy.pack()) == legacy and legacy.seed == 17
    assert legacy.anc == (-1, 0, 0, -2, -2, -2, -2, -2)
    _verify_mutations(stream, dict(pos=-1, seed=1 << 64, ltw_epoch=True, active_M=5, bucket_M=17,
                                  tree_depth=4, conv_cursor=-1, ring_cursor=1024, kv_span=4097,
                                  flash_splits=0, flags=-1, max_ctx=7, tokens=(1, 2, -1),
                                  anc=(-1, 0, 2), row_pos=(7, 8, 4096), tree_mask=(1, 3, 7)))
    _verify_mutations(control, dict(streams=(stream, StreamControlBlock())))
    for offset in (60, 76, 140, 204, 280, 383):
        corrupt = bytearray(raw)
        corrupt[offset] ^= 1
        with pytest.raises(VerificationError):
            TopologyControlBlock.unpack(corrupt)
    for malformed in (b"", raw[:-1], raw * 17, raw + b"\0"):
        with pytest.raises(VerificationError):
            TopologyControlBlock.unpack(malformed)
    wide = StreamControlBlock(active_M=16, bucket_M=16, tree_depth=15, tokens=tuple(range(16)),
                              row_pos=tuple(range(16)), anc=tuple(range(-1, 15)),
                              tree_mask=tuple((2 << i) - 1 for i in range(16)))
    assert StreamControlBlock.unpack(wide.pack()) == wide
    for streams in ((wide,), (stream, stream)):
        with pytest.raises(VerificationError):
            TopologyControlBlock(streams).to_legacy_rcb()


def test_closed_capability_paths():
    import ast
    import inspect
    import re
    from selkie.lower import dsl as lowering, hw_solver

    pattern = re.compile(r"apple\d+|sm_?\d+|m[345]_(max|ultra)|v[56]e", re.I)
    for module in (dsl, lowering, hw_solver):
        tree = ast.parse(inspect.getsource(module))
        assert not [x.value for x in ast.walk(tree) if isinstance(x, ast.Constant)
                    and type(x.value) is str and pattern.search(x.value)]


def _speculation():
    return dsl.SpeculationTopology("chain", 4, 3, "coupled",
                                   (dsl.ProposerTier(0, "lookup", 3, latency_us=2.5),
                                    dsl.ProposerTier(1, "neural", 1)), (.8, .6, .3), 3.5)


def _fixture():
    model = stencil_block(max_len=128, max_verify_m=4, max_batch=2)
    overlay = dsl.DeploymentOverlay(
        batch=dsl.BatchTopology(2, 4, heterogeneous_pos=True),
        sync_contracts=(dsl.SyncContract("visibility", "barrier_device", ("embedding",), ("l0.mix",)),),
        attention_tiles=(dsl.AttentionTileContract("l0.attention", 4, 2, True, True, 4096),),
        moe_routing=(dsl.MoeRoutingContract("l0.experts", 4, 2, "sigmoid_bias"),),
        projection_splits=(dsl.ProjectionSplitContract("l0.q", 802, 2,
                           (("qkv", 0, 546), ("o_gate", 546, 256))),))
    return model, overlay


def test_all_targets_and_opaque_identities():
    from selkie.schedule import schedule_backend
    from selkie.hw_knowledge import REFERENCE_HW_NAMES
    from selkie.lower import dsl as lowering
    from selkie.lower.execution_plan import verify_execution_plan
    from selkie.lower.tpu_plan import verify_tpu_execution_plan
    from selkie.target import REFERENCE_TARGET_PROFILES

    model, overlay = _fixture()
    pair = selkie.qwen4_speculative_pair(selkie.Qwen4Config.tiny())
    topology = _speculation()
    load = dsl.estimate_unique_experts(8, 2, 4, expert_weight_bytes=128)
    seen = []
    for name in REFERENCE_HW_NAMES:
        profile = REFERENCE_TARGET_PROFILES[name]
        opaque = replace(profile, key=replace(profile.key, arch="unknown", sku="opaque",
                                               backend="anonymous", device_uuid="different"))
        def decisions(target):
            return (lowering.lower_sync_edge(overlay.sync_contracts[0], target),
                    lowering.solve_attention_tile(target, kv_heads=8, m=4, tile_m=4, seq_len=64),
                    lowering.select_moe_dispatch_for_load(target, weight_codec="bf16", load=load),
                    lowering.simulate_speculative_round(pair, topology, target, ctx=16))

        before = decisions(profile)
        assert before == decisions(opaque) == decisions(profile.knowledge)
        assert before[2].weight_traffic_bytes == load.expert_weight_bytes
        spec = before[3]
        assert spec.proposer_ms == .0025 and spec.target_ms > 0 and spec.draft_ms > 0
        assert spec.tok_per_s == pytest.approx(1000 * topology.expected_accept_len / spec.wall_ms)
        backend = schedule_backend(profile)
        metal = backend in ("metal4_nax", "metal3_simdgroup")
        if backend == "cuda_cute":
            deployment = replace(overlay, projection_splits=(), batch=dsl.BatchTopology(1, 4))
        elif metal:
            deployment = overlay
        else:
            deployment = replace(overlay, projection_splits=())
        plan = lowering.lower_overlay_to_target(model, deployment, opaque, ctx=64)
        assert plan == lowering.lower_overlay_to_target(model, deployment, profile.knowledge, ctx=64)
        assert plan.ctx == 64
        assert plan.sync_decisions == (before[0],) and plan.attention_tiles[0].kv_splits == 2
        assert len(plan.batch_isolation.stream_wipes) == (1 if backend == "cuda_cute" else 2)
        assert plan.moe_dispatches[0].weight_traffic_bytes > 0
        if metal:
            assert plan.projection_splits[0].views[1].offset == 546 * 2
        seen.append(plan.backend)
        if plan.tpu_plan:
            verify_tpu_execution_plan(plan.tpu_plan, opaque)
        elif plan.cuda_launches:
            assert plan.cuda_storage[2] == "__rcb__"
            assert plan.cuda_launches["l0.attention"][0].kernel_shape == (4, 2, 2)
        else:
            verify_execution_plan(plan.execution_plan)
    assert len(seen) == 9 and seen.count("cuda_cute") == 5 and seen.count("tpu_pallas") == 2
    assert "metal4_nax" in seen


def test_target_decision_field_rejections():
    from selkie.lower import dsl as lowering
    from selkie.hw_knowledge import reference_hw_knowledge

    model, overlay = _fixture()
    hw = reference_hw_knowledge("m5_ultra_80c")
    plan = lowering.lower_overlay_to_target(model, overlay, hw, ctx=64)
    _verify_mutations(plan, dict(backend="none", physical_plan=42, sync_decisions=(0,),
                                 batch_isolation=True, projection_splits=((),), attention_tiles=None,
                                 moe_dispatches=(None,), execution_plan=None, cuda_launches={},
                                 cuda_storage=(), tpu_plan=True, ctx=0, logical_storage_witness=((0, 1, 0, 1),)))
    _verify_mutations(plan.sync_decisions[0], dict(edge_id="", barrier=0, latency_delta_us=float("nan")))
    _verify_mutations(plan.attention_tiles[0], dict(tile_m=0, kv_splits=33, sram_bytes=-1, sram_alias_kv=1))
    _verify_mutations(plan.projection_splits[0], dict(views=(), sync_contract=overlay.sync_contracts[0]))
    _verify_mutations(plan.moe_dispatches[0], dict(dispatch="other", precision_mode="", weight_traffic_bytes=-1))
    report = lowering.SpeculativeRoundReport(2., 1., .2, .5)
    _verify_mutations(report, dict(expected_accept_len=0, target_ms=0, draft_ms=-1,
                                   proposer_ms=float("inf"), streams=17))


def test_sync_limits_depend_on_capabilities():
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.dsl import lower_sync_edge
    from selkie.lower.execution_plan import BarrierKind

    hw = reference_hw_knowledge("m5_ultra_80c")
    device = dsl.SyncContract("edge", "barrier_device", ("a",), ("b",))
    war = replace(device, kind="barrier_war")
    assert lower_sync_edge(device, hw).barrier == BarrierKind.DEVICE_RAW
    assert lower_sync_edge(war, hw).barrier == BarrierKind.EXEC_WAR
    fast = replace(hw, sync=replace(hw.sync, exec_war_drain_us=.01))
    assert lower_sync_edge(war, fast).latency_delta_us == .01 - hw.sync.serial_drain_us
    pdl = replace(device, kind="pdl_overlap")
    assert lower_sync_edge(pdl, reference_hw_knowledge("h100_sm90")).barrier == BarrierKind.PDL_OVERLAP
    ltw = replace(device, kind="ltw_continuation", fan_in=4, n_winners=2, state_bytes=393216)
    chain = replace(device, kind="sram_chain", state_bytes=32768)
    cap = hw.sync.bw_concurrency_cap * hw.memory.main_level().read_gbs
    views = (View("A", 0, 8, 4, 16), View("A", 8, 8, 4, 16))
    region = replace(device, kind="concurrent_region", views=views, est_bw_gbs=cap)
    for valid in (region, chain, ltw):
        assert lower_sync_edge(valid, hw).barrier == BarrierKind.NONE
    for invalid in (replace(region, views=()), replace(region, est_bw_gbs=cap+.01),
                    replace(region, views=(views[0], replace(views[1], offset=7))),
                    replace(chain, state_bytes=32769), replace(ltw, fan_in=1),
                    replace(ltw, state_bytes=393217), replace(ltw, n_winners=5), pdl):
        with pytest.raises(VerificationError):
            lower_sync_edge(invalid, hw)
    for invalid in (ltw, region, pdl):
        with pytest.raises(VerificationError):
            lower_sync_edge(invalid, reference_hw_knowledge("tpu_v6e_1"))


def test_attention_alias_and_dispatch_paths():
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.dsl import select_moe_dispatch_for_load, solve_attention_tile

    hw = reference_hw_knowledge("m5_ultra_80c")
    tpu = reference_hw_knowledge("tpu_v6e_1")
    args = dict(kv_heads=8, m=8, tile_m=8, seq_len=128, raw_kv_sram_bytes=32768)
    plan = solve_attention_tile(hw, **args, sram_alias_kv=True)
    assert plan.sram_bytes == 32768 and plan.kv_splits == 2
    with pytest.raises(VerificationError):
        solve_attention_tile(hw, **args)
    with pytest.raises(VerificationError):
        solve_attention_tile(hw, **args, sram_alias_kv=True, has_sram_fold=False)
    small = dsl.estimate_unique_experts(8, 2, 2)
    large = dsl.estimate_unique_experts(8, 2, 512)
    for target, load, fused, expected in ((hw, small, False, "ballot_grouped_mv"),
                                          (hw, large, False, "grouped_gemm"),
                                          (tpu, small, False, "ragged_dot"),
                                          (tpu, large, True, "pipelined_fused")):
        result = select_moe_dispatch_for_load(target, weight_codec="bf16", load=load, fused_epilogue=fused)
        assert result.dispatch == expected


def test_invalid_model_bindings_and_precision_gates():
    from selkie.lower.dsl import verify_deployment_overlay, verify_batch_isolation
    from selkie.hw_knowledge import reference_hw_knowledge

    model, overlay = _fixture()
    hw = reference_hw_knowledge("m5_ultra_80c")
    split, tile, route = overlay.projection_splits[0], overlay.attention_tiles[0], overlay.moe_routing[0]
    policy = dsl.PrecisionContract("opt_in_quality_gated", max_kl_mbpb=.25)
    head = dsl.StratifiedPartition("lm_head", "rows", ((0, 256, "w4a8", "float32"),))
    for change in (
        dict(partitions=(head,)),
        dict(precision=policy, partitions=(replace(head, weight_name="missing"),)),
        dict(precision=policy, partitions=(replace(head, spans=((0, 255, "bf16", "f32"),)),)),
        dict(precision=replace(policy, max_kl_mbpb=.26)), dict(precision=replace(policy, row_invariant=False)),
        dict(sync_contracts=(replace(overlay.sync_contracts[0], producers=("l0.q",)),)),
        dict(attention_tiles=(replace(tile, op_id="l0.q"),)),
        dict(attention_tiles=(replace(tile, sram_bytes=32784),)),
        dict(batch=dsl.BatchTopology(3, 4)), dict(batch=dsl.BatchTopology(1, 8)),
        dict(moe_routing=(replace(route, op_id="l0.q"),)),
        dict(moe_routing=(replace(route, score_fn="softmax"),)),
        dict(moe_routing=(replace(route, experts=5),)),
        dict(moe_routing=(replace(route, prune_taus=(.1,)),)),
        dict(moe_routing=(route, replace(route, op_id="l0.moe"))),
        dict(projection_splits=(replace(split, source_op="l0.mix"),)),
        dict(projection_splits=(replace(split, slices=(("first", 0, 2), ("rest", 2, 800))),)),
    ):
        with pytest.raises(VerificationError):
            verify_deployment_overlay(model, replace(overlay, **change), hw)
    with pytest.raises(VerificationError):
        verify_batch_isolation(model, overlay.batch, shared_prefix_bytes=128)
    with pytest.raises(VerificationError):
        verify_batch_isolation(model, replace(overlay.batch, prefix_mode="shared_prefix_ro"),
                               stream_state_bytes=129, shared_prefix_bytes=128)
    allowed = replace(overlay, precision=policy, partitions=(head,),
                      moe_routing=(replace(route, prune_taus=(.25,)),))
    assert verify_deployment_overlay(model, allowed, hw).complete_wipe_plan


def test_tree_controls_and_draft_bounds():
    from selkie.lower.dsl import StreamControlBlock, TopologyControlBlock, simulate_speculative_round
    from selkie.hw_knowledge import reference_hw_knowledge

    a = StreamControlBlock(active_M=3, bucket_M=4, tree_depth=1, tokens=(0, 1, 2), anc=(-1, 0, 0),
                           tree_mask=(1, 3, 5), row_pos=(0, 1, 1))
    b = replace(a, pos=10, ring_cursor=10, row_pos=(10, 11, 11, 0) + (0,) * 12)
    block = TopologyControlBlock((a, b))
    batch = dsl.BatchTopology(2, 4, heterogeneous_pos=True, parents_per_stream=((-1, 0, 0, 1),) * 2)
    assert len(block.pack(batch)) == 768
    for invalid in (replace(batch, heterogeneous_pos=False), dsl.BatchTopology(1, 4),
                    replace(batch, parents_per_stream=((-1, 0, 1, 2),) * 2)):
        with pytest.raises(VerificationError):
            block.pack(invalid)
    pair = selkie.qwen4_speculative_pair(selkie.Qwen4Config.tiny())
    hw, topology = reference_hw_knowledge("m5_ultra_80c"), _speculation()
    with pytest.raises(VerificationError):
        simulate_speculative_round(replace(pair, max_draft_tokens=2), topology, hw, ctx=16)
    with pytest.raises(VerificationError):
        simulate_speculative_round(pair, replace(topology, tree_kind="custom"), hw, ctx=16)
    with pytest.raises(VerificationError):
        simulate_speculative_round(pair, replace(topology, tiers=(dsl.ProposerTier(
            0, "neural", 1, model_name="wrong"),)), hw, ctx=16)
    bad = replace(pair.draft, contract=replace(pair.draft.contract, rng_isolated=False))
    with pytest.raises(ValueError):
        simulate_speculative_round(replace(pair, draft=bad), topology, hw, ctx=16)


@pytest.mark.parametrize("name", ["m5_ultra_80c", "tesla_t4_sm75", "tpu_v6e_1"])
def test_specialized_batch_and_stratified_expert_load(name):
    from selkie.lower.dsl import lower_overlay_to_target
    from selkie.hw_knowledge import reference_hw_knowledge

    model, overlay = _fixture()
    hw = reference_hw_knowledge(name)
    overlay = replace(overlay, batch=dsl.BatchTopology(1, 1), attention_tiles=(), projection_splits=(),
                      precision=dsl.PrecisionContract("opt_in_quality_gated", max_delta_mbpb=.5,
                                                      allow_emulated=True))
    base = lower_overlay_to_target(model, overlay, hw, ctx=16)
    expert = dsl.StratifiedPartition("l0.gu", "experts", (
        (0, 2, "w8a8", "float32"), (2, 4, "nvfp4", "float32")))
    if base.execution_plan:
        mixed = lower_overlay_to_target(model, replace(overlay, partitions=(expert,)), hw, ctx=16)
        assert mixed.moe_dispatches[0].weight_traffic_bytes > base.moe_dispatches[0].weight_traffic_bytes
    else:
        with pytest.raises(VerificationError):
            lower_overlay_to_target(model, replace(overlay, partitions=(expert,)), hw, ctx=16)
    specialized = base.physical_plan.model
    assert model.max_batch == 2 and model.max_verify_m == 4
    assert specialized.max_batch == specialized.max_verify_m == 1
    assert all(s.shape[0] == 1 for s in specialized.state_slots)
    assert all(t.shape[:2] == (1, 1) for n in specialized.ops for t in n.outputs)
    if base.cuda_launches:
        assert base.cuda_launches["l0.q"][0].kernel_shape == (1, 802, 128)
    elif base.execution_plan:
        assert base.execution_plan.bucket_m == 1
    else:
        assert base.tpu_plan.portable.model is specialized


def test_emulation_and_transform_legality():
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.dsl import verify_deployment_overlay

    model, overlay = _fixture()
    hw = reference_hw_knowledge("tesla_t4_sm75")
    policy = dsl.PrecisionContract("opt_in_quality_gated", max_delta_mbpb=.5)
    part = dsl.StratifiedPartition("lm_head", "rows", ((0, 256, "bf16", "float32"),))
    overlay = replace(overlay, partitions=(part,), precision=policy)
    with pytest.raises(VerificationError, match="emulated"):
        verify_deployment_overlay(model, overlay, hw)
    verify_deployment_overlay(model, replace(overlay, precision=replace(policy, allow_emulated=True)), hw)
    small = selkie.qwen4_35b_a3b(selkie.Qwen4Config.tiny())
    with pytest.raises(VerificationError, match="128-channel"):
        verify_deployment_overlay(small, dsl.DeploymentOverlay(
            precision=replace(policy, weight_transform="hadamard_128")))
    for transform in ("hadamard_128", "rmsnorm_plus1_fold", "channel_smooth"):
        verify_deployment_overlay(model, dsl.DeploymentOverlay(
            precision=replace(policy, weight_transform=transform)))


def test_ltw_capacity_bounds_both_selection_and_guardrails():
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.lower.hw_solver import WorkloadQuery, check_hardware_guardrails, solve_hardware_plan

    hw = reference_hw_knowledge("m5_ultra_80c")
    query = WorkloadQuery(M=8, N=2048, K=2304, split_k_candidates=(8,))
    unlimited = replace(hw, sync=replace(hw.sync, ltw_max_coherent_bytes=0))
    plan = solve_hardware_plan(unlimited, query)
    assert plan.sync_mode == "ltw_slab"
    partials = int(dict(plan.rationale)["workspace_bytes"])
    for limit, allowed in ((1, False), (partials - 1, False), (partials, True)):
        capped = replace(hw, sync=replace(hw.sync, ltw_max_coherent_bytes=limit))
        assert dict(check_hardware_guardrails(capped, plan, query))["G7_LTW_PROFITABLE"] is allowed
        assert (solve_hardware_plan(capped, query).sync_mode == "ltw_slab") is allowed


def _with_host_weight(model):
    first, *rest = model.weight_packs
    weight, *tail = first.weights
    pack = replace(first, weights=(replace(weight, placement="host_ram"), *tail))
    return replace(model, weight_packs=(pack, *rest))


def test_legacy_unified_profile_counts_host_weights_against_device_ram():
    from selkie.target import REFERENCE_TARGET_PROFILES, TargetProfile

    original = REFERENCE_TARGET_PROFILES["m4_max_40c"]
    data = original.to_dict()
    del data["hw"]["memory"]["unified_host_memory"]
    migrated = TargetProfile.from_dict(data)
    assert migrated.knowledge.memory.unified_host_memory
    model = _with_host_weight(selkie.qwen4_35b_a3b(selkie.Qwen4Config(max_batch=8)))
    report = selkie.simulate_model(model, migrated, m=4, ctx=4096)
    assert report.host_weight_bytes > 0
    assert report.peak_ram_bytes == (report.weight_bytes + report.host_weight_bytes
                                     + report.state_bytes + report.scratch_bytes)
    data["hw"]["memory"]["unified_host_memory"] = False
    assert not TargetProfile.from_dict(data).knowledge.memory.unified_host_memory


def test_raw_hardware_retains_mesh_and_legacy_schedule_family():
    from selkie.model_sim import resolve_profile
    from selkie.schedule import schedule_backend
    from selkie.target import TPU_HARDWARE_PROFILES

    profile = TPU_HARDWARE_PROFILES["tpu_v6e_4"]
    raw = resolve_profile(profile.knowledge)
    assert raw.tpu.mesh == profile.tpu.mesh and raw.tpu.chips == 4
    assert raw.tpu.ici_bw_gbs == profile.tpu.ici_bw_gbs
    assert raw.tpu.ici_latency_us == profile.tpu.ici_latency_us
    for name in ("m4_max_40c", "m5_ultra_80c", "m5_pro_20c"):
        legacy = resolve_profile(name)
        assert schedule_backend(resolve_profile(legacy.knowledge)) == schedule_backend(legacy)


def test_stream_manifest_covers_every_physical_slot_and_rejects_wrong_offsets():
    model, overlay = _fixture()
    batch = replace(overlay.batch, prefix_mode="shared_prefix_ro")
    slots = tuple(s for s in model.state_slots if s.lifetime == "episode")
    required = sum(s.nbytes for s in slots) // model.max_batch
    with pytest.raises(VerificationError):
        selkie.verify_batch_isolation(model, batch, stream_state_bytes=required - 1)
    proof = selkie.verify_batch_isolation(model, batch, stream_state_bytes=required, shared_prefix_bytes=128)
    assert proof.episode_wipe == tuple(WipeSpan(s.name, 0, s.nbytes) for s in slots)
    for b, spans in enumerate(proof.stream_wipes):
        assert spans == tuple(WipeSpan(s.name, b * s.nbytes // 2, (b + 1) * s.nbytes // 2) for s in slots)
    first, second = proof.stream_wipes
    for bad in (second[:-1], (first[0], *second[1:]),
                (replace(second[0], start=second[0].start + 1), *second[1:])):
        with pytest.raises(VerificationError):
            replace(proof, stream_wipes=(first, bad))
    alias = replace(slots[0], alias_group="SHARED_PREFIX_RO")
    with pytest.raises(VerificationError):
        selkie.verify_batch_isolation(replace(model, state_slots=tuple(
            alias if s == slots[0] else s for s in model.state_slots)), batch)
    plan = selkie.lower_overlay_to_target(model, overlay, "m5_ultra_80c", ctx=64)
    allocations = {s.name: s.nbytes for s in plan.execution_plan.slots}
    assert plan.batch_isolation.episode_wipe == proof.episode_wipe
    implicit = selkie.lower_overlay_to_target(model, dsl.DeploymentOverlay(), "m5_ultra_80c", ctx=64)
    assert implicit.batch_isolation == plan.batch_isolation
    incomplete = replace(proof, episode_wipe=proof.episode_wipe[:-1],
                         stream_wipes=(first[:-1], second[:-1]))
    with pytest.raises(VerificationError):
        replace(plan, batch_isolation=incomplete)
    for span in proof.episode_wipe:
        assert allocations[span.allocation] == span.stop


def test_stream_coordinates_and_legacy_conversion_bounds():
    stream = selkie.StreamControlBlock(pos=1025, ring_cursor=1, active_M=3, bucket_M=4,
                                       tree_depth=2, tokens=(3, 2, 1), anc=(-1, 0, 1),
                                       row_pos=(1025, 1026, 1027), tree_mask=(1, 3, 7))
    for edit in (dict(ring_cursor=0), dict(tree_depth=1), dict(row_pos=(1024, 1025, 1026)),
                 dict(row_pos=(1025, 1026, 1026))):
        with pytest.raises(VerificationError):
            replace(stream, **edit)
    for edit in (dict(flags=16), dict(flash_splits=1025)):
        with pytest.raises(VerificationError):
            selkie.TopologyControlBlock((replace(stream, **edit),)).to_legacy_rcb()


def test_speculation_requires_feasible_depth_and_unchanged_shared_weights():
    pair = selkie.qwen4_speculative_pair(selkie.Qwen4Config.tiny())
    tree = replace(_speculation(), tree_kind="custom", accept_rates_by_depth=(1., 1., 1.),
                   expected_active_m=4.)
    overlay = dsl.DeploymentOverlay(batch=dsl.BatchTopology(1, 4, parents_per_stream=((-1, 0, 0, 0),)))
    with pytest.raises(VerificationError):
        selkie.simulate_speculative_round(pair, tree, "m5_ultra_80c", ctx=16, overlay=overlay)
    part = dsl.StratifiedPartition("lm_head", "rows", ((0, 128, "w8a8", "float32"),))
    changed = dsl.DeploymentOverlay(precision=_quality_policy(), partitions=(part,))
    with pytest.raises(VerificationError, match="shared"):
        selkie.simulate_speculative_round(pair, _speculation(), "m5_ultra_80c", ctx=16, overlay=changed)


def _quality_policy():
    return dsl.PrecisionContract("opt_in_quality_gated", max_delta_mbpb=.5)


@pytest.mark.parametrize("target", ["h100_sm90", "tpu_v6e_1"])
def test_backend_contracts_change_launches_or_fail_closed(target):
    from selkie.target import REFERENCE_TARGET_PROFILES

    model, fixture = _fixture()
    profile = REFERENCE_TARGET_PROFILES[target]
    cuda_batch = dsl.BatchTopology(1, 4, parents_per_stream=((-1, 0, 1, 2),))
    overlay = replace(fixture, precision=_quality_policy(), projection_splits=(),
                      batch=cuda_batch if not profile.tpu else fixture.batch)

    def lower(**features):
        return selkie.lower_overlay_to_target(model, replace(overlay, **features), profile, ctx=64)

    def launches(plan):
        return plan.tpu_plan.launches if profile.tpu else plan.cuda_launches

    base = lower()
    assert base.ctx == 64
    head = dsl.StratifiedPartition("lm_head", "rows", ((0, 256, "bf16", "float32"),))
    converted = lower(partitions=(head,))
    weight = next(w for pack in converted.physical_plan.model.weight_packs
                  for w in pack.weights if w.name == head.weight_name)
    assert (weight.codec, weight.scale_dtype) == ("bf16", "float32")
    assert launches(converted) != launches(base)
    tile = overlay.attention_tiles[0]
    route = overlay.moe_routing[0]
    edge = overlay.sync_contracts[0]
    batch_change = (dict(batch=dsl.BatchTopology(1, 1), attention_tiles=(replace(tile, tile_m=1),))
                    if not profile.tpu else dict(batch=dsl.BatchTopology(1, 4)))
    for change in (batch_change,
                   dict(attention_tiles=(replace(tile, kv_splits=4),)),
                   dict(attention_tiles=(replace(tile, tile_m=2),)),
                   dict(moe_routing=()), dict(sync_contracts=())):
        assert launches(lower(**change)) != launches(base)
    war = dsl.SyncContract("reuse", "barrier_war", ("l0.key",), ("l0.value",))
    assert launches(lower(sync_contracts=(war,))) != launches(lower(sync_contracts=()))
    pdl = replace(edge, kind="pdl_overlap")
    if profile.tpu:
        with pytest.raises(VerificationError):
            lower(sync_contracts=(pdl,))
    else:
        from types import MappingProxyType
        from selkie.backends.cuda_cute.graph_runner import build_cuda_graph_plan
        with pytest.raises(TypeError):
            base.cuda_launches["embedding"] = ()
        edited = dict(base.cuda_launches)
        edited["embedding"] = (replace(edited["embedding"][0], grid=(1, 1, 1)),)
        with pytest.raises(VerificationError):
            replace(base, cuda_launches=MappingProxyType(edited))
        overlap = lower(sync_contracts=(pdl,))
        assert overlap.cuda_launches["embedding"][-1].policy.pdl_trigger
        assert pdl in overlap.cuda_launches["l0.mix"][0].policy.waits
        graph = build_cuda_graph_plan(overlap, arch=profile.key.arch)
        assert [(graph.nodes[e.src_id].op_id, graph.nodes[e.dst_id].op_id)
                for e in graph.edges if e.kind == "PDL_OVERLAP"] == [("embedding", "l0.mix")]
        with pytest.raises(VerificationError):
            selkie.lower_overlay_to_target(model, replace(overlay, sync_contracts=(pdl,)),
                                           REFERENCE_TARGET_PROFILES["a100_sm80"], ctx=64)
        for bad_batch in (fixture.batch,
                          dsl.BatchTopology(1, 4, parents_per_stream=((-1, 0, 0, 1),))):
            with pytest.raises(VerificationError, match="cuda_cute"):
                lower(batch=bad_batch)
    mixed = replace(head, spans=((0, 128, "w8a8", "float32"), (128, 256, "bf16", "float32")))
    region = dsl.SyncContract("siblings", "concurrent_region", ("l0.key",), ("l0.value",),
                              views=(View("l0.key", 0, 64), View("l0.value", 0, 64)))
    for change in (dict(partitions=(mixed,)), dict(projection_splits=fixture.projection_splits),
                   dict(precision=replace(overlay.precision, weight_transform="hadamard_128")),
                   dict(moe_routing=(replace(route, prune_taus=(.25,)),)),
                   dict(moe_routing=(replace(route, renormalize=False),)),
                   dict(sync_contracts=(region,)),
                   dict(sync_contracts=(replace(edge, kind="sram_chain", state_bytes=4096),)),
                   dict(sync_contracts=(replace(edge, kind="ltw_continuation", fan_in=2, state_bytes=4096),))):
        with pytest.raises(VerificationError):
            lower(**change)


def test_sync_endpoints_resolve_slices_and_transitive_hazards():
    from selkie.hw_knowledge import reference_hw_knowledge

    model, overlay = _fixture()
    hw = reference_hw_knowledge("m5_ultra_80c")
    split = overlay.projection_splits[0]
    region = selkie.lower_projection_split(model, split, concurrent_consumer="l0.key").sync_contract
    selkie.verify_deployment_overlay(model, replace(overlay, sync_contracts=(region,)), hw)
    edge = overlay.sync_contracts[0]
    for bad in (replace(region, producers=("qkv",)),
                replace(region, producers=("qkv",), consumers=("l0.pending_k",)),
                replace(region, producers=("l0.key",), consumers=("l0.value",),
                        views=(View("unrelated", 0, 64), View("elsewhere", 0, 64))),
                replace(edge, kind="barrier_war"),
                replace(edge, kind="barrier_war", consumers=("l0.attention_norm",)),
                replace(edge, kind="sram_chain", state_bytes=16)):
        with pytest.raises(VerificationError):
            selkie.verify_deployment_overlay(model, replace(overlay, sync_contracts=(bad,)), hw)


def _memory_limit(hw, limit):
    levels = tuple(replace(level, full_hit_bytes=limit, partial_hit_tail_bytes=limit)
                   if level.kind == "main" else level for level in hw.memory.levels)
    return replace(hw, memory=replace(hw.memory, levels=levels))


@pytest.mark.parametrize("target", ["m5_ultra_80c", "h100_sm90", "tpu_v6e_1"])
def test_final_device_allocation_limit(target):
    from selkie.hw_knowledge import reference_hw_knowledge
    from selkie.ops import OpKind

    model, overlay = _fixture()
    hw = reference_hw_knowledge(target)
    overlay = replace(overlay, projection_splits=(),
                      batch=dsl.BatchTopology(1, 4) if target == "h100_sm90" else overlay.batch)
    report = selkie.lower_overlay_to_target(model, overlay, hw, ctx=64)
    spec = report.physical_plan.model
    weights = sum(weight_nbytes(w) for pack in spec.weight_packs for w in pack.weights
                  if w.placement == "device")
    if report.execution_plan:
        allocated = sum(s.nbytes for s in report.execution_plan.slots)
    elif report.cuda_launches:
        rows = spec.max_batch * spec.max_verify_m
        attn = max(4 * rows * dict(op.attrs)["H"] * (dict(op.attrs)["HD"] + 2) * report.flash_splits
                   for op in spec.ops if op.op in (OpKind.GQAAttention, OpKind.SparseIndexerAttention))
        allocated = weights + sum(size for _, _, size in report.cuda_storage[0]) + attn
    else:
        allocated = weights + sum(s.nbytes for s in spec.state_slots if s.lifetime == "episode")
        allocated += report.tpu_plan.scratch_bytes
    selkie.lower_overlay_to_target(model, overlay, _memory_limit(hw, allocated), ctx=64)
    with pytest.raises(VerificationError, match="memory"):
        selkie.lower_overlay_to_target(model, overlay, _memory_limit(hw, allocated - 1), ctx=64)


@pytest.mark.parametrize("target", ["h100_sm90", "tpu_v6e_1"])
def test_host_weights_are_admitted_separately(target):
    from selkie.target import REFERENCE_TARGET_PROFILES

    config = selkie.Qwen4Config(layers=2) if target == "h100_sm90" else selkie.Qwen4Config.tiny()
    model = _with_host_weight(selkie.qwen4_35b_a3b(config))
    host = sum(weight_nbytes(w) for pack in model.weight_packs for w in pack.weights
               if w.placement == "host_ram")
    assert host > 0
    profile = REFERENCE_TARGET_PROFILES[target]
    if profile.tpu:
        small = replace(profile, tpu=replace(profile.tpu, host_ram_bytes=host))
    else:
        level = REFERENCE_TARGET_PROFILES["tpu_v6e_1"].hw.memory.host_level()
        level = replace(level, full_hit_bytes=host - 1, partial_hit_tail_bytes=host - 1)
        memory = replace(profile.hw.memory, levels=(*profile.hw.memory.levels, level))
        small = replace(profile, hw=replace(profile.hw, memory=memory))
    selkie.lower_overlay_to_target(model, dsl.DeploymentOverlay(), profile, ctx=16)
    with pytest.raises(VerificationError, match="host"):
        selkie.lower_overlay_to_target(model, dsl.DeploymentOverlay(), small, ctx=16)


def test_metal_split_scalar_and_sram_alignment():
    from selkie.hw_knowledge import reference_hw_knowledge

    model, overlay = _fixture()
    hw = reference_hw_knowledge("m5_ultra_80c")
    tile = overlay.attention_tiles[0]
    with pytest.raises(VerificationError):
        replace(tile, sram_bytes=1025)
    with pytest.raises(VerificationError):
        selkie.solve_attention_tile(hw, kv_heads=8, m=4, tile_m=4, seq_len=64,
                                    has_sram_fold=False, raw_kv_sram_bytes=1025)
    second = replace(tile, op_id="l1.attention", kv_splits=4)
    with pytest.raises(VerificationError, match="split"):
        selkie.lower_overlay_to_target(model, replace(overlay, attention_tiles=(tile, second)), hw, ctx=64)


def test_simulation_uses_shared_precision_and_bounds_checks():
    model, fixture = _fixture()
    head = dsl.StratifiedPartition("lm_head", "rows", ((0, 256, "w4a8", "float32"),))
    route = replace(fixture.moe_routing[0], prune_taus=(.25,))
    for overlay in (dsl.DeploymentOverlay(partitions=(head,)),
                    dsl.DeploymentOverlay(moe_routing=(route,)),
                    dsl.DeploymentOverlay(precision=replace(_quality_policy(), row_invariant=False))):
        for verify in (dsl.verify_overlay_structure, selkie.verify_deployment_overlay):
            with pytest.raises(VerificationError):
                verify(model, overlay)
        with pytest.raises(VerificationError):
            selkie.simulate_model(model, "m5_ultra_80c", overlay=overlay, ctx=64)
    oversized = dsl.DeploymentOverlay(batch=dsl.BatchTopology(3, 4))
    with pytest.raises(VerificationError, match="precision"):
        selkie.simulate_model(model, "m5_ultra_80c", ctx=64, overlay=fixture, codec_override="w4a8")
    zero_budget = replace(fixture, precision=dsl.PrecisionContract("opt_in_quality_gated"))
    with pytest.raises(VerificationError, match="precision"):
        selkie.simulate_model(model, "m5_ultra_80c", ctx=64, overlay=zero_budget, codec_override="w4a8")
    draft = selkie.models.shortlist_decoder(tiny=True, max_len=128, max_verify_m=4)
    with pytest.raises(VerificationError, match="draft"):
        selkie.simulate_model(draft, "m5_ultra_80c", ctx=64,
                              overlay=dsl.DeploymentOverlay(precision=_quality_policy()),
                              codec_override="w4a8")
    with pytest.raises(VerificationError):
        selkie.simulate_model(model, "m5_ultra_80c", ctx=64, overlay=oversized)
    report = selkie.simulate_model(model, "m5_ultra_80c", ctx=64, overlay=oversized,
                                   allow_extrapolation=True)
    assert report.extrapolated and report.tok_per_s == pytest.approx(3000 / report.wall_ms_per_round)
    single = stencil_block(max_batch=1)
    explicit = dsl.DeploymentOverlay(batch=dsl.BatchTopology(1, 4))
    assert selkie.simulate_model(single, "m5_ultra_80c", m=4) == selkie.simulate_model(
        single, "m5_ultra_80c", overlay=explicit)


@pytest.mark.parametrize("target", ["m5_ultra_80c", "h100_sm90", "tpu_v5e_1"])
def test_simulation_prices_equal_size_head_and_expert_formats(target):
    from selkie.hw_knowledge import reference_hw_knowledge

    model, fixture = _fixture()
    hw = reference_hw_knowledge(target)
    overlay = dsl.DeploymentOverlay(batch=fixture.batch, precision=_quality_policy())
    implicit = selkie.simulate_model(model, hw, m=4, ctx=64, e_l=2.)
    explicit = selkie.simulate_model(model, hw, overlay=overlay, ctx=64, e_l=2.)
    assert implicit.wall_ms_per_round == explicit.wall_ms_per_round
    assert implicit.tok_per_s == explicit.tok_per_s == pytest.approx(4000 / explicit.wall_ms_per_round)
    assert implicit.gpu_tok_per_s == explicit.gpu_tok_per_s == pytest.approx(4000 / explicit.gpu_ms_per_round)

    def price(codec, name):
        head = dsl.StratifiedPartition("lm_head", "rows", (
            (0, 64, "w8a8", "float32"), (64, 256, codec, "float16")))
        expert = dsl.StratifiedPartition(name, "experts", ((0, 4, codec, "float16"),))
        return selkie.simulate_model(model, hw, ctx=64, overlay=replace(overlay, partitions=(head, expert)))

    signed, affine, floating = (price(codec, "l0.gu") for codec in ("w4a8", "q4_g64", "nvfp4"))
    assert signed.weight_bytes == affine.weight_bytes == floating.weight_bytes
    assert len({r.lm_head for r in (signed, affine, floating)}) == 3
    assert len({r.moe for r in (signed, affine, floating)}) == 3
    down = price("w4a8", "l0.down")
    assert down.weight_bytes == signed.weight_bytes and down.moe != signed.moe
    assert down.lm_head == signed.lm_head and down.attention == signed.attention


@pytest.mark.parametrize("target", ["m5_ultra_80c", "tpu_v6e_1"])
def test_simulation_attention_tiles_control_time_and_scratch(target):
    model, fixture = _fixture()

    def price(width, splits, share=True, **options):
        tiles = tuple(dsl.AttentionTileContract(op.op_id, width, splits, share)
                      for op in model.ops if op.op.value == "GQAAttention")
        overlay = dsl.DeploymentOverlay(batch=fixture.batch, attention_tiles=tiles)
        return selkie.simulate_model(model, target, overlay=overlay, ctx=64, **options)

    one, many = price(4, 1), price(4, 32)
    assert one.flash_splits == 1 and many.flash_splits == 32
    assert one.attention != many.attention and one.scratch_bytes < many.scratch_bytes
    assert price(4, 2).attention != price(1, 2).attention
    assert price(4, 2).attention != price(4, 2, False).attention
    assert price(4, 2, False).scratch_bytes == price(1, 2, True).scratch_bytes
    assert price(4, 2, False).attention == pytest.approx(price(1, 2, True).attention)
    with pytest.raises(VerificationError, match="flash_splits"):
        price(4, 2, flash_splits=1)


def test_simulation_prices_split_dispatches_and_sync_deltas():
    from selkie.hw_knowledge import reference_hw_knowledge

    model, fixture = _fixture()
    split = fixture.projection_splits[0]
    region = selkie.lower_projection_split(model, split, concurrent_consumer="l0.key").sync_contract
    hw = reference_hw_knowledge("m5_ultra_80c")
    overlay = dsl.DeploymentOverlay(batch=fixture.batch, projection_splits=(split,))

    def price(edge=None, target=hw):
        deployed = replace(overlay, sync_contracts=(edge,) if edge else ())
        return selkie.simulate_model(model, target, overlay=deployed, ctx=64)

    serial = price()
    assert serial.dense != selkie.simulate_model(model, hw, m=4, ctx=64).dense
    overlap = price(region)
    assert overlap.dense + overlap.norm_act < serial.dense + serial.norm_act
    edge = fixture.sync_contracts[0]
    for contract, target in (
        (region, hw),
        (replace(edge, kind="sram_chain", state_bytes=4096), hw),
        (replace(edge, kind="ltw_continuation", state_bytes=4096, fan_in=4), hw),
        (replace(edge, kind="pdl_overlap"), reference_hw_knowledge("h100_sm90")),
    ):
        delta = selkie.lower_sync_edge(contract, target).latency_delta_us
        assert delta != 0
        if contract.kind == "concurrent_region":
            # Co-scheduling displaces one serial device barrier.
            delta -= target.sync.serial_drain_us
        assert price(contract, target).overheads - price(target=target).overheads == pytest.approx(delta / 1000)

    # Duplicate physical sync edges under different IDs must be rejected (no double credit).
    chain_a = replace(edge, edge_id="chain_a", kind="sram_chain", state_bytes=4096)
    chain_b = replace(edge, edge_id="chain_b", kind="sram_chain", state_bytes=4096)
    with pytest.raises(VerificationError, match="duplicate synchronization"):
        selkie.verify_deployment_overlay(model, replace(overlay, sync_contracts=(chain_a, chain_b)), hw)

    # Whole-model simulation respects ltw_max_coherent_bytes just like hw_solver.
    from selkie.target import REFERENCE_TARGET_PROFILES
    m5 = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    capped = replace(m5, hw=replace(m5.hw, sync=replace(m5.hw.sync, ltw_max_coherent_bytes=1)))
    uncapped = selkie.simulate_model(model, m5, m=4, ctx=64, split_k_qkv=4, use_calibrated_draft=False)
    blocked = selkie.simulate_model(model, capped, m=4, ctx=64, split_k_qkv=4, use_calibrated_draft=False)
    assert blocked.overheads != uncapped.overheads
