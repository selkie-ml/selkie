"""CPU checks for demand closure, rewrite proofs and cost-guided extraction."""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import pytest

import selkie as sk
from selkie.contracts import VerificationError
from selkie.dsl import (AlgebraicExposurePolicy, DeploymentOverlay, ObservableContract,
                        ProjectionSplitContract, StratifiedPartition, SyncContract)
from selkie.ir import OpNode, WeightSpec, build_visit_template_table, materialize_sibling_epochs
from selkie.lower import algebraic_exposure as algebra
from selkie.lower import fusion
from selkie.lower import fusion_cost as cost
from selkie.lower import prefusion as pre
from selkie.lower.causal_slice import _rectangles, _writes, specialize_causal_slice
from selkie.lower.execution_plan import LaunchNode
from selkie.lower.tpu_schedule import load_tpu_v1
from selkie.models.inkling import inkling_2_mini
from selkie.ops import OpKind as K
from selkie.target import SYNTHETIC_M5U_PROFILE
from selkie.verifier import _check_projection

ROOT = Path(__file__).resolve().parents[1]


def _closed(demand, segments=(32, 32, 64), *, locked=0, role="none", batched=False, unproved=False):
    contract = ObservableContract("prefill_chunk", 3, channel_align=64, unproved_panels=unproved)
    shape = (sum(segments), 64)
    weight = WeightSpec("w", (2, *shape) if batched else shape, "bf16", repack_role=role)
    attrs = dict(segments=segments, codec=weight.codec)
    op = OpNode("proj", K.Linear, ("x",), (), (weight.name,), attrs=tuple(attrs.items()))
    masks = _writes(op, attrs, demand, contract, {"w": weight}, (), locked)
    for mode in ("row_first", "channel_first"):
        _check_projection(op, masks, _rectangles(op, masks, mode), contract, mode, weight, locked)
    return masks


def test_projection_component_closure():
    assert _closed((1, 0, 2)) == (1, 1, 2)
    for opts in (dict(locked=128), dict(role="lm_head"), dict(batched=True), dict(unproved=True)):
        assert _closed((1, 0, 2), **opts) == (3, 3, 3)
    assert _closed((1, 2, 4, 1), (32, 96, 16, 48)) == (3, 3, 5, 5)
    assert _closed((1, 2, 4, 1), (32, 80, 16, 64)) == (7, 7, 7, 1)
    closed = {d: _closed(d) for d in product(range(8), repeat=3)}
    for limit, expected in ((4, 729), (8, 19683)):
        # Each row bit can be absent, newly demanded or already present.
        pairs = [(a, b) for a, b in product(range(limit), repeat=2) if a & b == a]
        count = 0
        for triple in product(pairs, repeat=3):
            small, large = zip(*triple)
            assert all(a & b == a for a, b in zip(closed[small], closed[large]))
            count += 1
        assert count == expected

    def work(masks):
        return sum(mask.bit_count() * width for mask, width in zip(masks, (32, 32, 64)))

    rows = tuple(product(range(4), repeat=3))
    assert sum(work((a | b | c,) * 3 if a != b else (a, b, c)) for a, b, c in rows) == 13312
    assert sum(work(closed[d]) for d in rows) == 10240


def test_ordered_assignment_seals():
    model = sk.llama3_8b(layers=4)

    def variant(word):
        visits = []
        for letter, visit in zip(word, model.visits, strict=True):
            if letter == "B":
                norm, *rest = visit.ops
                attrs = tuple((k, 2 * v if k == "eps" else v) for k, v in norm.attrs)
                visit = replace(visit, ops=(replace(norm, attrs=attrs), *rest))
            visits.append(visit)
        return replace(model, visits=tuple(visits))

    a, b = map(variant, ("ABAA", "ABBA"))
    ta, tb = map(build_visit_template_table, (a, b))
    assert (ta.key_ids, tb.key_ids) == ((0, 1, 0, 2), (0, 1, 1, 2))
    assert ta.template_digests == tb.template_digests
    assert pre.template_family_key(ta) == pre.template_family_key(tb)
    key = pre.assignment_seal_key(a, ta)
    assert key == pre.assignment_seal_key(replace(a), replace(ta))
    assert key != pre.assignment_seal_key(b, tb)
    assert key != pre.assignment_seal_key(a, replace(ta, key_ids=tb.key_ids))
    assert key != pre.assignment_seal_key(a, replace(ta, template_ids=tb.template_ids))
    for opts in (dict(boundary_tags=("tail",)), dict(relocation_tags=("kv",)), dict(regime="prefill")):
        assert key != pre.assignment_seal_key(a, ta, **opts)


def test_precondition_lattice():
    a = pre.SemanticPrecondition(observations=frozenset({"decoded_value"}), max_abs_err=.5,
                                 divisibility=(("channels", 24),), max_bf16_ulp=1)
    b = replace(a, rounding_guards=frozenset({"fp32_accum"}), max_abs_err=.25,
                divisibility=(("channels", 16),), max_bf16_ulp=2)
    c = replace(b, divisibility=(("rows", 4),), alias_facts=frozenset({"disjoint_output"}))
    meet, join = pre.meet_preconditions, pre.join_preconditions
    assert meet(a, b) == replace(a, divisibility=(("channels", 8),), max_bf16_ulp=2)
    assert join(a, b) == replace(b, divisibility=(("channels", 48),), max_bf16_ulp=1)
    for x, y, z in product((a, b, c), repeat=3):
        for f, g in ((meet, join), (join, meet)):
            assert f(x, x) == x and f(x, y) == f(y, x)
            assert f(f(x, y), z) == f(x, f(y, z))
            assert f(x, g(x, y)) == x
        assert pre.precondition_covers(join(x, y), x)
        assert pre.precondition_covers(x, meet(x, y))
        assert pre.precondition_covers(x, y) == (meet(x, y) == y)


def test_semantic_barriers():
    safe_gain = dict(gain_power_of_two=True, gain_group_constant=True)
    for opts in (dict(group_size=32, **safe_gain), dict(codec="mxfp8", **safe_gain),
                 dict(scale_dtype="e8m0", **safe_gain), dict(gain_group_constant=True),
                 dict(gain_power_of_two=True)):
        assert not pre.check_rewrite_legality("static_gamma_fold", **opts)[0]
    for boundary in ("tanh", "inverse_rms", "softmax"):
        assert not pre.check_rewrite_legality("reassociate", crosses=(boundary,))[0]
    for rule, dtype in product(("read_norm_quant", "reduction", "softmax", "router_dot"),
                               ("bf16", "fp16")):
        assert not pre.check_rewrite_legality(rule, acc_dtype=dtype)[0]
    assert not pre.check_rewrite_legality("mix_down_up_preserved", sticky_round=False)[0]


def test_prefusion_real_witnesses_and_rehashed_tampering():
    spec = sk.llama3_8b(layers=4)
    contract = ObservableContract("prefill_chunk", 4, last=4, finite_scope="declared",
                                  values=((spec.post_ops[-1].outputs[0].name, 15),))
    policy = AlgebraicExposurePolicy(2, chain_only=True, indexed_loads=True)
    cert = algebra.expose_algebraic_dead_work(spec, specialize_causal_slice(spec, contract), policy)
    lifted = algebra.expose_algebraic_dead_work_templates(spec, contract, policy)
    assert cert.rewrites and not lifted.used_fallback
    for corrupt in (replace(cert, verified=False), replace(cert, witness_digest="forged")):
        with pytest.raises(VerificationError):
            pre.build_prefusion_plan(spec, corrupt, contract=contract)
    for source in (lifted, cert):
        plan = pre.build_prefusion_plan(spec, source, contract=contract)
        pre.verify_prefusion(spec, plan)
        assert plan.consumed_witness_digests
        assert plan.consumed_witness_count == len(source.rewrites)
        assert any(r.rule == "read_norm_quant" for r in plan.applied_rewrites)
        assert all(r.mode == "commit" and r.rule != "unified_kv_range" for r in plan.applied_rewrites)
        assert any(r.mode == "variant" and r.rule == "unified_kv_range" for r in plan.variant_choices)
    assert not pre.build_prefusion_plan(spec, allow_variants=False).variant_choices
    with pytest.raises(VerificationError):
        pre.verify_prefusion(spec, replace(plan, digest="forged"))
    first, *rest = plan.applied_rewrites
    for changes in (dict(acc_dtype="bf16"), dict(rule="static_gamma_fold"),
                    dict(rule="tanh_reassociate"), dict(op_ids=("missing",))):
        bad = replace(plan, applied_rewrites=(replace(first, **changes), *rest))
        with pytest.raises(VerificationError):
            pre.verify_prefusion(spec, replace(bad, digest=pre.prefusion_digest(bad)))
    duplicate = replace(plan, applied_rewrites=(*plan.applied_rewrites, replace(first, rewrite_id="copy")))
    with pytest.raises(VerificationError):
        pre.verify_prefusion(spec, replace(duplicate, digest=pre.prefusion_digest(duplicate)))
    variant, *rest = plan.variant_choices
    bad = replace(plan, variant_choices=(replace(variant, acc_dtype="fp16"), *rest))
    with pytest.raises(VerificationError):
        pre.verify_prefusion(spec, replace(bad, digest=pre.prefusion_digest(bad)))


def test_grouped_gamma_fold_never_commits():
    spec = sk.llama3_8b(layers=1, codec="mxfp8")
    plan = pre.build_prefusion_plan(spec, allow_static_gamma_fold=True)
    pre.verify_prefusion(spec, plan)
    assert any("gamma" in r.rule for r in plan.rejected_rewrites)
    assert not any("gamma" in r.rule for r in plan.applied_rewrites + plan.variant_choices)


def test_preserved_rank64_mix():
    spec = inkling_2_mini(tiny=True)
    plan = pre.build_prefusion_plan(spec, allow_unpreserved_mix_reassoc=True)
    pre.verify_prefusion(spec, plan)
    rank64 = next(o.op_id for o in spec.ops if o.op is K.GatedLowRankMix and dict(o.attrs)["rank"] == 64)
    mix = next(r for r in plan.applied_rewrites if rank64 in r.op_ids)
    assert mix.rule == "mix_down_up_preserved" and mix.sticky_round and mix.acc_dtype == "f32"
    assert any(rank64 in r.op_ids for r in plan.rejected_rewrites)
    bad = replace(plan, applied_rewrites=tuple(replace(r, sticky_round=False) if r is mix else r
                                               for r in plan.applied_rewrites))
    with pytest.raises(VerificationError):
        pre.verify_prefusion(spec, replace(bad, digest=pre.prefusion_digest(bad)))


def test_all_stock_table_overlays():
    paths = sorted((ROOT / "tables").glob("*.json"))
    assert len(paths) == 13
    for path in paths:
        original = path.read_bytes()
        raw = json.loads(original)
        base = cost.load_fusion_cost_profile_from_table(path)
        for overlay in (None, dict(issue_us=None, has_pdl=None),
                        dict(issue_us=.25, has_pdl=None, l2_gbs=float("inf")),
                        dict(issue_us=.75, has_pdl=True, n_cores=42)):
            data = raw if overlay is None else dict(raw, fusion_cost_v1=overlay)
            stripped = cost.strip_fusion_cost_overlay(data)
            assert stripped == raw and stripped is not data
            profile = cost.load_fusion_cost_profile_from_table(data)
            values = overlay or {}
            assert profile.issue_us == (values.get("issue_us") or base.issue_us)
            assert profile.has_pdl is (values.get("has_pdl") or base.has_pdl)
            assert profile.n_cores == values.get("n_cores", base.n_cores)
            assert profile.l2_gbs == base.l2_gbs
            assert data.get("fusion_cost_v1") is overlay
            if path.stem.startswith("tpu_"):
                assert load_tpu_v1(path.stem).arch == stripped["arch"]
        assert path.read_bytes() == original


def test_carbon_cost_signs_and_noise_gate():
    ref = cost.M5_ULTRA_CARBON_REFERENCE
    assert ref.issue_us == .1536 and ref.raw_barrier_us == 2.7925
    sweep = dict(ref.overlay_v1)["barrier_sweep_drain_us"]
    assert sweep == 3.312
    profile = replace(ref, raw_barrier_us=sweep)
    # Synthetic decompositions of the two measured cases. Each removed
    # boundary saves an issue and a RAW drain. C1 also saves 1 us of body.
    for rows, observed_c1, observed_c3 in ((1, -7.92, -12.50), (4, -7.46, -11.10)):
        c1 = 2 * cost.delta_fuse_us(1, 1, 1.5, rows * 2048, profile).delta_us
        c3 = 3 * cost.delta_fuse_us(1, 1, 2, rows * 5120, profile).delta_us
        assert c1 == pytest.approx(-7.92, abs=.03)
        assert c3 == pytest.approx(-10.41 if rows == 1 else -10.46, abs=.01)
        assert c1 * observed_c1 > 0 and c3 * observed_c3 > 0
    for tau in (3.312, 5.):
        p = replace(profile, raw_barrier_us=tau)
        before = cost.delta_fuse_us(1, 1, 2, 0, p)
        after = cost.delta_fuse_us(1, 1, 2, 0, p, sole_fence=False)
        assert (726 - 679) * (before.delta_us - after.delta_us) == pytest.approx(-47 * tau)
        assert before.accepted and not after.accepted
        assert not cost.delta_fuse_us(1, 1, 2, 0, p, noise_us=10).accepted
        assert cost.delta_fuse_us(1, 1, 2, 0, p, sole_fence=False, use_gate=False).accepted


def test_split_k_crossover():
    ref = cost.M5_ULTRA_CARBON_REFERENCE
    for splits, expected in ((32, 280.), (160, 56.), (240, 56.)):
        strategy, unified, cascade = cost.select_kv_attention_strategy(
            56., 79.7, split_k=splits, profile=ref)
        assert unified == pytest.approx(expected)
        assert strategy == ("cascade" if splits == 32 else "unified")
        assert unified - cascade == pytest.approx(200.3 if splits == 32 else -23.7)
    assert cost.split_cost_us(56, 1, 1024, 2, ref) == cost.split_cost_us(56, 1, 0, 0, ref)
    assert cost.split_cost_us(56, 160, 1024, 2, ref) == pytest.approx(
        56 + 2 + ref.issue_us + ref.raw_barrier_us + 2 * 160 * 1024 / (1000 * ref.l2_gbs))


def test_serial_topk_and_replicated_input():
    p = cost.M5_ULTRA_CARBON_REFERENCE
    vec = cost.KernelFootprint(32, 128, 0, 32, 1024, 1024, 0, 65536, False)
    scalar = replace(vec, serial_lanes=1)
    body = cost.estimate_kernel_body_us(vec, p)
    assert body - cost.estimate_kernel_body_us(scalar, p) < 0
    repeated = replace(vec, replicated_input_bytes=65536)
    phi = cost.compute_occupancy(vec, p).occupancy_fraction
    extra = cost.estimate_kernel_body_us(repeated, p) - body
    assert extra == pytest.approx(31 * 65536 / (1000 * max(p.l2_gbs, p.dram_read_gbs) * phi))
    assert extra > p.issue_us + p.raw_barrier_us


def test_discrete_residency_cliffs():
    p = cost.M5_ULTRA_CARBON_REFERENCE
    base = cost.KernelFootprint(160, 128, 16384, 32, 0, 0, 0, 1, False)
    cliff = cost.check_residency_cliff(base, replace(base, tg_mem_bytes=29392), p)
    assert cliff.crossed_cliff and cliff.rollback_recommended
    assert (cliff.base_occ.active_tgs_per_core, cliff.fused_occ.active_tgs_per_core) == (2, 1)
    assert (cliff.base_occ.occupancy_fraction, cliff.fused_occ.occupancy_fraction) == (1., .5)
    b300 = cost.load_fusion_cost_profile_from_table(ROOT / "tables" / "nvidia_sm103_mig1g.json")
    assert b300.tmem_cols == 512
    for changes in (dict(tmem_cols=513), dict(tg_mem_bytes=232449),
                    dict(regs_per_thread=b300.max_regs_per_thread + 1)):
        fused = replace(base, **changes)
        assert cost.check_residency_cliff(base, fused, b300).rollback_recommended
        assert cost.estimate_kernel_body_us(fused, b300) == float("inf")


def test_coscheduling_and_placement():
    p = replace(cost.M5_ULTRA_CARBON_REFERENCE, handoff_us=2., dram_read_gbs=840.)
    dma = cost.KernelFootprint(160, 128, 0, 32, 840000, 0, 0, 0, False)
    mma = replace(dma, dram_read_bytes=0, flops=24000000, use_matrix=True)
    assert cost.delta_coschedule_us((dma, mma), p) == pytest.approx(-1)
    assert cost.delta_coschedule_us((dma, dma), p) == pytest.approx(0)
    serial = replace(p, has_intra_encoder_concurrency=False)
    assert cost.delta_coschedule_us((dma, mma), serial) == 0
    assert cost.placement_cost_us(10., p, handoff_count=2, handoff_bytes=4000, link_gbs=4.) == 16.


def test_shared_producer_exhaustive():
    solvers = (cost.solve_shared_producer_tree_baseline, cost.solve_shared_producer_single_flip_baseline,
               cost.solve_shared_producer_family)
    misses = [0, 0, 0]
    count = 0
    for k, w, r, m in product(range(2, 7), range(1, 13), range(1, 7), range(1, 10)):
        count += 1
        optimum = min(k * m, w + k * r)
        options = [o for i in range(k) for o in (cost.ConsumerOption(str(i), "own", m),
                   cost.ConsumerOption(str(i), "read", r, frozenset({"p"})))]
        assert cost.select_coordinated_producers({"p": w}, options)[2] == optimum
        for i, solve in enumerate(solvers):
            solution = solve(k, w, r, m)
            n = sum(solution.switches)
            assert solution.cost == (w if n else 0) + n * r + (k - n) * m
            misses[i] += solution.cost != optimum
    assert count == 3240 and misses == [1028, 1028, 0]


def test_coordinated_heterogeneous_consumers():
    options = []
    for consumer, read in (("a", 1), ("b", 2), ("c", 6)):
        options.extend((cost.ConsumerOption(consumer, "materialize", 5),
                        cost.ConsumerOption(consumer, "reuse", read, frozenset({"p"}))))
    expected = frozenset({"p"}), {"a": "reuse", "b": "reuse", "c": "materialize"}, 14
    assert cost.select_coordinated_producers({"p": 6}, options) == expected
    assert cost.select_coordinated_producers({"p": 6}, options[::-1]) == expected
    # A second shared producer can retire the one selected by the first consumer.
    options = (cost.ConsumerOption("a", "own", 1, frozenset({"x"})),
               cost.ConsumerOption("a", "reuse", 0, frozenset({"y"})),
               cost.ConsumerOption("b", "reuse", 0, frozenset({"y"})))
    assert cost.select_coordinated_producers({"x": 5, "y": 8}, options) == (
        frozenset({"y"}), {"a": "reuse", "b": "reuse"}, 8)


def _arithmetic(*rows):
    source = sk.llama3_8b(layers=1)
    add = next(o for o in source.ops if o.op is K.ElementwiseAct)
    ops = []
    for name, *inputs in rows:
        attrs = dict(add.attrs, op="add" if len(inputs) == 2 else "sigmoid")
        ops.append(replace(add, op_id=name, inputs=tuple(inputs), attrs=tuple(sorted(attrs.items())),
                           outputs=(replace(add.outputs[0], name=name),)))
    return replace(source, pre_ops=tuple(ops), post_ops=(), visits=(), state_slots=(), commit_bindings=())


def _partition(g, *groups):
    regions = []
    for group in groups:
        root = g.ops[group[0]]
        match = fusion._Match(g, root)
        match.nodes.update(g.ops[i] for i in group)
        pattern = "elementwise_chain" if len(group) > 1 else "op:" + root.op.value
        regions.append(fusion._region(g, pattern, match))
    return replace(fusion.fuse_model(g.model), ops=tuple(regions))


def test_convex_contraction_orders_intervening_ancestor_first():
    spec = _arithmetic(("u", "x"), ("z", "q"), ("w", "u", "z"))
    g = fusion._Graph(spec, None, (), False, True)
    assert g.dependencies[2] == {0, 1}
    assert g.available((g.ops[0], g.ops[2])) and g.is_convex({0, 2})
    graph = fusion.fuse_model(spec, discover_clusters=True)
    assert [f.member_indices for f in graph.ops] == [(1,), (0, 2)]
    fusion.verify_fused_graph(graph, proof_carrying=True)
    alternative = _partition(g, (0,), (1, 2))
    fusion.verify_fused_graph(alternative, proof_carrying=True)
    z, uw = graph.ops
    for regions in ((uw, z), (uw,), (z, z, uw), (replace(z, outputs=()), uw),
                    (z, replace(uw, inputs=("x",))), (z, replace(uw, outputs=())),
                    (z, replace(uw, ops=(g.ops[0], g.ops[1])))):
        with pytest.raises(VerificationError):
            fusion.verify_fused_graph(replace(graph, ops=regions), proof_carrying=True)


def test_cycle_and_nonconvex_partitions():
    spec = _arithmetic(("u", "x"), ("z", "u"), ("w", "u", "z"))
    g = fusion._Graph(spec, None, (), False, True)
    assert not g.is_convex({0, 2})
    with pytest.raises(VerificationError):
        fusion.verify_fused_graph(_partition(g, (0, 2), (1,)), proof_carrying=True)
    # Two individually convex pairs, each depending on the other pair.
    crossed = _arithmetic(("a", "x"), ("b", "q"), ("c", "a", "b"), ("d", "b", "a"))
    g = fusion._Graph(crossed, None, (), False, True)
    assert g.is_convex({0, 2}) and g.is_convex({1, 3})
    graph = _partition(g, (0, 2), (1, 3))
    assert not fusion._topological(g, graph.ops)
    with pytest.raises(VerificationError):
        fusion.verify_fused_graph(graph, proof_carrying=True)


def test_late_sibling_choice_and_real_fences():
    plain = sk.llama3_8b(layers=1)
    spec = materialize_sibling_epochs(plain)
    legacy = fusion.fuse_model(spec)
    assert legacy == fusion.fuse_model(spec, allow_sibling_fusion=False)
    assert len(legacy.ops) == 20
    early = fusion.fuse_model(spec, allow_sibling_fusion=True)
    guided = fusion.fuse_model(spec, cost_guided=True, proof_carrying_verify=True)
    assert early.ops == guided.ops == fusion.fuse_model(plain).ops
    assert len(guided.ops) == 16
    assert {"fanout_linear", "dense_swiglu"} <= {f.pattern for f in early.ops}
    for model, expected, graph in ((spec, 23, legacy), (plain, 19, guided)):
        # The unchanged backend can compile both structural partitions
        # directly by retaining or removing the optional scheduling hints.
        compiled = sk.compile_model_metal4(model, ar_inplace=False)
        assert compiled.graph.ops == graph.ops
        assert sum(isinstance(op, LaunchNode) for e in compiled.execution_plan.epochs
                   for op in e.ops) == expected
    fenced = fusion.fuse_model(spec, cost_guided=True, allow_sibling_fusion=False)
    assert not {"fanout_linear", "dense_swiglu"} & {f.pattern for f in fenced.ops}
    with pytest.raises(VerificationError):
        fusion.verify_fused_graph(replace(early, allow_sibling_fusion=False), proof_carrying=True)
    overlay = DeploymentOverlay(sync_contracts=(SyncContract(
        "sync", "barrier_device", ("l0.q_proj",), ("l0.q_rope",)),))
    actual = fusion.fuse_model(spec, overlay, allow_sibling_fusion=True, proof_carrying_verify=True)
    assert next(f for f in actual.ops if f.fused_id == "l0.q_proj").member_indices == (2,)
    with pytest.raises(VerificationError):
        fusion.verify_fused_graph(replace(early, overlay=overlay))


def test_partition_proofs_check_layout_effects_and_commits():
    graph = fusion.fuse_model(sk.llama3_8b(layers=1), allow_sibling_fusion=True)
    fusion.verify_fused_graph(graph)
    region = next(f for f in graph.ops if f.pattern == "fanout_linear")
    pack, = region.weight_transforms
    for field in (dict(shape=(1,)), dict(codec="fp32"), dict(sources=("lm_head",))):
        bad = replace(pack, **field)
        packed = replace(region, weight_transforms=(bad,))
        with pytest.raises(VerificationError):
            fusion.verify_fused_graph(replace(graph,
                ops=tuple(packed if f == region else f for f in graph.ops),
                weight_transforms=tuple(bad if p == pack else p for p in graph.weight_transforms)))
    for change in (dict(weight_transforms=()), dict(state_groups=()), dict(commit_bindings=()),
                   dict(ops=graph.ops[:-1] + (replace(graph.ops[-1], commit_bindings=()),))):
        with pytest.raises(VerificationError):
            fusion.verify_fused_graph(replace(graph, **change))


def test_split_and_partition_endpoints_remain_addressable():
    spec = inkling_2_mini(tiny=True)
    projection = next(o for o in spec.ops if o.op is K.Linear)
    assert any(projection in f.ops for f in fusion.discover_fusion_clusters(spec))
    split = ProjectionSplitContract(projection.op_id, 802, 1, (("first", 0, 256), ("rest", 256, 546)))
    part = StratifiedPartition(projection.weights[0], "rows", ((0, 802, "w8a8", "float32"),))
    for overlay in (DeploymentOverlay(projection_splits=(split,)), DeploymentOverlay(partitions=(part,))):
        graph = fusion.fuse_model(spec, overlay, cost_guided=True, proof_carrying_verify=True)
        assert next(f.ops for f in graph.ops if projection in f.ops) == (projection,)


def test_variant_depends_on_live_occupancy():
    spec = sk.llama3_8b(layers=1)
    plan = pre.build_prefusion_plan(spec)
    for cores, strategy in ((80, "cascade"), (16, "unified")):
        profile = replace(cost.M5_ULTRA_CARBON_REFERENCE, n_cores=cores)
        graph = fusion.fuse_model(spec, cost_guided=True, cost_profile=profile, prefusion=plan)
        assert graph.variant_selections[0][1] == strategy
        fusion.verify_fused_graph(graph)
    # 32 heads x 5 rows fills two waves exactly. At 8 rows the partial
    # fourth wave can again justify splitting the workload.
    for width, strategy in ((5, "unified"), (8, "cascade")):
        wide = pre.build_prefusion_plan(spec, regime=f"decode_m{width}")
        assert wide.assignment_key != plan.assignment_key
        assert fusion.fuse_model(spec, cost_guided=True, prefusion=wide).variant_selections[0][1] == strategy


@pytest.mark.parametrize("builder, kwargs", [
    (sk.llama3_8b, dict(layers=1)), (sk.qwen3_30b_a3b, dict(layers=1)),
    (sk.qwen4_35b_a3b, dict(layers=4)), (inkling_2_mini, dict(tiny=True)),
])
def test_cost_guided_real_models(builder, kwargs):
    spec = builder(**kwargs)
    assert fusion.discover_fusion_clusters(spec)
    plan = pre.build_prefusion_plan(spec)
    graph = fusion.fuse_model(spec, cost_guided=True, prefusion=plan, profile_or_hw=SYNTHETIC_M5U_PROFILE)
    assert graph.cost_guided and graph.cost_decisions and graph.prefusion_digest == plan.digest
    assert graph.cache_pressure == fusion.estimate_model_cache_pressure(spec, SYNTHETIC_M5U_PROFILE)
    assert len(graph.variant_selections) == len(plan.variant_choices) > 0
    assert all(k == "unified_kv_range" and s in ("unified", "cascade") and us > 0
               for k, s, us in graph.variant_selections)
    assert all(delta < 0 for _, accepted, delta, _ in graph.cost_decisions if accepted)
    fusion.verify_fused_graph(graph)
    with pytest.raises(VerificationError):
        fusion.fuse_model(spec, cost_guided=True, prefusion=replace(plan, digest="invalid"))
    with pytest.raises(VerificationError):
        fusion.verify_fused_graph(replace(graph, cache_pressure=replace(graph.cache_pressure, total_kv_bytes=0)))


def test_live_cost_gate_and_shared_producer():
    spec = _arithmetic(("u", "x"), ("middle", "u"), ("w", "u"))
    merged = fusion.fuse_model(spec, cost_guided=True, proof_carrying_verify=True)
    assert merged.ops[0].member_indices == (0, 1, 2)
    limited = replace(cost.M5_ULTRA_CARBON_REFERENCE, max_regs_per_thread=8)
    refused = fusion.fuse_model(spec, cost_guided=True, cost_profile=limited)
    assert len(refused.ops) == 3 and refused.cost_decisions
    assert all(not accepted and "regs" in reason for _, accepted, _, reason in refused.cost_decisions)
    fusion.verify_fused_graph(refused)
    spec = _arithmetic(("u", "x"), ("middle", "u"), ("w", "middle"))
    cheap = replace(cost.M5_ULTRA_CARBON_REFERENCE, issue_us=0., raw_barrier_us=0.,
                    dram_read_gbs=1e8, dram_write_gbs=1e8, l2_gbs=1e8, vector_tflops=1e8)
    refused = fusion.fuse_model(spec, cost_guided=True, cost_profile=cheap)
    assert len(refused.ops) == 3 and refused.cost_decisions[0][1] is False
    assert "threshold" in refused.cost_decisions[0][3]


def test_local_cluster_kinds():
    spec = _arithmetic(("u", "x"), ("middle", "u"), ("w", "middle"))
    chain, = fusion.discover_fusion_clusters(spec)
    assert chain.pattern == "elementwise_chain" and chain.member_indices == (0, 1, 2)
    u, v, w = spec.ops
    reduction = replace(u, op=K.RowReduce, attrs=(("monoid", "softmax"), ("order", u.order.value)))
    reduced = replace(spec, pre_ops=(reduction, v, w))
    assert fusion.discover_fusion_clusters(reduced)[0].pattern == "reduction_elementwise"
    tiny = inkling_2_mini(tiny=True)
    visit, *rest = tiny.visits
    router = next(o for o in visit.ops if o.op is K.TopKRouter)
    scores = router.outputs[1]
    scale = replace(u, inputs=(scores.name,), outputs=(replace(scores, name=u.op_id),))
    idx = visit.ops.index(router) + 1
    with_scale = replace(visit, ops=visit.ops[:idx] + (scale,) + visit.ops[idx:])
    routed = replace(tiny, visits=(with_scale, *rest))
    assert {"read_norm_quant", "router_topk", "conv_res"} <= {
        f.pattern for f in fusion.discover_fusion_clusters(routed)}
    assert {"post_qkv", "merge_quant"} <= {
        f.pattern for f in fusion.discover_fusion_clusters(sk.llama3_8b(layers=1))}
    for model in (spec, reduced, routed):
        fusion.verify_fused_graph(fusion.fuse_model(model, discover_clusters=True))


def test_lowering_source_hygiene():
    blocked = ("geo" + "meter", "true" + "_memory", "true" + "-memory",
               "geo" + "meter_frontier", *("lo" + "d_" + part for part in ("core", "eval", "kernels")))
    for path in (Path(__file__), *(ROOT / "lower" / name for name in
                                 ("causal_slice.py", "prefusion.py", "fusion.py", "fusion_cost.py"))):
        source = path.read_text().lower()
        assert not any(word in source for word in blocked), path.name
