"""CPU regression and performance checks for logical lowering and code generation."""
from dataclasses import replace
from hashlib import sha256
from random import Random
from statistics import median
from timeit import repeat
from unittest.mock import patch

import numpy as np
import pytest

import selkie as sk
from selkie import verifier_core as vc
from selkie.algebra import verify
from selkie.algebra.fidelity import SlotSlice, StochasticNode, StochasticTransitionDAG
from selkie.algebra.resource_fabric import Scope
from selkie.algebra.timeline import SyncEdge, TimelineGraph, TimelineNode
from selkie.codegen import emit_program, schedule_program
from selkie.codegen.common import CUDA_SM90, HIP_WAVE64, MSL_4_1, PALLAS_TPU_V5E, PALLAS_TPU_V6E
from selkie.contracts import OrderPolicy, StaticIsolationPolicy, VerificationError
from selkie.dsl import DeploymentOverlay
from selkie.lower import fusion, fusion_cost as cost, hw_solver, joint_selection as joint
from selkie.lower.dsl import lower_overlay_to_target
from selkie.lower.execution_plan import verify_execution_plan
from selkie.lower.subgraph_ir import RowOrBlockReduce, eval_subgraph_fp64
from selkie.target import REFERENCE_TARGET_PROFILES as P
from selkie.tests import test_custom_op_extension as custom
from selkie.tests.test_formal_ir_algebra import _opaque_fabrics
from selkie.tests.test_w35_subgraph_codegen import MockPallas, Recipe, arrays, compare, router


def _ms(fn, runs=3):
    return 1000 * median(repeat(fn, number=1, repeat=runs))


# Metal also verifies the rescheduled tape and scratch arena before and after packing.
@pytest.mark.parametrize("name,original_calls", [
    ("h100_sm90", 9), ("tpu_v6e_1", 11), ("tpu_v5e_1", 11), ("m4_max_40c", 13)])
def test_lowering(name, original_calls):
    spec = sk.llama3_8b(max_len=1024)

    def lower():
        return lower_overlay_to_target(spec, DeploymentOverlay(), P[name], ctx=1024)

    with patch.object(vc, "_logical_verification") as disabled:
        disabled.get.return_value = None
        with patch.object(vc, "_verify", wraps=vc._verify) as spy:
            baseline = lower()
            assert spy.call_count == original_calls
        slow = _ms(lower)
    with patch.object(vc, "_verify", wraps=vc._verify) as spy:
        actual = lower()
        assert spy.call_count == 1
        with pytest.raises(VerificationError, match="invalid model bounds"):
            lower_overlay_to_target(replace(spec, max_len=0), DeploymentOverlay(), P[name])
        assert spy.call_count == 2
    assert actual == baseline
    assert sha256(repr(actual).encode()).digest() == sha256(repr(baseline).encode()).digest()
    if actual.execution_plan:
        with pytest.raises(VerificationError, match="digest mismatch"):
            verify_execution_plan(replace(actual.execution_plan, plan_digest="bad"))
    fast = _ms(lower)
    print(f"{name} {slow:.3f} -> {fast:.3f} ms ({slow / fast:.2f}x)")
    assert fast < slow


def test_verification_lifetime_registry_and_policy():
    spec = sk.llama3_8b(layers=1)
    reg = sk.ModelRegistry()
    extended = reg.register_custom_op(custom.plugin([]))
    restricted = StaticIsolationPolicy(frozenset())
    plugin_model, _ = custom.model()

    @vc._verification_scope
    def compile_once():
        bindings = vc.derive_commit_bindings(spec, registry=reg)
        assert vc.derive_commit_bindings(spec, registry=reg, policy=StaticIsolationPolicy()) is bindings
        vc.verify_model_spec(spec, registry=extended)
        vc.verify_model_spec(spec, registry=extended, policy=restricted)
        with pytest.raises(VerificationError):
            vc.verify_model_spec(replace(spec, max_batch=0), registry=extended, policy=restricted)

    with patch.object(vc, "_verify", wraps=vc._verify) as spy:
        compile_once()
        compile_once()
        assert spy.call_count == 8

    @vc._verification_scope
    def check_extension():
        vc.verify_model_spec(plugin_model, registry=extended)
        with pytest.raises(VerificationError, match="excluded"):
            vc.verify_model_spec(plugin_model, registry=extended, policy=restricted)
        with pytest.raises(VerificationError, match="Unregistered"):
            vc.verify_model_spec(plugin_model, registry=reg)

    check_extension()

    @vc._verification_scope
    def check_tampering():
        copy = replace(spec, visits=(replace(spec.visits[0]),))
        vc.verify_model_spec(copy)
        object.__setattr__(copy.visits[0], "visit_id", False)
        with pytest.raises(VerificationError, match="invalid or duplicate visit"):
            vc.verify_model_spec(copy)

    check_tampering()


def test_verification_rechecks_class_slots(monkeypatch):
    spec = sk.llama3_8b(layers=1)
    cls = type(spec.visits[0])

    @vc._verification_scope
    def check():
        vc.verify_model_spec(spec)
        monkeypatch.setattr(cls, "__slots__", (*cls.__slots__, "extra"))
        with pytest.raises(VerificationError, match="undeclared slots on LayerVisit"):
            vc.verify_model_spec(spec)

    check()


def test_attribute_cache_checks_types_and_operand_positions():
    spec = sk.llama3_8b(layers=1)
    cache = {}
    linear = next(op for op in spec.ops if op.op is vc.OpKind.Linear)
    attrs = dict(linear.attrs, segments=(1,))
    vc._node_attributes(replace(linear, attrs=tuple(attrs.items())), spec, cache)
    for bad in (True, 1.0):
        attrs["segments"] = (bad,)
        with pytest.raises(VerificationError, match="invalid segments"):
            vc._node_attributes(replace(linear, attrs=tuple(attrs.items())), spec, cache)
    pos = next(op for op in spec.ops if op.op is vc.OpKind.PositionalEncode)
    vc._node_attributes(pos, spec, cache)
    with pytest.raises(VerificationError, match="missing active_M or ancestor guard"):
        vc._node_attributes(replace(pos, inputs=pos.inputs[:-1]), spec, cache)


def test_verification_rechecks_hashability(monkeypatch):
    spec = sk.llama3_8b(layers=1)

    def broken(self):
        raise TypeError("custom hash failed")

    @vc._verification_scope
    def check():
        vc.verify_model_spec(spec)
        monkeypatch.setattr(type(spec.visits[0]), "__hash__", broken)
        with pytest.raises(VerificationError, match="custom hash failed"):
            vc.verify_model_spec(spec)
        monkeypatch.setattr(type(spec.visits[0]), "__hash__", None)
        with pytest.raises(VerificationError, match="unhashable type: 'LayerVisit'"):
            vc.verify_model_spec(spec)

    check()


def _naive_dependencies(dag):
    order = dag.topological_order()
    ancestors = {}
    for n in order:
        ancestors[n.node_id] = set(n.parents).union(*(ancestors[p] for p in n.parents))

    def before(a, b):
        return (a.node_id in ancestors[b.node_id]
                or (a.visit_id < b.visit_id and b.node_id not in ancestors[a.node_id]))

    def span(s):
        return set(range(s.offset, s.offset + s.nbytes))

    result = {}
    for n in order:
        parents = dict.fromkeys(n.parents)
        for read in n.state_reads:
            possible = [(w, span(s)) for w in order if w is not n and not before(n, w)
                        for s in w.state_writes if s.slot_id == read.slot_id]
            for w, written in possible:
                live = written & span(read)
                for other, overwrite in possible:
                    if before(w, other) and before(other, n):
                        live -= overwrite
                if live:
                    parents[w.node_id] = None
        result[n.node_id] = replace(n, parents=tuple(parents))
    object.__setattr__(dag, "nodes", tuple(result[n.node_id] for n in dag.nodes))
    dag.topological_order()


def _diagnostics(nodes):
    try:
        dag = StochasticTransitionDAG(nodes)
    except ValueError as exc:
        return type(exc), exc.args
    return dag.nodes, dag.dependency_violations(), verify.check_stochastic_dag(dag)


def test_dependency_oracle():
    rng = Random(1701)

    def spans():
        return tuple(SlotSlice(rng.randrange(2), "episode_rw", rng.randrange(9), rng.randrange(1, 9))
                     for _ in range(rng.randrange(3)))

    for ordered in (True, False):
        for _ in range(180):
            nodes = tuple(StochasticNode(str(i), tuple(str(j) for j in range(i) if rng.random() < .12),
                                         visit_id=i if ordered else rng.randrange(5),
                                         state_reads=spans(), state_writes=spans(),
                                         role=rng.choice(("ordinary", "stopgrad", "offer", "adjoint")))
                          for i in range(rng.randrange(2, 14)))
            with patch.object(StochasticTransitionDAG, "_resolve_dependencies", _naive_dependencies):
                expected = _diagnostics(nodes)
            assert _diagnostics(nodes) == expected


def test_repeated_slot():
    span = (SlotSlice(0, "episode_rw", 0, 128),)
    nodes = tuple(StochasticNode(str(i), visit_id=i, state_reads=span, state_writes=span)
                  for i in range(384))
    dag = StochasticTransitionDAG(nodes)
    assert all(n.parents == (str(i - 1),) for i, n in enumerate(dag.nodes) if i)
    elapsed = _ms(lambda: StochasticTransitionDAG(nodes), 7)
    print(f"384 visits {elapsed:.3f} ms")
    assert elapsed < 10


def _naive_pairs(ranges, sizes):
    rows = list(ranges)
    for i, (slot, start, end, kind) in enumerate(rows):
        for j in range(i):
            other, left, right, peer = rows[j]
            if slot != other or kind == peer and kind in ("read", "atomic"):
                continue
            if any(max(start, left) // size <= (min(end, right) - 1) // size for size in sizes):
                yield i, j


def test_coherence_oracle_and_chain():
    rng = Random(831)
    fabric = _opaque_fabrics()["chip_alpha"]

    def check(timeline):
        return verify._coherence_violations(timeline, fabric)

    for _ in range(80):
        nodes, edges = [], []
        for i in range(16):
            span = SlotSlice(rng.randrange(2), "episode_rw", rng.randrange(256), rng.randrange(1, 130),
                             rng.choice(("coherent_device", "noncoherent_l1")))
            nodes.append(TimelineNode(str(i), i, "gpu", str(i % 3), "q", "cb", i // 4,
                                      write_slices=(span,) if rng.random() < .75 else (),
                                      slot_slices=(span, span) if rng.random() < .4 else (),
                                      is_concurrent_epoch=rng.random() < .4, is_atomic=rng.random() < .3))
            if i and rng.random() < .85:
                edges.append(SyncEdge(str(i - 1), str(i), rng.choice((Scope.NONE, Scope.DEVICE))))
        timeline = TimelineGraph(tuple(nodes), tuple(edges))
        with patch.object(verify, "_line_overlaps", _naive_pairs):
            expected = check(timeline)
        assert check(timeline) == expected
    span = SlotSlice(0, "episode_rw", 0, 128)
    chain = TimelineGraph(tuple(TimelineNode(str(i), i, "gpu", "l", "q", "cb", i, write_slices=(span,))
                                for i in range(2048)),
                          tuple(SyncEdge(str(i - 1), str(i), Scope.DEVICE) for i in range(1, 2048)))
    assert not check(chain)
    elapsed = _ms(lambda: check(chain), 5)
    print(f"2048 writes {elapsed:.3f} ms")
    assert elapsed < 100


@pytest.mark.parametrize("name", ["m4_max_40c", "h100_sm90", "b200_sm100"])
def test_merge_and_head(name):
    graph = fusion.fuse_model(sk.llama3_8b(), cost_guided=True, profile_or_hw=P[name])
    fusion.verify_fused_graph(graph)
    pairs = [d for d in graph.cost_decisions if d[0].endswith((".residual", ".out"))]
    assert len(pairs) == 64 and all(d[1] for d in pairs)
    assert sum(r.pattern == "merge_quant" for r in graph.ops) == 64
    if name == "m4_max_40c":
        graph = fusion.fuse_model(sk.llama3_8b(layers=1), cost_guided=True, profile_or_hw=P[name])
        head, = (d for d in graph.cost_decisions if d[0] == "logits")
        # The shared projection cancels. Only one BF16 logits round trip,
        # dispatch, RAW fence and the net selection body are saved.
        assert head[1] and head[2] == pytest.approx(-6.974422843148659)


def test_fusion_cliff_and_noise():
    p = cost.load_fusion_cost_profile(P["m4_max_40c"])
    base = cost.KernelFootprint(1, 128, 16, 16, 0, 0, 0, 1., False)
    for grid, rollback in ((1, False), (4 * p.n_cores, True)):
        fp = replace(base, grid_tgs=grid)
        cliff = cost.check_residency_cliff(fp, replace(fp, tg_mem_bytes=16400), p)
        assert cliff.rollback_recommended is rollback
    for saving, noise in ((-.1, 0), (0., 0), (.5, 0), (4., 4)):
        delta = cost.delta_fuse_us(1000., 1., 1001. + p.issue_us - saving, 0, p,
                                   noise_us=noise, sole_fence=False)
        assert not delta.accepted


@pytest.mark.parametrize("name,attention,gemm", [
    ("h100_sm90", 6.824, 4.472), ("b200_sm100", 3.723, 2.540)])
def test_joint_split_and_tile(name, attention, gemm):
    profile = P[name]
    model = sk.llama3_8b(layers=1, max_len=4095)
    r = next(r for r in fusion.fuse_model(model).ops if r.pattern == "op:GQAAttention")
    pressure = fusion.estimate_model_cache_pressure(model, profile)
    choice = joint.select_joint((r,), profile, pressure)
    assert choice.split == 16 and choice.estimated_us == pytest.approx(attention, abs=.001)
    even = joint.select_joint((replace(r, attrs=(("split_extent", 4096),)),), profile, pressure)
    assert even.estimated_us < choice.estimated_us < even.estimated_us + .01
    assert joint.select_joint((replace(r, order=OrderPolicy.EXACT),), profile, pressure).split == 1
    assert joint.select_joint((replace(r, state_writes=("state",)),), profile, pressure).split == 1
    query = hw_solver.WorkloadQuery(M=8, N=1024, K=4096, allowed_dtypes=("bf16",))
    best = hw_solver.solve_hardware_plan(profile, query)
    assert (best.tile_n, best.split_k) == (64, 8)
    dispatch = query.layers * query.ops_per_layer * profile.knowledge.sync.eager_dispatch_us
    assert not best.use_graph and dict(best.rationale)["dispatch_us"] == pytest.approx(dispatch)
    assert best.estimated_op_us == pytest.approx(gemm + dispatch, abs=.001)
    assert all(ok for _, ok in hw_solver.check_hardware_guardrails(profile.knowledge, best, query))


def test_weight_traffic():
    spec = sk.qwen3_30b_a3b(layers=1, codec="q4_g64")
    p = P["h100_sm90"]
    pressure = fusion.estimate_model_cache_pressure(spec, p)
    graph = fusion._Graph(spec, None, (), False, False)
    pricing = fusion._Pricing(graph, cost.load_fusion_cost_profile(p), p, pressure)
    rows = {k: pricing.row_bytes(v) for k, v in pricing.tensors.items()}
    regions = {r.fused_id: r for r in fusion.fuse_model(spec).ops}
    for name, expected in (("l0.moe", 21237824), ("logits", 175034368)):
        r = regions[name]
        stage = joint._stage(r, pricing.profile, pressure, rows)
        fp = pricing.footprint(r.ops, r.inputs, r.outputs)
        assert stage.fp.dram_read_bytes == fp.dram_read_bytes == expected


def _run_pallas(program, data, active, target=PALLAS_TPU_V6E):
    emitted = emit_program(program, target)
    namespace = {}
    exec(emitted.source, namespace)
    return namespace[emitted.entry_points[0]](data, active_m=active, pl=MockPallas, jnp=np)


@pytest.mark.parametrize("m,target", [(256, PALLAS_TPU_V5E), (512, PALLAS_TPU_V6E)])
def test_router_schedule_and_execution(m, target):
    program = router(m, 128, 8, corrected=True)
    schedule = schedule_program(program, target)
    assert schedule.rankings["indices"].histogram_bytes == 4 * (m * 8 // 128) * 128
    assert schedule.ranking_bytes <= 65536
    assert schedule.ranking_bytes < schedule.vmem_bytes <= target.vmem_limit_bytes
    data = arrays(program)
    compare(_run_pallas(program, data, m - 5, target), eval_subgraph_fp64(program, data, active_m=m - 5))
    for backend in (CUDA_SM90, HIP_WAVE64, MSL_4_1):
        kernel = emit_program(program, backend)
        assert any(s.kind == "histogram" for s in kernel.stages)
        assert "tile * 128" in kernel.source


def _runs_recipe(bounded):
    recipe = Recipe("routes", m=43, k=7, e=13)
    if bounded:
        recipe.load("scores", "mke")
        recipe.ops.append(RowOrBlockReduce("ids", "argmax", "scores", "e"))
    else:
        recipe.load("ids", "mk", "i32")
    recipe.ops.append(RowOrBlockReduce("rank", "expert_runs", "ids", "k",
                                       run_start="start", run_length="length"))
    for key in ("rank", "start", "length"):
        recipe.store("out_" + key, "mk", key, "i32")
    return recipe.program()


def test_stable_routes_and_signed_fallback():
    rng = np.random.default_rng(72)
    for bounded in (True, False):
        p = _runs_recipe(bounded)
        assert bool(schedule_program(p, PALLAS_TPU_V6E).rankings) == bounded
        assert bool(schedule_program(p, CUDA_SM90).rankings) == bounded
        for x in (np.arange(301) % 13, rng.integers(13, size=301), np.full(301, 5)):
            ids = x.astype(np.int32).reshape(43, 7)
            if bounded:
                data = {"scores": np.eye(13, dtype=np.float32)[ids]}
            else:
                data = {"ids": ids - 6}
            for active in (0, 19, 43):
                compare(_run_pallas(p, data, active), eval_subgraph_fp64(p, data, active_m=active))
    assert not schedule_program(router(4, corrected=True), CUDA_SM90).rankings


def test_padded_route_overflow():
    p = _runs_recipe(False)
    huge = replace(p, dims=(("m", 2**31 - 1), ("k", 1), ("e", 13)))
    with pytest.raises(ValueError, match="padded route count exceeds signed int32"):
        schedule_program(huge, PALLAS_TPU_V6E)
