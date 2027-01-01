"""Executable refinement contract, adversarial plans and CPU shadow parity."""
from dataclasses import replace
from itertools import combinations
import json
from types import SimpleNamespace

import numpy as np
import pytest

import selkie
from selkie import cli, core_ir as ir
from selkie.backends.cuda_cute.core_ir_shadow import (
    CudaCuteCoreIRShadow, _Arena, run_core_ir_shadow_parity,
)
from selkie.core_ir import (
    CoreOp as Op, ExecutionPolicy as Policy, OrderPolicy as Order, VerificationError,
    compute_refined_plan_digest, refine_core_graph, verify_refined_plan,
)
from selkie.frontend import default_hf_config, lower_hf_config_to_coreir
from selkie.lower.execution_policy import (
    POLICY_CHOICES, parse_execution_policy, policy_config_from_args, refine_with_policy,
    resolve_execution_policy, select_default_policy,
)
from selkie.serve import server


def tensor(v, shape=(8,), dtype="float64", **kwargs):
    return ir.CoreTensor(v, f"v{v}", shape, dtype, **kwargs)


def node(kind, inputs, outputs, *, order=Order.ORDERED, name="", sync=None, **params):
    return ir.CoreNode(kind, inputs, outputs, ir.make_params(params),
                       meta=ir.CoreMeta(source_op_id=name, order_policy=order, sync_mem=sync))


def chain(n=7, *, order=Order.BOUNDED, shape=(8,)):
    return ir.CoreGraph(tuple(tensor(i, shape) for i in range(n + 1)), (0,), tuple(
        node(Op.SemiringMap, (i,), (i + 1,), op="neg", order=order, name=f"map{i}")
        for i in range(n)), (n,))


def reseal(plan, **changes):
    edited = replace(plan, **changes)
    return replace(edited, plan_digest=compute_refined_plan_digest(edited))


def edit(seq, index, **changes):
    return seq[:index] + (replace(seq[index], **changes),) + seq[index + 1:]


def check_layout(plan):
    for a, b in combinations(plan.buffers, 2):
        if a.offset < b.offset + b.aligned_nbytes and b.offset < a.offset + a.aligned_nbytes:
            assert a.role == b.role == "scratch"
            assert a.death_stage < b.birth_stage or b.death_stage < a.birth_stage
    assert plan.arena_bytes_raw == sum(b.aligned_nbytes for b in plan.buffers)
    assert plan.arena_bytes_reused == max((b.offset + b.aligned_nbytes for b in plan.buffers), default=0)


def test_arena_determinism_and_digest():
    g = chain()
    plan = refine_core_graph(g, enable_fusion=False)
    assert plan == refine_core_graph(g, enable_fusion=False)
    assert len(bytes.fromhex(plan.plan_digest)) == 32 and plan.graph_digest == ir.graph_digest(g)
    assert verify_refined_plan(plan).aliasing_violations == 0
    assert verify_refined_plan(plan).provenance_verified is False
    assert verify_refined_plan(plan, g).ok
    assert verify_refined_plan(plan, g).provenance_verified is True
    assert plan.arena_bytes_reused == 4 * 64 < plan.arena_bytes_raw
    check_layout(plan)
    other = refine_core_graph(g, enable_fusion=False, enable_arena_reuse=False)
    assert other.arena_bytes_reused == other.arena_bytes_raw
    assert len({plan.plan_digest, other.plan_digest, refine_core_graph(g).plan_digest,
                refine_core_graph(g, enable_fusion=False, policy=Policy.EXACT).plan_digest,
                refine_core_graph(chain(8), enable_fusion=False).plan_digest}) == 5
    with pytest.raises(VerificationError, match="digest"):
        verify_refined_plan(replace(plan, plan_digest="bad"), g)
    with pytest.raises(VerificationError, match="graph digest"):
        verify_refined_plan(plan, chain(8))
    for key in ("arena_bytes_raw", "arena_bytes_reused"):
        with pytest.raises(VerificationError, match="totals"):
            verify_refined_plan(reseal(plan, **{key: 0}), g)


@pytest.mark.parametrize("change", [
    {"offset": 1}, {"offset": 0}, {"offset": 128}, {"offset": 192}, {"birth_stage": 1},
    {"death_stage": 0}, {"aligned_nbytes": 8}, {"nbytes": 65}, {"buffer_id": 0}, {"value_id": 0},
])
def test_invalid_arena(change):
    g = chain()
    plan = refine_core_graph(g, enable_fusion=False)
    with pytest.raises(VerificationError):
        verify_refined_plan(reseal(plan, buffers=edit(plan.buffers, 1, **change)), g)


def test_live_overlap_is_independently_detected():
    g = chain()
    plan = refine_core_graph(g, enable_fusion=False)
    bad = reseal(plan, buffers=edit(plan.buffers, 2, offset=plan.buffers[1].offset))
    with pytest.raises(VerificationError, match="overlap"):
        verify_refined_plan(bad, g)
    with pytest.raises(VerificationError, match="overlap"):
        CudaCuteCoreIRShadow(bad).run(g, [np.arange(8.)])
    arena = _Arena(bad)
    arena.write(0, np.arange(8.))
    arena.write(1, -arena.read(0))
    arena.begin(bad.stages[1])
    with pytest.raises(VerificationError, match="live arena overlap"):
        arena.write(2, -arena.read(1))


@pytest.mark.parametrize("ids", [(0, 1), (0, 1, 1), (0, 1, 3), (2, 1, 0)])
def test_intra_stage_provenance(ids):
    g = chain(3)
    plan = refine_core_graph(g)
    assert len(plan.stages) == 1 and plan.fusion_groups[0].allows_reassociation
    bad = reseal(plan, stages=edit(plan.stages, 0, node_ids=ids),
                 fusion_groups=edit(plan.fusion_groups, 0, node_ids=ids))
    with pytest.raises(VerificationError, match="provenance|topological|fusion group"):
        verify_refined_plan(bad, g)


def test_cross_stage_order_and_bindings():
    g = chain(3)
    plan = refine_core_graph(g, enable_fusion=False)
    stages = tuple(replace(s, stage_id=i, fusion_group_id=i) for i, s in enumerate(reversed(plan.stages)))
    groups = tuple(replace(f, group_id=i) for i, f in enumerate(reversed(plan.fusion_groups)))
    with pytest.raises(VerificationError, match="topological"):
        verify_refined_plan(reseal(plan, stages=stages, fusion_groups=groups), g)
    for change in (dict(stage_id=3), dict(input_buffer_ids=(1,)), dict(output_value_ids=()),
                   dict(fusion_group_id=2), dict(source_op_ids=("different",))):
        with pytest.raises(VerificationError):
            verify_refined_plan(reseal(plan, stages=edit(plan.stages, 0, **change)), g)


def test_exact_and_fast():
    g = chain(3, order=Order.EXACT)
    plan = refine_core_graph(g, policy=Policy.EXACT)
    assert all(not s.reassociated and s.order_policy is Order.EXACT for s in plan.stages)
    assert all(not group.allows_reassociation for group in plan.fusion_groups)
    for bad in (reseal(plan, stages=edit(plan.stages, 0, reassociated=True)),
                reseal(plan, fusion_groups=edit(plan.fusion_groups, 0, allows_reassociation=True)),
                reseal(plan, policy=Policy.BOUNDED, stages=edit(plan.stages, 0, order_policy=Order.BOUNDED),
                       fusion_groups=edit(plan.fusion_groups, 0, order_policy=Order.BOUNDED))):
        with pytest.raises(VerificationError, match="reassociation|order policy"):
            verify_refined_plan(bad, g)
    with pytest.raises(VerificationError, match="ExecutionPolicy"):
        refine_core_graph(g, policy="exact")
    with pytest.raises(VerificationError, match="allow_fast_opt_in=True"):
        refine_core_graph(g, policy=Policy.FAST)
    fast = refine_core_graph(g, policy=Policy.FAST, allow_fast_opt_in=True)
    for bad, flag in ((fast, False), (reseal(fast, allow_fast_opt_in=False), True)):
        with pytest.raises(VerificationError, match="allow_fast_opt_in=True"):
            verify_refined_plan(bad, g, allow_fast_opt_in=flag)


def test_fast_epilogue_and_reduction():
    g = ir.CoreGraph(tuple(tensor(i, (2, 2)) for i in range(4)), (0, 1), (
        node(Op.IndexedContraction, (0, 1), (2,)), node(Op.SemiringMap, (2,), (3,), op="neg")), (3,))
    assert len(refine_core_graph(g).stages) == 2
    fast = refine_core_graph(g, policy=Policy.FAST, allow_fast_opt_in=True)
    assert fast.fusion_groups[0].kind == "epilogue_chain"
    assert not fast.fusion_groups[0].allows_reassociation
    assert run_core_ir_shadow_parity(g, (np.eye(2), np.eye(2)), policy=Policy.FAST,
                                     allow_fast_opt_in=True).ok
    g = ir.CoreGraph((tensor(0), tensor(1), tensor(2, ())), (0,), (
        node(Op.SemiringMap, (0,), (1,), op="neg", order=Order.BOUNDED),
        node(Op.Reduce, (1,), (2,), op="sum", order=Order.BOUNDED)), (2,))
    fast = refine_core_graph(g, policy=Policy.FAST, allow_fast_opt_in=True)
    assert fast.fusion_groups[0].kind == "fast_pure_chain"
    assert fast.fusion_groups[0].allows_reassociation


def test_diamond_and_external_output():
    g = ir.CoreGraph(tuple(tensor(i) for i in range(5)), (0,), (
        node(Op.SemiringMap, (0,), (1,), op="neg"), node(Op.SemiringMap, (1,), (2,), op="square"),
        node(Op.SemiringMap, (1,), (3,), op="abs"), node(Op.SemiringMap, (2, 3), (4,), op="add")), (1, 4))
    plan = refine_core_graph(g)
    assert plan.stages[0].output_value_ids == (1, 2)
    assert set(plan.stages[1].input_value_ids) == {1, 2}
    assert plan.buffers[1].death_stage == 1
    check_layout(plan)
    assert run_core_ir_shadow_parity(g, (np.arange(8.),)).ok


def test_multi_result_discrete_and_zero_input():
    g = ir.CoreGraph((tensor(0), tensor(1, (4,)), tensor(2, (4,)), tensor(3, (2,)),
                      tensor(4, (2,), "int64", detached="decision"), tensor(5, ()),
                      tensor(6, (), "int64"), tensor(7, (), "uint32"), tensor(8, (2,), "int32"),
                      tensor(9, (), "int64")), (), (
        node(Op.Const, (), (0,), value=tuple(range(8))),
        node(Op.Split, (0,), (1, 2)), node(Op.TopK, (1,), (3, 4), k=2),
        node(Op.Reduce, (2,), (5, 6), op="argmax_pair", order=Order.BOUNDED),
        node(Op.Reduce, (1,), (7,), op="max_abs_bits", order=Order.BOUNDED),
        node(Op.Iota, (), (8,)), node(Op.SelectSample, (2,), (9,))), (3, 5, 6, 7, 9))
    plan = refine_core_graph(g, policy=Policy.FAST, allow_fast_opt_in=True)
    assert len(plan.buffers) == 10 and plan.buffers[4].role == "detached"
    assert plan.buffers[0].role == "constant" and plan.buffers[8].death_stage == 5
    assert all(not plan.fusion_groups[i].allows_reassociation for i in (2, 3, 4, 6))
    assert run_core_ir_shadow_parity(g, ()).ok


@pytest.mark.parametrize("alignment", [0, -1, 3, True])
def test_bad_alignment(alignment):
    with pytest.raises(VerificationError, match="power of two"):
        refine_core_graph(chain(), alignment_bytes=alignment)


def test_symbolic_counts_empty_and_overflow():
    g = chain(2, shape=(ir.SymVar("n"), ir.SymSum(7)))
    with pytest.raises(VerificationError, match="missing binding"):
        refine_core_graph(g)
    with pytest.raises(VerificationError, match="missing counts"):
        refine_core_graph(g, env={"n": 2})
    options = dict(env={"n": 2}, counts={7: [1, 2]})
    plan = refine_core_graph(g, **options)
    assert plan.buffers[0].shape == (2, 3) and plan.buffers[0].nbytes == 48
    assert run_core_ir_shadow_parity(g, (np.ones((2, 3)),), **options).ok
    for size in (-1, 2**62):
        with pytest.raises(VerificationError):
            refine_core_graph(g, env={"n": size}, counts={7: [2]})
    g = ir.CoreGraph((tensor(9, (0,)),), (9,), (), (9,))
    assert run_core_ir_shadow_parity(g, (np.empty(0),)).ok
    assert run_core_ir_shadow_parity(ir.CoreGraph((), (), (), ()), ()).ok
    template = ir.VisitTemplate(0, ir.graph_digest(g), g)
    table = ir.VisitTemplateTable(1, (template,), (ir.VisitInstance(0, 0),))
    with pytest.raises(VerificationError, match="VisitTemplateTable"):
        refine_core_graph(replace(g, visit_templates=table))


@pytest.mark.parametrize("dtype,width", [("f16", 2), ("fp32", 4), ("bf16", 2), ("fp8_e4m3fn", 1),
                                         ("bool", 1), ("i8", 1), ("u16", 2), ("u32", 4), ("i64", 8)])
def test_storage_width(dtype, width):
    g = ir.CoreGraph((tensor(5, (3,), dtype),), (5,), (), (5,))
    plan = refine_core_graph(g, alignment_bytes=16)
    assert plan.buffers[0].nbytes == 3 * width
    result = CudaCuteCoreIRShadow(plan).run(g, [np.array([0, 1, 1])])
    np.testing.assert_array_equal(result.outputs[0], [0, 1, 1])


def state_graph():
    read = ir.CoreNode(Op.StateRead, (), (1,), effects=(ir.Effect("slot", 0, token_in=0, token_out=1),))
    write = ir.CoreNode(Op.StateWrite, (2,), (), effects=(ir.Effect("slot", 0, token_in=1, token_out=2),))
    return ir.CoreGraph(tuple(tensor(i) for i in range(4)), (0,),
                        (read, node(Op.SemiringMap, (0, 1), (2,), op="add"), write,
                         node(Op.SemiringMap, (2,), (3,), op="neg")), (3,),
                        tokens_in=(ir.EffectToken(0, "slot", 0),),
                        tokens_out=(ir.EffectToken(2, "slot", 1),),
                        state_slots=(ir.StateSlotDesc("slot", (8,), "float64"),))


def test_state_and_contract_tampering():
    g = state_graph()
    plan = refine_core_graph(g)
    assert plan.buffers[1].role == "state"
    assert plan.stages[2].boundary_contract.has_state_io
    assert plan.stages[0].boundary_contract.token_aliases_in == ("slot",)
    assert plan.stages[2].boundary_contract.token_aliases_out == ("slot",)
    assert run_core_ir_shadow_parity(g, (np.arange(8.),), initial_state={"slot": np.ones(8)}).ok
    for key in ("tokens_in", "tokens_out", "state_slots"):
        with pytest.raises(VerificationError, match=key):
            verify_refined_plan(reseal(plan, **{key: ()}), g)
    with pytest.raises(VerificationError, match="overlap"):
        verify_refined_plan(reseal(plan, buffers=edit(plan.buffers, 2, offset=plan.buffers[1].offset)), g)


@pytest.mark.parametrize("write", [False, True])
def test_repeated_snapshot_reads(write):
    g = state_graph()
    snap = ir.EffectToken(8, "slot", 0, phase="readonly_snap")
    effect = ir.Effect("slot", 0, phase=snap.phase, token_in=8)
    reads = tuple(ir.CoreNode(Op.StateRead, (), (v,), effects=(effect,)) for v in (1, 2))
    update = ir.CoreNode(Op.StateWrite, (0,), effects=(ir.Effect("slot", 0, token_in=0, token_out=2),))
    g = replace(g, tokens_in=(snap,) + (g.tokens_in if write else ()),
                tokens_out=g.tokens_out if write else (),
                nodes=(reads[0], update, reads[1]) if write else reads, outputs=(1, 2))
    report = run_core_ir_shadow_parity(g, (np.arange(8.),), initial_state={"slot": np.ones(8)})
    assert report.ok, report.detail


@pytest.mark.parametrize("steps,stop", [(0, False), (3, True), (3, False)])
def test_stateful_while_versions(steps, stop):
    graph = ir.build_early_exit_graph(max_steps=steps)
    report = run_core_ir_shadow_parity(graph, (np.ones(3), stop))
    assert report.ok and report.tokens_exact_match


@pytest.mark.parametrize("ids", [(0, 2), (0, 4)])
def test_ragged_guards(ids):
    graph = ir.build_ragged_moe_graph()
    feed = (np.ones((4, 3)), np.asarray(ids), np.ones((2, 3, 3)))
    report = run_core_ir_shadow_parity(graph, feed, counts={0: [2]})
    assert report.fault_exact_match and report.ok == (ids[1] < 4)


@pytest.mark.parametrize("commit", [False, True])
def test_shadow_state_transaction(commit):
    g = state_graph()
    journal = ir.EffectToken(3, "slot", 0, phase="staged_journal")
    start = ir.Effect("slot", 0, phase=journal.phase, token_in=3, token_out=4,
                      commit_rule="staged_journal")
    peek = ir.Effect("slot", 1, phase=journal.phase, token_in=4, token_out=5)
    finish = (ir.Effect("slot", 0, token_in=0, token_out=2, commit_rule="commit_journal") if commit
              else ir.Effect("slot", 1, phase=journal.phase, token_in=5, commit_rule="rollback_journal"))
    g = replace(g, tokens_in=g.tokens_in + (journal,), tokens_out=g.tokens_out if commit else g.tokens_in,
                nodes=(ir.CoreNode(Op.StateWrite, (0,), effects=(start,)),
                       ir.CoreNode(Op.StateRead, (), (1,), effects=(peek,)),
                       ir.CoreNode(Op.StateWrite, effects=(finish,))), outputs=(1,))
    assert run_core_ir_shadow_parity(g, (np.arange(8.),), initial_state={"slot": np.ones(8)}).ok


@pytest.mark.parametrize("fence", ["rounding_fences", "sync_fences"])
def test_dropped_fence(fence):
    g = chain(3)
    middle = (node(Op.QuantDequant, (1,), (2,), codec="fp8_e4m3fn") if fence == "rounding_fences"
              else node(Op.SemiringMap, (1,), (2,), sync=ir.SyncMemAnnotation(fence_before=True)))
    g = replace(g, nodes=(g.nodes[0], middle, g.nodes[2]))
    plan = refine_core_graph(g, policy=Policy.FAST, allow_fast_opt_in=True)
    assert len(plan.stages) == 3
    contract = plan.stages[1].boundary_contract
    assert getattr(contract, fence) == (1,)
    dropped = replace(contract, **{fence: ()})
    with pytest.raises(VerificationError, match="boundary contract"):
        verify_refined_plan(reseal(plan, stages=edit(plan.stages, 1, boundary_contract=dropped),
                                   fusion_groups=edit(plan.fusion_groups, 1, boundary_contract=dropped)),
                            g, allow_fast_opt_in=True)
    assert run_core_ir_shadow_parity(g, (np.arange(8.) / 3,)).ok


@pytest.mark.parametrize("barrier", ["guard", "state", "rounding", "sync"])
def test_illegal_fusion(barrier):
    g = chain(3)
    if barrier == "guard":
        g = replace(g, guards=(ir.Guard("CAPACITY_CEILING", (1, 2), 1),))
    elif barrier == "state":
        g = state_graph()
    elif barrier == "rounding":
        g = replace(g, nodes=(g.nodes[0], node(Op.Cast, (1,), (2,), rounding_fence=True), g.nodes[2]))
    else:
        g = replace(g, nodes=edit(g.nodes, 0, meta=ir.CoreMeta(sync_mem=ir.SyncMemAnnotation(fence_after=True))))
    plan = refine_core_graph(g)
    first = 1 if barrier == "state" else 0
    left, right = plan.stages[first:first + 2]
    f, h = plan.fusion_groups[first:first + 2]
    changes = dict(node_ids=left.node_ids + right.node_ids, source_op_ids=left.source_op_ids + right.source_op_ids)
    stages = edit(plan.stages, first, **changes)
    groups = edit(plan.fusion_groups, first, ops=f.ops + h.ops, **changes)
    with pytest.raises(VerificationError, match="fusion"):
        verify_refined_plan(reseal(plan, stages=stages, fusion_groups=groups), g)


def test_boundary_abi():
    types = (("float64", (8,)),)
    abi = ir.BoundaryABI("double", types, types, has_fp64_ref=True, has_vjp=True, fault_slot_bound=True)
    g = replace(chain(1), nodes=(node(Op.BoundaryContractOp, (0,), (1,), abi="double"),),
                boundary_abis=(abi,))
    with pytest.raises(VerificationError, match="disabled"):
        refine_core_graph(g)
    plan = refine_core_graph(g, allow_boundary=True)
    assert plan.stages[0].boundary_contract.boundary_abis == (abi,)
    with pytest.raises(VerificationError, match="boundary_abis"):
        verify_refined_plan(reseal(plan, boundary_abis=()), g, allow_boundary=True)
    assert run_core_ir_shadow_parity(g, (np.arange(8.),), allow_boundary=True,
                                     boundary_impls={"double": lambda x: 2 * x}).ok


def test_control_flow_and_recursive_default():
    pair = (tensor(0, ()), tensor(1, ()))
    yes = ir.CoreGraph(pair, (0, 1), (), (1, 0))
    no = ir.CoreGraph((*pair, tensor(2, ())), (0, 1),
                      (node(Op.SemiringMap, (0,), (2,), op="neg", order=Order.EXACT),), (2, 1))
    test = ir.CoreGraph((*pair, tensor(2, (), "bool")), (0, 1),
                        (node(Op.SemiringMap, (0, 1), (2,), op="lt"),), (2,))
    body = replace(no, nodes=(node(Op.SemiringMap, (0,), (2,), op="affine", bias=1.),))
    g = ir.CoreGraph(tuple(tensor(i, ()) for i in range(6)) + (tensor(6, (), "bool"),), (6, 0, 1),
                     (ir.CoreNode(Op.StructuredCond, (6, 0, 1), (2, 3), regions=(yes, no)),
                      ir.CoreNode(Op.StructuredWhile, (2, 3), (4, 5), regions=(test, body))), (4, 5))
    assert select_default_policy(g) is Policy.EXACT
    plan = refine_with_policy(g, resolve_execution_policy(graph=g))
    assert len(plan.stages) == 2 and all(s.has_regions for s in plan.stages)
    for flag in (True, False):
        assert run_core_ir_shadow_parity(g, (flag, 1., 3.)).ok


def test_dominating_guard_fault_and_rollback():
    g = state_graph()
    g = replace(g, guards=(ir.Guard("CAPACITY_CEILING", (3, 2), 3),))
    args = (np.arange(8.),)
    initial = {"slot": np.ones(8)}
    actual = CudaCuteCoreIRShadow(refine_core_graph(g)).run(g, args, initial_state=initial)
    assert ir.decode_fault(actual.fault_slot) == (3, ir.TrapCode.CAPACITY_CEILING, 0, 3)
    assert actual.tokens_out == g.tokens_in
    np.testing.assert_array_equal(actual.state["slot"], initial["slot"])
    report = run_core_ir_shadow_parity(g, args, initial_state=initial)
    assert report.fault_exact_match and report.tokens_exact_match and not report.topological_stage_parity
    assert not report.ok and report.verdict == "✗"


def test_policy_resolution():
    assert POLICY_CHOICES == ("exact", "bounded", "fast")
    assert resolve_execution_policy().source == "default"
    assert select_default_policy(chain()) is Policy.BOUNDED
    assert select_default_policy(chain(order=Order.EXACT)) is Policy.EXACT
    assert resolve_execution_policy("exact", source="env").forbid_fp_reassociation
    assert parse_execution_policy(Policy.BOUNDED) is Policy.BOUNDED
    assert parse_execution_policy("fast", allow_fast_opt_in=True) is Policy.FAST
    assert resolve_execution_policy("bounded").source == "api"
    assert policy_config_from_args(SimpleNamespace(execution_policy="exact")).source == "cli"
    for raw in ("fast", "EXACT", "other", " exact", None, True, 1, Order.EXACT):
        with pytest.raises(ValueError):
            parse_execution_policy(raw)
    with pytest.raises(ValueError):
        resolve_execution_policy("fast", allow_fast_opt_in=1)


def test_serve_cli(monkeypatch, capsys):
    requests = []
    monkeypatch.setattr(server, "run_server", lambda engine, **kw: requests.append(engine))
    args = ["serve", "local", "--backend", "echo", "--execution-policy"]
    assert cli.main(args + ["fast"]) == 1
    assert "--allow-fast-execution" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        cli.main(args + ["invalid"])
    assert exc.value.code == 2
    assert not requests
    for flags in (["exact"], ["bounded"], ["fast", "--allow-fast-execution"]):
        assert cli.main(args + flags) == 0
    assert len(requests) == 3 and all(engine.info.backend == "echo" for engine in requests)

    # Real resolver has **kwargs (no named execution_policy param): must fail loudly, not drop EXACT.
    assert cli.main(["serve", "local", "--backend", "cuda_cute", "--execution-policy", "exact"]) == 1
    assert "does not support --execution-policy exact" in capsys.readouterr().err
    assert cli.main(["serve", "local", "--backend", "cuda_cute", "--execution-policy", "exact", "--json"]) == 1
    assert "does not support --execution-policy exact" in json.loads(capsys.readouterr().out)["error"]

    def resolve(model, *, execution_policy=None, **kwargs):
        return execution_policy

    monkeypatch.setattr(selkie, "_resolve_serve_engine", resolve)
    assert cli.main(["serve", "local", "--execution-policy", "exact"]) == 0
    assert requests[-1] == "exact"


def test_optimize_cli(monkeypatch, capsys):
    args = ["optimize", "shortlist_decoder", "--json"]
    assert cli.main(args + ["--execution-policy", "exact", "--allow-bounded"]) == 1
    assert "forbids --allow-bounded" in json.loads(capsys.readouterr().out)["error"]
    assert cli.main(args + ["--execution-policy", "fast"]) == 1
    capsys.readouterr()
    seen = []

    def optimize(*pos, **kwargs):
        seen.append(kwargs["allow_bounded_reassoc"])
        return SimpleNamespace(profile=SimpleNamespace(key=SimpleNamespace(sku="test")),
                               incumbent=None, best=None, pareto_frontier=(), search_ms=1.)

    monkeypatch.setattr(selkie, "optimize", optimize)
    monkeypatch.setattr(cli, "_candidate", lambda *args: {})
    assert cli.main(args) == 0
    assert "execution_policy" not in json.loads(capsys.readouterr().out)
    assert cli.main(args + ["--execution-policy", "fast", "--allow-fast-execution"]) == 0
    assert json.loads(capsys.readouterr().out)["execution_policy"] == "fast"
    assert seen == [False, True]


@pytest.mark.parametrize("family", ["llama", "qwen3", "gemma3_text", "qwen4_35b_a3b", "inkling_2_mini"])
@pytest.mark.parametrize("policy", list(Policy))
def test_shortlist_shadow(family, policy):
    config = default_hf_config(family, tiny=True, max_layers=1)
    g = lower_hf_config_to_coreir(config, batch=1, seq=4).expand()
    rng = np.random.default_rng(55)
    feed = {v.name: np.arange(4, dtype=np.int64).reshape(v.shape) if v.name == "tokens"
            else rng.normal(0., .08, v.shape) for v in g.values if v.id in g.inputs}
    report = run_core_ir_shadow_parity(g, feed, model_name=family, policy=policy,
                                       allow_fast_opt_in=policy is Policy.FAST)
    print(f"{family} {policy.value} {report.verdict} nodes={report.source_node_count} "
          f"stages={report.stage_count} fused={report.fused_group_count} "
          f"bytes={report.arena_bytes_reused}/{report.arena_bytes_raw} "
          f"abs={report.max_abs_diff} rel={report.max_rel_diff}")
    assert report.ok and report.verdict == "✓", report.detail
    assert report.topological_stage_parity and report.buffer_reuse_verified
    assert report.tokens_exact_match and report.fault_exact_match and report.aliasing_violations == 0
    assert report.max_abs_diff == report.max_rel_diff == 0.
    assert report.output_count == 1 and report.state_count > 0
    assert 0 < report.arena_reuse_ratio < 1
    assert not report.live_cuda_executed and report.live_cuda_device is report.live_cuda_max_abs_diff is None
    json.dumps(report.to_dict(), allow_nan=False)


def test_p1_exact_enforces_ordered_reduction():
    vals = np.array([1e20, 1.0, 1.0, 1.0, -1e20, 1.0, 1.0, 1.0], dtype=np.float64)
    g = ir.CoreGraph(
        (tensor(0, (8,), "float64"), tensor(1, (), "float64")),
        (0,),
        (node(Op.Reduce, (0,), (1,), op="sum", order=Order.BOUNDED),),
        (1,),
    )
    exact_plan = refine_core_graph(g, policy=Policy.EXACT)
    shadow_out = CudaCuteCoreIRShadow(exact_plan).run(g, (vals,)).outputs[0]
    ref_exact = ir.run_graph(
        replace(g, nodes=(replace(g.nodes[0], meta=replace(g.nodes[0].meta, order_policy=Order.EXACT)),)),
        (vals,),
    ).outputs[0]
    assert float(shadow_out) == float(ref_exact) == 3.0
    report = run_core_ir_shadow_parity(g, (vals,), policy=Policy.EXACT)
    assert report.ok and report.max_abs_diff == 0.0


def test_p1_arena_no_silent_coercion_traps():
    # 1) int64(2**32) passed into int32 ragged index must trap INDEX_BOUNDS, never wrap to 0.
    g_gather = ir.CoreGraph(
        (tensor(0, (4,), "float64"), tensor(1, (1,), "int32"), tensor(2, (1,), "float64")),
        (0, 1),
        (node(Op.RaggedGather, (0, 1), (2,), axis=0),),
        (2,),
        guards=(ir.Guard("INDEX_BOUNDS", (1, 0), 0),),
    )
    plan_g = refine_core_graph(g_gather)
    feed_g = (np.array([10., 20., 30., 40.]), np.array([2**32], dtype=np.int64))
    ref_g = ir.run_graph(g_gather, feed_g, trap_mode="latch")
    sh_g = CudaCuteCoreIRShadow(plan_g).run(g_gather, feed_g)
    assert ir.decode_fault(sh_g.fault_slot) == ir.decode_fault(ref_g.fault_slot)
    assert ir.decode_fault(sh_g.fault_slot)[1] is ir.TrapCode.INDEX_BOUNDS

    # 2) Non-bool mask [2] must trap INDEX_BOUNDS, never coerce to True.
    g_mask = ir.CoreGraph(
        (tensor(0, (4,), "float64"), tensor(1, (1,), "int32"),
         tensor(2, (1,), "bool"), tensor(3, (1,), "float64")),
        (0, 1, 2),
        (node(Op.RaggedGather, (0, 1, 2), (3,), axis=0),),
        (3,),
        guards=(ir.Guard("INDEX_BOUNDS", (1, 0), 0),),
    )
    plan_m = refine_core_graph(g_mask)
    feed_m = (np.array([1., 2., 3., 4.]), np.array([0], dtype=np.int32), np.array([2], dtype=np.int64))
    ref_m = ir.run_graph(g_mask, feed_m, trap_mode="latch")
    sh_m = CudaCuteCoreIRShadow(plan_m).run(g_mask, feed_m)
    assert ir.decode_fault(sh_m.fault_slot) == ir.decode_fault(ref_m.fault_slot)
    assert ir.decode_fault(sh_m.fault_slot)[1] is ir.TrapCode.INDEX_BOUNDS

    # 3) Float state position -0.75 must trap INVALID_STATE_WRITE and preserve state/tokens.
    g_state = ir.CoreGraph(
        (tensor(0, (), "float64"), tensor(1, (), "int32")),
        (0, 1),
        (ir.CoreNode(Op.StateWrite, (0, 1), (),
                     effects=(ir.Effect("s", 0, token_in=0, token_out=1),)),),
        (),
        tokens_in=(ir.EffectToken(0, "s", 0),),
        tokens_out=(ir.EffectToken(1, "s", 1),),
        state_slots=(ir.StateSlotDesc("s", (2,), "float64"),),
    )
    plan_s = refine_core_graph(g_state)
    init = {"s": np.array([3.0, 4.0])}
    feed_s = (np.array(9.0), np.array(-0.75, dtype=np.float64))
    ref_s = ir.run_graph(g_state, feed_s, initial_state=init, trap_mode="latch")
    sh_s = CudaCuteCoreIRShadow(plan_s).run(g_state, feed_s, initial_state=init)
    assert ir.decode_fault(sh_s.fault_slot) == ir.decode_fault(ref_s.fault_slot)
    assert ir.decode_fault(sh_s.fault_slot)[1] is ir.TrapCode.INVALID_STATE_WRITE
    np.testing.assert_array_equal(sh_s.state["s"], init["s"])
    assert sh_s.tokens_out == g_state.tokens_in


def test_p1_arena_preserves_fp64_intermediate_precision():
    g = ir.CoreGraph(
        (tensor(0, (), "float32"), tensor(1, (), "float32"),
         tensor(2, (), "float32"), tensor(3, (), "float32"), tensor(4, (), "float32")),
        (0, 1, 2),
        (node(Op.SemiringMap, (0, 1), (3,), op="add"),
         node(Op.SemiringMap, (3, 2), (4,), op="sub")),
        (4,),
    )
    feed = (np.array(float(2**24), dtype=np.float64),
            np.array(1.0, dtype=np.float64),
            np.array(float(2**24), dtype=np.float64))
    for policy in (Policy.EXACT, Policy.BOUNDED):
        report = run_core_ir_shadow_parity(g, feed, policy=policy)
        assert report.ok and report.max_abs_diff == 0.0
    out = CudaCuteCoreIRShadow(refine_core_graph(g, policy=Policy.EXACT)).run(g, feed).outputs[0]
    assert float(out) == 1.0


def test_p1_region_local_staged_journal_and_zero_trip_tokens():
    # Region-local StateSlotDesc written to staged_journal inside StructuredCond,
    # followed by zero-trip StructuredWhile: must preserve staged_state AND dynamic token IDs!
    slot = ir.StateSlotDesc("s", (), "float64")
    t_in = ir.EffectToken(0, "s", 0, phase="staged_journal")
    t_mid = ir.EffectToken(1, "s", 1, phase="staged_journal")
    t_no = ir.EffectToken(4, "s", 1, phase="staged_journal")
    t_join = ir.EffectToken(2, "s", 1, phase="staged_journal")
    t_out = ir.EffectToken(3, "s", 1, phase="staged_journal")
    yes = ir.CoreGraph(
        (tensor(0, (), "float64"),),
        (0,),
        (ir.CoreNode(Op.StateWrite, (0,), (),
                     effects=(ir.Effect("s", 0, token_in=0, token_out=1,
                                        phase="staged_journal", commit_rule="staged_journal"),)),),
        (0,),
        tokens_in=(t_in,),
        tokens_out=(t_mid,),
        state_slots=(slot,),
    )
    no = ir.CoreGraph(
        (tensor(0, (), "float64"),),
        (0,),
        (ir.CoreNode(Op.StateWrite, (0,), (),
                     effects=(ir.Effect("s", 0, token_in=0, token_out=4,
                                        phase="staged_journal", commit_rule="staged_journal"),)),),
        (0,),
        tokens_in=(t_in,), tokens_out=(t_no,), state_slots=(slot,),
    )
    w_test = ir.CoreGraph(
        (tensor(0, (), "float64"), tensor(1, (), "bool")), (0,),
        (node(Op.Const, (), (1,), value=False, dtype="bool"),), (1,),
    )
    w_body = ir.CoreGraph(
        (tensor(0, (), "float64"),), (0,), (), (0,),
        tokens_in=(t_join,), tokens_out=(t_join,),
    )
    g = ir.CoreGraph(
        (tensor(0, (), "bool"), tensor(1, (), "float64"),
         tensor(2, (), "float64"), tensor(3, (), "float64")),
        (0, 1),
        (ir.CoreNode(Op.StructuredCond, (0, 1), (2,), regions=(yes, no)),
         ir.CoreNode(Op.StructuredWhile, (2,), (3,), regions=(w_test, w_body))),
        (3,),
        tokens_in=(t_in,),
        tokens_out=(t_out,),
    )
    feed = (np.array(True), np.array(4.0))
    ref = ir.run_graph(g, feed)
    plan = refine_core_graph(g)
    sh = CudaCuteCoreIRShadow(plan).run(g, feed)
    assert sh.staged_state.keys() == ref.staged_state.keys() == {"s"}
    np.testing.assert_array_equal(sh.staged_state["s"], ref.staged_state["s"])
    assert sh.tokens_out == ref.tokens_out
    assert run_core_ir_shadow_parity(g, feed).ok


def test_p1_forged_fast_plan_requires_caller_opt_in():
    g = chain(3)
    bounded = refine_core_graph(g)
    forged = reseal(bounded, policy=Policy.FAST, allow_fast_opt_in=True)
    with pytest.raises(VerificationError, match="allow_fast_opt_in=True"):
        verify_refined_plan(forged, g)
    with pytest.raises(VerificationError, match="allow_fast_opt_in=True"):
        CudaCuteCoreIRShadow(forged).run(g, (np.arange(8.),))
    assert verify_refined_plan(forged, g, allow_fast_opt_in=True).ok


def test_p2_strict_types_natural_align_and_exact_compare():
    g = chain(2)
    plan = refine_core_graph(g, enable_fusion=False)
    with pytest.raises(VerificationError, match="totals"):
        verify_refined_plan(reseal(plan, arena_bytes_reused=float(plan.arena_bytes_reused)), g)

    # Natural alignment enforced even when alignment_bytes=1.
    g_align = ir.CoreGraph(
        (tensor(0, (1,), "bool"), tensor(1, (2,), "float64"), tensor(2, (2,), "float64")),
        (0, 1),
        (node(Op.SemiringMap, (1,), (2,), op="neg"),),
        (0, 2),
    )
    p_align = refine_core_graph(g_align, alignment_bytes=1)
    fp64_buf = next(b for b in p_align.buffers if b.value_id == 1)
    assert fp64_buf.offset % 8 == 0
    assert verify_refined_plan(p_align, g_align).ok

    # Zero-volume unrepresentable stride rejected.
    g_stride = ir.CoreGraph((tensor(0, (0, 2**62), "float64"),), (0,), (), (0,))
    with pytest.raises(VerificationError, match="overflow"):
        refine_core_graph(g_stride)

    # Exact compare rejects nonzero float tolerance mismatch.
    from selkie.backends.cuda_cute.core_ir_shadow import _compare
    a = ir.InterpResult((np.array([1e-46], dtype=np.float64),), {}, ir.new_fault_slot(), (), ())
    b = ir.InterpResult((np.array([0.0], dtype=np.float64),), {}, ir.new_fault_slot(), (), ())
    ok_exact, _, _ = _compare(a, b, 1e-12, 1e-12, exact_mode=True)
    ok_bounded, _, _ = _compare(a, b, 1e-12, 1e-12, exact_mode=False)
    assert not ok_exact and ok_bounded
