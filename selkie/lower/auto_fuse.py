"""Offline fusion, row-program emission and optional execution-tape scheduling."""
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import prod
from time import perf_counter

from ..codegen import BACKEND_TARGETS, EmittedKernel, TargetSpec, emit_program
from ..ir import ModelSpec
from ..numcheck.types import CaseSpec
from ..ops import OpKind
from .dag_scheduler import DagScheduleStats, WarRelocation, reschedule_execution_plan_with_stats
from .execution_plan import ExecutionPlan, verify_execution_plan
from .fusion import FusedGraph, fuse_model
from .prefusion import PrefusionPlan, build_prefusion_plan
from .subgraph_ir import Elementwise, Load, Store, SubgraphProgram, Tensor, make_numcheck_cases


@dataclass(frozen=True, slots=True)
class AutoFusionResult:
    prefusion_plan: PrefusionPlan
    fused_graph: FusedGraph
    subgraph_programs: tuple[SubgraphProgram, ...]
    emitted_kernels: tuple[EmittedKernel, ...]
    execution_plan: ExecutionPlan | None
    dag_stats: DagScheduleStats | None
    war_relocations: tuple[WarRelocation, ...]
    numcheck_cases: tuple[CaseSpec, ...]
    backend: str
    target_spec: TargetSpec
    emission_ms: float = field(compare=False)


def _representative_programs(graph):
    """Lower one shape-matched residual add, retaining its source operation ID."""
    tensors = {t.name: t for op in graph.model.ops for t in op.outputs}
    for region in graph.ops:
        for op in region.ops:
            if (op.op is not OpKind.ElementwiseAct or dict(op.attrs).get("op") != "add"
                    or len(op.inputs) != 2 or len(op.outputs) != 1 or op.state_writes):
                continue
            out, = op.outputs
            dtype = out.dtype
            if (dtype not in ("bf16", "f16", "f32") or len(out.shape) < 2
                    or any(k not in tensors or tensors[k].shape != out.shape
                           or tensors[k].dtype != dtype for k in op.inputs)):
                continue
            return (SubgraphProgram(
                name="residual_add", dims=(("m", prod(out.shape[:-1])), ("d", out.shape[-1])),
                ops=(Load("lhs", Tensor("lhs", "md", dtype)), Load("rhs", Tensor("rhs", "md", dtype)),
                     Elementwise("total", "add", ("lhs", "rhs")), Store(Tensor("out", "md", dtype), "total")),
                metadata=(("source_op", op.op_id),)),)
    return ()


def run_auto_fusion_pipeline(
    spec: ModelSpec, *, backend="msl", target=None, overlay=None, certificate=None,
    prefusion: PrefusionPlan | None = None, prefusion_kwargs=None, ar_inplace=False,
    pack_state_slabs=True, profile_or_hw=None, cost_guided=True, allow_sibling_fusion=True,
    cost_profile=None, programs: Sequence[SubgraphProgram] = (), execution_plan: ExecutionPlan | None = None,
    layout_map=None, schedule_dag_opt=True, eliminate_war_aliases=True, dag_cost_guided=False,
    dag_allow_reorder=True, emit_numcheck=True, numcheck_seed=0,
) -> AutoFusionResult:
    """Emit explicit programs or a supported example from the verified graph.

    The optional tape already owns its kernel bindings. Emission never replaces
    them or assumes the example covers every fused region.
    """
    if backend not in ("msl", "cuda", "hip", "pallas"):
        raise ValueError(f"unsupported backend {backend!r}")
    if target is None:
        target = BACKEND_TARGETS[backend]
    elif isinstance(target, str):
        target = BACKEND_TARGETS.get(target)
    if not isinstance(target, TargetSpec) or target.backend != backend:
        raise ValueError(f"expected a {backend} target")
    if prefusion is None:
        prefusion = build_prefusion_plan(spec, certificate, **(prefusion_kwargs or {}))
    elif certificate is not None or prefusion_kwargs:
        raise ValueError("provide either a prefusion plan or its construction inputs")
    # fuse_model verifies the source-bound plan before selection and replays
    # verify_fused_graph(proof_carrying=True) before returning.
    graph = fuse_model(
        spec, overlay, ar_inplace=ar_inplace, pack_state_slabs=pack_state_slabs,
        profile_or_hw=profile_or_hw, cost_guided=cost_guided, allow_sibling_fusion=allow_sibling_fusion,
        prefusion=prefusion, cost_profile=cost_profile, proof_carrying_verify=True)
    programs = tuple(programs) or _representative_programs(graph)
    for program in programs:
        if not isinstance(program, SubgraphProgram):
            raise TypeError("expected a SubgraphProgram")
        program.validate()
    start = perf_counter()
    kernels = tuple(emit_program(p, target) for p in programs)
    emission_ms = (perf_counter() - start) * 1000
    stats, moves = None, ()
    if execution_plan is not None and schedule_dag_opt:
        verify_execution_plan(execution_plan, profile=profile_or_hw)
        execution_plan, stats, moves = reschedule_execution_plan_with_stats(
            execution_plan, profile_or_hw, layout_map=layout_map, eliminate_war=eliminate_war_aliases,
            allow_reorder=dag_allow_reorder, cost_guided=dag_cost_guided, profile=profile_or_hw)
    cases = tuple(case for p in programs for case in make_numcheck_cases(
        p, seed=numcheck_seed)) if emit_numcheck else ()
    return AutoFusionResult(prefusion, graph, programs, kernels, execution_plan, stats, moves,
                            cases, backend, target, emission_ms)
