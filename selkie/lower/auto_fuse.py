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
from .fusion import FusedGraph, _rules
from .prefusion import PrefusionPlan
from .template_compile import (PreparedFusion, TemplateProgram, compile_prepared_fusion,
                               prepare_fusion)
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
    spec: ModelSpec | PreparedFusion, *, backend="msl", target=None, overlay=None, certificate=None,
    prefusion: PrefusionPlan | None = None, prefusion_kwargs=None, ar_inplace=None,
    pack_state_slabs=None, profile_or_hw=None, cost_guided=None, allow_sibling_fusion=None,
    cost_profile=None, programs: Sequence[SubgraphProgram] = (), execution_plan: ExecutionPlan | None = None,
    layout_map=None, schedule_dag_opt=True, eliminate_war_aliases=True, dag_cost_guided=False,
    dag_allow_reorder=True, emit_numcheck=True, numcheck_seed=0, materialize=True,
    contract=None, optimize=None, enabled_rules=None, disabled_rules=(), discover_clusters=None,
    external_cache_pressure_bytes=None, regime=None, allow_variants=None,
) -> AutoFusionResult | TemplateProgram:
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
    if prefusion is not None and (certificate is not None or prefusion_kwargs):
        raise ValueError("provide either a prefusion plan or its construction inputs")
    options = dict(prefusion_kwargs or {})
    options["target"] = target
    supplied = dict(contract=contract, optimize=optimize, ar_inplace=ar_inplace,
                    pack_state_slabs=pack_state_slabs, profile_or_hw=profile_or_hw,
                    cost_guided=cost_guided, allow_sibling_fusion=allow_sibling_fusion,
                    cost_profile=cost_profile, overlay=overlay, discover_clusters=discover_clusters,
                    external_cache_pressure_bytes=external_cache_pressure_bytes,
                    regime=regime, allow_variants=allow_variants)
    options.update((k, v) for k, v in supplied.items() if v is not None)
    if enabled_rules is not None or disabled_rules:
        options["enabled_rules"] = _rules(enabled_rules, disabled_rules)
    if type(spec) is PreparedFusion:
        if prefusion is not None or certificate is not None:
            raise ValueError("prepared fusion already has a prefusion plan")
        prepared = spec
    else:
        prepared = prepare_fusion(spec, certificate=certificate, prefusion=prefusion, **options)
        options = {}
    graph = compile_prepared_fusion(prepared, materialize=materialize, **options)
    if not materialize:
        return graph
    prefusion = prepared.prefusion_plan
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
        if profile_or_hw is None:
            profile_or_hw = prepared.profile_or_hw
        verify_execution_plan(execution_plan, profile=profile_or_hw)
        execution_plan, stats, moves = reschedule_execution_plan_with_stats(
            execution_plan, profile_or_hw, layout_map=layout_map, eliminate_war=eliminate_war_aliases,
            annotate_spans=True, force_direct=all(s.kind != "icb" for s in execution_plan.segments),
            allow_reorder=dag_allow_reorder, cost_guided=dag_cost_guided, profile=profile_or_hw)
    cases = tuple(case for p in programs for case in make_numcheck_cases(
        p, seed=numcheck_seed)) if emit_numcheck else ()
    return AutoFusionResult(prefusion, graph, programs, kernels, execution_plan, stats, moves,
                            cases, backend, target, emission_ms)
