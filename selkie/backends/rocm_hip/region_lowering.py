"""Offline gfx942 Wave64 linking. No HIP driver is loaded."""
from ...contracts import require
from ...lower.dsl import lower_overlay_to_target
from ...lower.execution_plan import verify_execution_plan
from ...lower.region_lowering import capabilities_for, emit_graph, gpu_dispatch


def mock_dispatch(report, launch):
    """Replay the verified pointer ABI through a CPU callback in tape order."""
    require(report.backend == "rocm_hip", "expected a HIP deployment")
    tape = report.execution_plan
    verify_execution_plan(tape)
    stages = {d.source_key: d for group in report.hip_launches.values() for d in group}
    refs = {k.kernel_id: k for k in tape.kernels}
    for epoch in tape.epochs:
        for op in epoch.ops:
            stage = stages[refs[op.kernel_id].source_key]
            require(stage.source_key == refs[op.kernel_id].source_key and op.threads == (64, 1, 1),
                    "unlinked HIP dispatch")
            launch(stage, op.bindings)


class HipAdapter:
    backend = "rocm_hip"

    def realize(self, graph, profile, overlay):
        report = lower_overlay_to_target(graph.model, overlay, profile, ctx=graph.model.max_len)
        leaves = report.hip_launches

        def emit(region, context, capability):
            if len(region.ops) == 1:
                return leaves[region.ops[0].op_id]
            return (gpu_dispatch(region, context, hip=True),)

        return emit_graph(graph, report, profile, emit, capabilities_for(profile, ("fanout_linear",)),
                          report, overlay)
