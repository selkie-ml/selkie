"""Route larger tiles through Prepared and its gfx942_kernels.hip Launch sequence."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_contraction
from selkie.lower.contraction_ir import ContractionFamily, ContractionSchedule, ContractionSpec


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "gfx942") -> DispatchResult:
    spec.validate_schedule(schedule)
    if schedule.family == ContractionFamily.REG_VEC and schedule.bm <= 8:
        program = emit_contraction(spec, schedule, "hip", arch=arch)
        return DispatchResult("reg_vec", "rocm_hip", program.launches[0].symbol, program, None)
    return DispatchResult("matrix_core_delegate", "rocm_hip", "Prepared", None,
                          f"{__package__}.kernels.Prepared")
