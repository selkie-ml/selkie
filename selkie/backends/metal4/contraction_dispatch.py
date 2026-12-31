"""Route larger tiles to the Metal EmitterRegistry's certified projection path."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_contraction
from selkie.lower.contraction_ir import ContractionFamily, ContractionSchedule, ContractionSpec


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "metal40") -> DispatchResult:
    spec.validate_schedule(schedule)
    if schedule.family == ContractionFamily.REG_VEC and schedule.bm <= 8:
        program = emit_contraction(spec, schedule, "metal", arch=arch)
        return DispatchResult("reg_vec", "metal4", program.launches[0].symbol, program, None)
    return DispatchResult("matrix_core_delegate", "metal4", "emit_certified", None,
                          f"{__package__}.registry.emit_certified")
