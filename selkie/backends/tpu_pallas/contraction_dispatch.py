"""Route larger tiles through the verified TPU launch binder."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_pallas_contraction
from selkie.lower.contraction_ir import ContractionFamily, ContractionSchedule, ContractionSpec


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "v6e") -> DispatchResult:
    spec.validate_schedule(schedule)
    if schedule.family == ContractionFamily.REG_VEC and schedule.bm <= 8:
        program = emit_pallas_contraction(spec, schedule, arch=arch)
        return DispatchResult("reg_vec", "tpu_pallas", program.launches[0].symbol, program, None)
    return DispatchResult("matrix_core_delegate", "tpu_pallas", "emit", None,
                          f"{__package__}.emit.emit")
