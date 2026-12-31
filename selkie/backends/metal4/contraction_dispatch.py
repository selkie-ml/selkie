"""Route larger tiles to the Metal EmitterRegistry's certified projection path."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_contraction, use_reg_vec
from selkie.lower.contraction_ir import CodecKind, ContractionSchedule, ContractionSpec


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "metal40") -> DispatchResult:
    if use_reg_vec(spec, schedule, arch):
        program = emit_contraction(spec, schedule, "metal", arch=arch)
        return DispatchResult("reg_vec", "metal4", program.launches[0].symbol, program, None)
    certified = spec.rhs_layout.codec in (CodecKind.BF16, CodecKind.Q4_G64)
    symbol = "emit_certified" if certified else "emit_generic"
    return DispatchResult("matrix_core_delegate", "metal4", symbol, None,
                          f"{__package__}.registry.{symbol}")
