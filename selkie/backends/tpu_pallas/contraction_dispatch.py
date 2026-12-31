"""Route larger tiles through the verified TPU launch binder."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_pallas_contraction, use_reg_vec
from selkie.lower.contraction_ir import ContractionSchedule, ContractionSpec


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "v6e") -> DispatchResult:
    if use_reg_vec(spec, schedule, arch):
        program = emit_pallas_contraction(spec, schedule, arch=arch)
        return DispatchResult("reg_vec", "tpu_pallas", program.launches[0].symbol, program, None)
    # A single expert with unit routing weights implements a dense projection.
    args = (("launch", "ragged_gmm_moe"), ("arch", arch.removeprefix("tpu_")),
            ("codec", spec.rhs_layout.codec.value))
    return DispatchResult("matrix_core_delegate", "tpu_pallas", "emit", None,
                          f"{__package__}.emit.emit", args)
