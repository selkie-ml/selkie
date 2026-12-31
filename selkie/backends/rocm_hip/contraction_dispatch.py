"""Route larger tiles through Prepared and its gfx942_kernels.hip Launch sequence."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_contraction, use_reg_vec
from selkie.lower.contraction_ir import CodecKind, ContractionSchedule, ContractionSpec
from .kernels import Q4


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "gfx942") -> DispatchResult:
    if use_reg_vec(spec, schedule, arch):
        program = emit_contraction(spec, schedule, "hip", arch=arch)
        return DispatchResult("reg_vec", "rocm_hip", program.launches[0].symbol, program, None)
    name = {CodecKind.BF16: "bf16_gemm", CodecKind.FP8: "fp8_gemm",
            CodecKind.Q4_G64: Q4}[spec.rhs_layout.codec]
    return DispatchResult("matrix_core_delegate", "rocm_hip", "Prepared", None,
                          f"{__package__}.kernels.Prepared", (("name", name),))
