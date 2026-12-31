"""Route larger tiles to the existing CuTe planning and emission API."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_contraction
from selkie.lower.contraction_ir import CodecKind, ContractionFamily, ContractionSchedule, ContractionSpec


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "sm_89") -> DispatchResult:
    spec.validate_schedule(schedule)
    if schedule.family == ContractionFamily.REG_VEC and schedule.bm <= 8:
        program = emit_contraction(spec, schedule, "cuda", arch=arch)
        return DispatchResult("reg_vec", "cuda_cute", program.launches[0].symbol, program, None)
    layout = spec.rhs_layout
    # AWQ has no dedicated dense emitter. Leave feasibility and layout
    # checks to the descriptor API, without treating zero points as offsets.
    symbol = {
        CodecKind.BF16: "emit_dense_bf16_kernel",
        CodecKind.FP16: "emit_dense_fp16_kernel",
        CodecKind.FP8: ("emit_dense_mxfp8_kernel" if layout.scale_dtype == "e8m0"
                        else "emit_dense_fp8_kernel"),
        CodecKind.Q4_G64: "emit_q4_g64_linear_kernel",
        CodecKind.NVFP4: "emit_dense_nvfp4_kernel",
        CodecKind.AWQ_U4: "emit_cute_dsl_descriptor",
    }[layout.codec]
    return DispatchResult("matrix_core_delegate", "cuda_cute", symbol, None,
                          f"{__package__}.emit.{symbol}")
