"""Route larger tiles to the existing CuTe planning and emission API."""
from selkie.codegen.contraction_emitter import DispatchResult, emit_contraction, use_reg_vec
from selkie.lower.contraction_ir import CodecKind, ContractionSchedule, ContractionSpec


def dispatch_contraction(spec: ContractionSpec, schedule: ContractionSchedule, *,
                         arch: str = "sm_89") -> DispatchResult:
    if use_reg_vec(spec, schedule, arch):
        program = emit_contraction(spec, schedule, "cuda", arch=arch)
        return DispatchResult("reg_vec", "cuda_cute", program.launches[0].symbol, program, None)
    layout = spec.rhs_layout
    # The native CuTe API uses compact architecture names.
    args = dict(arch=arch.replace("sm_", "sm").removesuffix("a"), m=spec.m, n=spec.n, k=spec.k)
    if schedule.split_k > 1:
        args["split_k"] = schedule.split_k
    symbol = {
        CodecKind.BF16: "emit_dense_bf16_kernel",
        CodecKind.FP16: "emit_dense_fp16_kernel",
        CodecKind.FP8: ("emit_dense_mxfp8_kernel" if layout.scale_dtype == "e8m0"
                        else "emit_dense_fp8_kernel"),
        CodecKind.Q4_G64: "emit_q4_g64_linear_kernel",
        CodecKind.NVFP4: "emit_dense_nvfp4_kernel",
    }[layout.codec]
    return DispatchResult("matrix_core_delegate", "cuda_cute", symbol, None,
                          f"{__package__}.emit.{symbol}", tuple(args.items()))
