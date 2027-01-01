"""CUDA code generation and episode execution. Device discovery is opt-in."""
from .causal_slice_lower import (
    CudaWorkWindow, CudaCausalGuard, lower_cuda_work_window, lower_cuda_causal_guard,
    emit_causal_zero_fill_kernels,
)
from .graph_runner import (
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, PdlProof,
    CudaGraphEdge, CudaGraphNode, CudaGraphNodeKind, CudaGraphPlan, CudaGraphSession,
    CudaRoundReceipt, CudaWipeReceipt, LiveCudaGraphDriver, MockCudaGraphDriver,
    CudaKernelBinding, validate_kernel_binding_geometry, build_cuda_graph_plan,
    build_causal_zero_fill_plan, graph_cuda_source, graph_topology, verify_zero_u64,
)
from .ops_cuh import emit_ops_cuh, pack_round_control_block
from .cuda_driver import (
    CudaBuffer, CudaStream, CudaProbeDriver, CudaWipeError, NvccProbeDriver, cuda_available,
    ingest_stage1_receipt, load_ram_cdll, nvcc_version, wipe_cuda_buffers,
)
from .runtime import CudaBackendRunner

_EMITTERS = (
    "emit_dense_nvfp4_kernel", "emit_dense_mxfp8_kernel",
    "arch_supports_bf16", "arch_supports_cp_async", "emit_dense_fp16_kernel", "kernel_launch_geometry",
    "emit_cute_dsl_descriptor", "emit_dense_w8a8_kernel", "emit_dense_bf16_kernel",
    "emit_dense_fp8_kernel", "emit_q4_g64_linear_kernel", "emit_grouped_moe_kernel",
    "emit_flash_decoding_kernel", "emit_prefill_attention_kernel", "emit_qwen4_kernels",
    "repack_weights_cuda", "emit_certification_bundle",
    "emit_tiled_gemm", "emit_q4_decode_tile", "q4_decode_tile", "kv_split_options", "emit_nvfp4_unpack",
    "emit_tcgen05_nvfp4",
)

__all__ = (
    "emit_custom_op",
    "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION", "PdlProof",
    "CudaWorkWindow", "CudaCausalGuard", "lower_cuda_work_window", "lower_cuda_causal_guard",
    "emit_causal_zero_fill_kernels", "build_causal_zero_fill_plan",
    "load_ram_cdll", "nvcc_version", "CudaKernelBinding", "validate_kernel_binding_geometry",
    "CudaProbeDriver", "NvccProbeDriver", "ingest_stage1_receipt", "wipe_cuda_buffers",
    "CudaBuffer", "CudaStream", "CudaWipeError", "cuda_available", "emit_ops_cuh", "pack_round_control_block",
    "CudaGraphNodeKind", "CudaGraphNode", "CudaGraphEdge", "CudaGraphPlan", "CudaGraphSession",
    "CudaRoundReceipt", "CudaWipeReceipt", "MockCudaGraphDriver", "LiveCudaGraphDriver",
    "build_cuda_graph_plan", "graph_cuda_source", "graph_topology", "verify_zero_u64", "CudaBackendRunner",
    *_EMITTERS,
)


def __getattr__(name):
    if name in _EMITTERS:
        from . import emit
        return getattr(emit, name)
    raise AttributeError(name)


def emit_custom_op(node, *args, registry=None, **kwargs):
    """Emit a registered custom kernel for this backend."""
    from ...registry import emit_custom_op as emit
    return emit(node, "cuda_cute", *args, registry=registry, **kwargs)
