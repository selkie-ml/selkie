"""Link the canonical CUDA launch descriptors and generated one-warp ABI."""
from dataclasses import replace

from ...contracts import require
from ...lower.dsl import lower_overlay_to_target
from ...lower.plan import kernel_launch_geometry, verify_cuda_geometry
from ...lower.region_lowering import (
    Dispatch, capabilities_for, commit_groups, decoder_guard, emit_graph, gpu_dispatch,
)
from ...ops import OpKind
from .emit import emit_dense_bf16_kernel


def _dense(region, context, stages):
    """Keep the MMA accumulator FP32 through split-K and round at the SSA edge."""
    op, = region.ops
    require(decoder_guard(context.physical.model, op), "unsupported dense epilogue")
    first = stages[0]
    m, n, k = first.kernel_shape
    reads = op.inputs + op.weights
    if len(stages) == 1 and first.split_k == 1 and n % 8 == 0:
        require((first.grid, first.threads, first.shared_bytes) == kernel_launch_geometry(
            "dense", first.kernel_shape), "CUDA ABI mismatch")
        source = emit_dense_bf16_kernel(first.arch, m, n, k, fanout=(n,))
        name = "selkie_dense_bf16_fanout"
        return (Dispatch(name, source, reads, (op.outputs[0].name,), first.grid, first.threads,
                         first.shared_bytes, replace(first, kernel_name=name), tile=(16, 8, 16)),)
    source = emit_dense_bf16_kernel(first.arch, m, n, k, split_k=first.split_k)
    result = []
    for stage in stages:
        require((stage.grid, stage.threads, stage.shared_bytes) == kernel_launch_geometry(
            stage.kernel_name, stage.kernel_shape, split_k=stage.split_k), "CUDA ABI mismatch")
        tmp = "$acc." + stage.op_id
        result.append(Dispatch(stage.kernel_name, source, reads, (tmp,), stage.grid, stage.threads,
                               stage.shared_bytes, stage, ((tmp, 4*m*n*stage.split_k),),
                               tile=(16, 8, 16) if stage is first else None,
                               reduction_flops=0 if stage is first else m*n*(first.split_k-1)))
        reads = (tmp,)
    cast = f"""#include <cuda_bf16.h>
extern "C" __global__ void selkie_round_bf16(const float *x, __nv_bfloat16 *y) {{
    for (int i=threadIdx.x;i<{n};i+=32) {{
        int j=blockIdx.x*{n}+i;
        y[j]=__float2bfloat16_rn(x[j]);
    }}
}}
"""
    result.append(Dispatch("selkie_round_bf16", cast, reads, (op.outputs[0].name,),
                           (m, 1, 1), (32, 1, 1)))
    return tuple(result)


def _emit(region, context, capability):
    op = region.ops[0]
    stages = context.report.cuda_launches[op.op_id]
    if capability.emitter_key == "native:op:Linear":
        return _dense(region, context, stages)
    if region.pattern == "fanout_linear":
        launches = [context.report.cuda_launches[o.op_id] for o in region.ops]
        m, _, k = stages[0].kernel_shape
        widths = tuple(group[0].kernel_shape[1] for group in launches)
        if (any(len(group) != 1 or group[0].split_k != 1 or group[0].kernel_shape != (m, n, k) or n % 8
                for group, n in zip(launches, widths))
                or not all(decoder_guard(context.physical.model, o) and o.inputs == op.inputs
                           for o in region.ops)
                or region.weights != tuple(o.weights[0] for o in region.ops)
                or region.outputs != tuple(o.outputs[0] for o in region.ops)):
            return ()
        shape = m, sum(widths), k
        source = emit_dense_bf16_kernel(stages[0].arch, *shape, fanout=widths)
        grid, threads, shared = kernel_launch_geometry("dense", shape)
        verify_cuda_geometry(grid, threads, shared, context.profile)
        return (Dispatch("selkie_dense_bf16_fanout", source, op.inputs + region.weights,
                         tuple(t.name for t in region.outputs), grid, threads, shared,
                         tile=(16, 8, 16)),)
    if op.op is OpKind.TreeVerifyCommit:
        return tuple(gpu_dispatch(region, context, hip=False, bindings=g)
                     for g in commit_groups(context.physical.model))
    dispatch = gpu_dispatch(region, context, hip=False)
    if not stages[0].kernel_shape:
        stage, = stages
        require(stage.threads == dispatch.threads == (32, 1, 1) and stage.grid == dispatch.grid
                and not stage.shared_bytes, "invalid CUDA row ABI")
        dispatch = replace(dispatch, native=replace(stage, kernel_name=dispatch.entry_name))
    elif op.op is OpKind.GQAAttention:
        # Canonical flash takes contiguous [B,L,KV,D]. A tree needs explicit
        # ancestry and separate pending planes, so emit the masked implementation.
        require(not stages[0].policy.attention, "unsupported CUDA attention tile")
    verify_cuda_geometry(dispatch.grid, dispatch.threads, dispatch.local_bytes, context.profile)
    return (dispatch,)


class CudaAdapter:
    backend = "cuda_cute"

    def realize(self, graph, profile, overlay):
        require(profile.warp_size == 32 and not overlay.sync_contracts, "unsupported CUDA sync or warp")
        report = lower_overlay_to_target(graph.model, overlay, profile, ctx=graph.model.max_len)
        caps = capabilities_for(profile, ("fanout_linear",), ("op:Linear",))
        return emit_graph(graph, report, profile, _emit, caps, report, overlay)
