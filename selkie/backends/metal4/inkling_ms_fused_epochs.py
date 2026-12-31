"""Optional Metal 4.1 fusions for the native Inkling multi-stream tapes.

Keep nvfp4_down and moe_reduce_conv_res separate. An expert-grouped run can
span up to eight distinct streams. A stream-owned fused reduction would lose
expert weight reuse, and a run cannot see all eight routes for each stream.

The stock planner supplies _slots, _split_k, inkling_ms_kernels.source() and
the exact visit offsets. Rewrite only adjacent operations, then let the plan
builder recompute the barriers and verify the resulting direct tape.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ...contracts import OrderPolicy
from ...lower.dag_scheduler import schedule_annotated_epochs
from ...lower.execution_plan import (
    AccessMode, BarrierKind, ByteSpan, EpochStep, ExecutionPlan, KernelArtifactRef, LaunchNode,
    StorageClass, build_execution_plan, make_rcb,
)
from .fp16_unpack_kernels import VALID_UNPACK_MODES, ms_nvfp4_lazy_kernel_src
from .inkling_ms_plan import (
    InklingMSConfig, InklingMSWeights, InklingMultiStreamEpisode,
    _visit_table, build_inkling_ms_plans,
)
from .runner import Metal4Runner


def small_m_epochs(epochs, slots, kernels, offsets, arena_size, visits, glue_effects, *, schedule):
    """Bound indirect row and route accesses by the full compiled Arena fields."""
    read, write = AccessMode.READ, AccessMode.WRITE
    ordered = sorted(offsets, key=offsets.get)
    ends = dict(zip(ordered, [offsets[k] for k in ordered[1:]] + [arena_size]))
    routes = "n_runs run_expert run_start run_len"
    commit = " commit_raw" if "commit_raw" in offsets else ""
    post = "proj spec_k spec_v" + (" commit_k commit_v commit_raw" if commit else "")
    lse = " tile_lse_sum" if "tile_lse_sum" in offsets else ""
    logits = " bma_logits" if "bma_logits" in offsets else ""
    tiles = "bma_tile_max bma_tile_id bma_tile_lse_max bma_tile_lse_sum"
    effects = {
        "ms_embed": ("", "x bad"),
        "ms_post_qkv": ("features proj", post),
        "ms_b1_proj6_gemv_post_qkv": ("codes sx features", post),
        "ms_b1_combine_post_qkv_sk2": ("sx features", post),
        "w32_proj6_gemv_char4_c8_t256": ("codes sx", "proj"),
        "w32_proj6_panel_sk2": ("codes", ""),
        "w32_combine_proj6_sk2": ("sx", "proj"),
        "w32_oproj_panel_sk8": ("ocodes", ""),
        "w32_oproj_gemv_int4_vec16_c4_t128": ("ocodes osx", "raw_vec"),
        "ms_b1_oproj_gemv_conv": ("ocodes osx x", "x" + commit),
        "ms_router_gemv": ("features", "logits"),
        "ms_final_read": ("x blocks", "raw features codes sx"),
        "ms_head_kt2": ("codes sx", "scores ids" + lse + logits),
        "ms_pack": ("bad scores ids" + lse, ""),
        "ms_bma_mix_stage1": ("bad bma_logits", tiles),
        "ms_bma_mix_reduce": ("bad " + tiles, ""),
    }

    def fields(op):
        if op.op_id in glue_effects:
            return glue_effects[op.op_id]
        name = op.kernel_id
        if name.startswith("ms_unified_gqa_"):
            return "proj", ""
        if name.startswith("ms_unified_merge_"):
            return "proj spec_k spec_v", "ocodes osx"
        if name.startswith("ms_b1_nvfp4_down_conv_m1_"):
            return routes + " hidden inv probs x", "x" + commit
        if name.startswith(("w32_nvfp4_", "ms_mxfp8_")):
            if "_gate_" in name:
                return routes + " features lhs", "hidden"
            return routes + " hidden", "projected"
        return effects[name]  # Fail closed on new kernels.

    def annotate(op):
        v = int(op.op_id.split("_", 1)[0][1:])
        reads, writes = fields(op)
        spans = tuple(ByteSpan(offsets[k], ends[k], mode)
                      for names, mode in ((reads, read), (writes, write))
                      for k in names.split() if k not in ("history", "sq_part", "proj_partial"))
        bindings = []
        for b in op.bindings:
            slot = slots[b.slot_id]
            if b.slot_id == 6 and not b.byte_offset:
                if not spans:
                    raise ValueError(f"missing Arena effects for {op.kernel_id}")
                ranges = spans
                b = replace(b, access=write if any(s.access is write for s in spans) else read)
            elif slot.name == "bma_ctrl":
                # The encoder reads this same whole control block for bounded Y.
                ranges = ()
            elif b.slot_id in (3, 4, 5, 7, 8, 9):
                # Stream and position are dynamic. Only the visit is static.
                hist = b.slot_id in (5, 9)
                streams = slot.shape[0] if b.slot_id < 6 else 1
                count = len(visits) if hist else slot.shape[-5]
                index = v if hist else visits[v][2]
                stride = slot.nbytes // (streams * count)
                ranges = tuple(ByteSpan(lo, lo + stride, read)
                               for lo in ((s * count + index) * stride for s in range(streams)))
            else:
                size = 128 if slot.name == "visits" else b.nbytes or slot.nbytes - b.byte_offset
                if b.slot_id == 6 and b is op.bindings[-1]:
                    if op.kernel_id == "ms_b1_router_gemv_top8_t8":
                        size = 4
                    elif op.kernel_id == "ms_b1_mix_up_norm_t256":
                        size = 4 * op.grid[1] * op.grid[2]
                ranges = (ByteSpan(0, size, b.access),)
                if b.slot_id == 6 and b.access is write and op.kernel_id.startswith("ms_b1_"):
                    # Pin both the counter and the handoff consumed in this dispatch.
                    ranges += (ByteSpan(0, size, read),)
            bindings.append(replace(b, spans=ranges))
        return replace(op, bindings=tuple(bindings))

    annotated = tuple(replace(e, ops=tuple(map(annotate, e.ops))) for e in epochs)
    if not schedule:
        return annotated
    result, moves = schedule_annotated_epochs(
        annotated, slots, kernels=kernels, rcb_slot=0, annotate_spans=False, eliminate_war=True)
    if moves:
        # Fixed views are shared across tapes. Keep their ABI if renaming is proposed.
        result, _ = schedule_annotated_epochs(
            annotated, slots, kernels=kernels, rcb_slot=0, annotate_spans=False, eliminate_war=False)
    return result.epochs


@dataclass(frozen=True)
class MSFusionConfig:
    """Stage-5 solo M5 Ultra (755a88ff, 24L Inkling-2-Mini 2K, 0 tok_mm, 0.0 score diff):
    - fuse_read_norm=True (default ON): -48 launches/barriers, B=16 27.4435 vs
      27.4979 ms (-0.20%), B=1 14.4314 vs 14.5703 ms (-0.95%).
    - nvfp4_mode="stock_f32" (default ON): nvfp4_mode="auto" won -2.99% at B=1
      (14.1348 vs 14.5703 ms, RegRW 76.83->2.07 GiB/s) yet regressed +0.93% vs
      rn_784_stk_f32 at B=16 (27.6998 vs 27.4435 ms), so keep opt-in.
    - fuse_mix / fuse_save_restore: Type-A KILL on M5 Ultra (B=16 +34.1%/+37.3%,
      B=1 +78.2% slower from losing column/plane parallelism).

    use_superpage_arena is reserved. The stock weight ABI binds separate
    panels and cannot address an interleaved per-expert slab.
    """

    fuse_read_norm: bool = True
    fuse_mix: bool = False
    fuse_save_restore: bool = False
    nvfp4_mode: str = "stock_f32"
    use_superpage_arena: bool = False

    def __post_init__(self):
        if self.nvfp4_mode != "auto" and self.nvfp4_mode not in VALID_UNPACK_MODES:
            raise ValueError(f"invalid NVFP4 unpack mode: {self.nvfp4_mode!r}")


_ATTN_FINISH = r"""
inline void fused_attn_finish(device Arena &a,constant Visit &z,device const bfloat *gain,
                              uint r,uint plane,uint tid,bool active,
                              threadgroup ReadTemp &t,threadgroup uint *peaks) {
    uint row=plane*16+r;
    threadgroup_barrier(mem_flags::mem_device);
    norm(a.raw+row*D,gain+(z.sliding ? 0 : plane)*D,a.features+row*D,t.sm,tid,
         active,z.i && !z.mix);
    threadgroup_barrier(mem_flags::mem_device);
    quant<D>(a.features+row*D,a.codes+row*D,a.sx+row,peaks,tid,active);
}
"""

_READ_NORM = r"""
kernel void ms_fused_attn_read_norm(LAYER,FP(query,3),BF(gain,4),GRID) {
    threadgroup ReadTemp t;
    threadgroup uint peaks[8];
    if(g.y<ctl.live) prepare<false>(a,z,query,g.y,g.x,tid,t);
    fused_attn_finish(a,z,gain,g.y,g.x,tid,g.y<ctl.live,t,peaks);
}
kernel void ms_fused_mlp_read_norm(LAYER,FP(query,3),BF(gain,4),GRID) {
    threadgroup ReadTemp t;
    if(g.y<ctl.live) prepare<true>(a,z,query,g.y,0,tid,t);
    threadgroup_barrier(mem_flags::mem_device);
    norm(a.raw+g.y*D,gain,a.features+g.y*D,t.sm,tid,g.y<ctl.live,!z.mix);
}
"""

_MIX = r"""
// Retain both BF16 rounding points and the original SIMD reduction order.
// prepare() uses total256 for the raw/message norms and writes a.pair.
inline void fused_mix(device Arena &a,constant Visit &z,device const bfloat *down,
                      device const bfloat *up,uint r,uint plane,uint p,uint tid) {
    LANES;
    uint row=plane*16+r;
    threadgroup_barrier(mem_flags::mem_device);
    for(uint col=warp;col<64;col+=8) {
        float dot_sum=0;
        for(uint j=lane*4;j<2*D;j+=128)
            dot_sum+=dot(load4(a.pair+row*2*D+j),load4(down+(p*64+col)*2*D+j));
        float value=simd_sum(dot_sum);
        if(!lane) a.low[row*64+col]=bfloat(value);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint k=(lane&15)*4;
    for(uint col=warp;col<D;col+=8) {
        float u=dot(load4(a.low+row*64+k),load4(up+((p*2+lane/16)*D+col)*64+k));
        float2 fg=tanh(simd_sum(lane<16 ? float2(u,0) : float2(0,u)));
        if(!lane) a.raw[row*D+col]=(1.f-fg.x)*a.raw[row*D+col]+fg.y*a.msg[((z.msg+p)*16+r)*D+col];
    }
}
kernel void ms_fused_mix_attn_read_norm(LAYER,FP(query,3),BF(gain,4),BF(down,5),BF(up,6),GRID) {
    threadgroup ReadTemp t;
    threadgroup uint peaks[8];
    if(g.y<ctl.live) {
        prepare<false>(a,z,query,g.y,g.x,tid,t);
        fused_mix(a,z,down,up,g.y,g.x,g.x,tid);
    }
    fused_attn_finish(a,z,gain,g.y,g.x,tid,g.y<ctl.live,t,peaks);
}
kernel void ms_fused_mix_mlp_read_norm(LAYER,FP(query,3),BF(gain,4),BF(down,5),BF(up,6),GRID) {
    threadgroup ReadTemp t;
    if(g.y<ctl.live) {
        prepare<true>(a,z,query,g.y,0,tid,t);
        fused_mix(a,z,down,up,g.y,0,3,tid);
    }
    threadgroup_barrier(mem_flags::mem_device);
    norm(a.raw+g.y*D,gain,a.features+g.y*D,t.sm,tid,g.y<ctl.live,!z.mix);
}
"""

_SAVE = r"""
kernel void ms_fused_save_attn_read_norm(LAYER,FP(query,3),BF(gain,4),GRID) {
    threadgroup ReadTemp t;
    threadgroup uint peaks[8];
    if(g.y<ctl.live) {
        if(!g.x) for(uint j=g.y*D+tid;j<(g.y+1)*D;j+=256) a.pre[j]=a.x[j];
        prepare<false>(a,z,query,g.y,g.x,tid,t);
    }
    fused_attn_finish(a,z,gain,g.y,g.x,tid,g.y<ctl.live,t,peaks);
}
inline void fused_restore(device Arena &a,uint r,uint tid) {
    for(uint j=r*D+tid;j<(r+1)*D;j+=256) a.x[j]=a.pre[j];
    threadgroup_barrier(mem_flags::mem_device);
}
"""

# Restore writes x before all three planes read it. A single group owns a row
# and runs the planes in sequence, avoiding a cross-threadgroup dependency.
_RESTORE_MIX = r"""
kernel void ms_fused_restore_attn_read_norm(LAYER,FP(query,3),BF(gain,4),BF(down,5),BF(up,6),GRID) {
    threadgroup ReadTemp t;
    threadgroup uint peaks[8];
    if(g.y<ctl.live) fused_restore(a,g.y,tid);
    for(uint plane=0;plane<3;plane++) {
        if(g.y<ctl.live) {
            prepare<false>(a,z,query,g.y,plane,tid,t);
            fused_mix(a,z,down,up,g.y,plane,plane,tid);
        }
        fused_attn_finish(a,z,gain,g.y,plane,tid,g.y<ctl.live,t,peaks);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

# With mix disabled, leave its column-parallel projections and subsequent
# normalization (including the inactive rows) in their stock dispatches.
_RESTORE_SPLIT = r"""
kernel void ms_fused_restore_attn_read_norm(LAYER,FP(query,3),GRID) {
    LIVE;
    threadgroup ReadTemp t;
    fused_restore(a,r,tid);
    for(uint plane=0;plane<3;plane++) {
        prepare<false>(a,z,query,r,plane,tid,t);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""


def _extra_source(fusion, profile_or_hw, order):
    src = ""
    if fusion.fuse_read_norm or fusion.fuse_mix or fusion.fuse_save_restore:
        src += _ATTN_FINISH
    if fusion.fuse_read_norm:
        src += _READ_NORM
    if fusion.fuse_mix:
        src += _MIX
    if fusion.fuse_save_restore:
        src += _SAVE + (_RESTORE_MIX if fusion.fuse_mix else _RESTORE_SPLIT)
    if fusion.nvfp4_mode != "stock_f32":
        src += ms_nvfp4_lazy_kernel_src(fusion.nvfp4_mode, profile_or_hw=profile_or_hw, order=order)
    return src


def _rewrite(ops, fusion):
    """Match read -> [mix_down -> mix_up ->] norm, with optional save/restore."""
    i = 0
    while i < len(ops):
        op = ops[i]
        i += 1
        if op.kernel_id in ("ms_nvfp4_gate", "ms_nvfp4_down") and fusion.nvfp4_mode != "stock_f32":
            yield replace(op, kernel_id=op.kernel_id+"_lazy", op_id=op.op_id+"_lazy")
            continue

        prefix = ""
        if fusion.fuse_save_restore and op.kernel_id in ("ms_save", "ms_restore"):
            prefix = op.kernel_id[3:] + "_"
            op = ops[i]
            i += 1
            if op.kernel_id != "ms_attn_read":
                raise ValueError("expected attention read after save/restore")
        if op.kernel_id not in ("ms_attn_read", "ms_mlp_read"):
            yield op
            continue
        mix = ops[i].kernel_id == "ms_mix_down"
        if not prefix and not (fusion.fuse_mix if mix else fusion.fuse_read_norm):
            yield op
            continue
        stage = "attn" if op.kernel_id == "ms_attn_read" else "mlp"
        norm_index = i + (2 if mix else 0)
        norm = ops[norm_index]
        if (norm.kernel_id != f"ms_{stage}_norm" or (mix and ops[i+1].kernel_id != "ms_mix_up")
                or (prefix and mix != (prefix == "restore_"))):
            raise ValueError("unexpected Inkling read/mix/norm sequence")
        bindings = op.bindings
        if not mix or fusion.fuse_mix:
            bindings += (replace(norm.bindings[3], arg_index=4),)
            if mix:
                prefix = prefix or "mix_"
                bindings += (replace(ops[i].bindings[3], arg_index=5),
                             replace(ops[i+1].bindings[3], arg_index=6))
            i = norm_index + 1
        entry = f"ms_fused_{prefix}{stage}_read_norm"
        grid = (1, 16, 1) if prefix == "restore_" else norm.grid
        yield replace(op, op_id=op.op_id.removesuffix(op.kernel_id)+entry,
                      kernel_id=entry, grid=grid, bindings=bindings)


def _fused_plan(plan, source, fusion):
    ops = []
    for epoch in plan.epochs:
        op, = epoch.ops
        ops.append(op)
    epochs, kernels = [], {}
    for index, op in enumerate(_rewrite(ops, fusion)):
        entry = op.kernel_id
        kernels[entry] = KernelArtifactRef(entry, entry, entry, source, False, op.threads)
        epochs.append(EpochStep(index, False, BarrierKind.NONE, (), (op,)))
    return build_execution_plan(plan.bucket_m, plan.slots, epochs, kernels.values(),
                                rcb_slot=plan.rcb_slot, out_slot=plan.out_slot, force_direct=True)


def build_inkling_ms_fused_plans(
    config: InklingMSConfig, *, max_ctx=4096, shared_prefix_cap=0, fusion=MSFusionConfig(),
    profile_or_hw=None, order: OrderPolicy = OrderPolicy.EXACT,
) -> dict[str, tuple[ExecutionPlan, ...]]:
    """Build and verify all direct tapes on CPU, retaining the stock control ABI."""
    if fusion.use_superpage_arena:
        raise NotImplementedError("the Metal 4 runner does not support superpage arena bindings")
    plans = build_inkling_ms_plans(config, max_ctx=max_ctx, shared_prefix_cap=shared_prefix_cap)
    extra = _extra_source(fusion, profile_or_hw, order)
    if extra:
        source = plans["inkling_ms_b1"][0].kernels[0].msl_source + extra
        for name, group in plans.items():
            if name.startswith("inkling_ms_b"):
                plans[name] = tuple(_fused_plan(plan, source, fusion) for plan in group)
    return plans


def summarize_plan_stats(plans) -> dict:
    """Count dispatches and actual pre-barriers, listing unique kernel IDs per bucket."""
    stats = {}
    for name, group in plans.items():
        epochs = [epoch for plan in group for epoch in plan.epochs]
        ids = [op.kernel_id for epoch in epochs for op in epoch.ops if isinstance(op, LaunchNode)]
        barriers = sum(epoch.pre_barrier is not BarrierKind.NONE for epoch in epochs)
        stats[name] = dict(dispatches=len(ids), barriers=barriers, kernel_ids=list(dict.fromkeys(ids)))
    return stats


class InklingFusedMSEngine:
    """Compiled fused program with stock episode-local allocation and verified teardown."""

    def __init__(self, weights: InklingMSWeights, *, max_ctx, shared_prefix_cap=0,
                 runner=None, fusion=MSFusionConfig(), profile_or_hw=None, order=OrderPolicy.EXACT):
        self.config = weights.config
        self.max_ctx = max_ctx
        self.shared_prefix_cap = shared_prefix_cap
        self.fusion = fusion
        self.runner = runner or Metal4Runner()
        plans = build_inkling_ms_fused_plans(self.config, max_ctx=max_ctx,
                                             shared_prefix_cap=shared_prefix_cap, fusion=fusion,
                                             profile_or_hw=profile_or_hw, order=order)
        self.compiled = self.runner.compile_buckets((), mode="direct_m4", named_plans=plans)
        self.slots = self.compiled.plans[0].slots
        self.rcb = make_rcb(pos=0, active_M=1, bucket_M=1, tokens=(0,),
                            max_ctx=max_ctx, flash_splits=16).pack()
        self.bindings = {}
        for slot in self.slots:
            if slot.storage is not StorageClass.WEIGHT_RO:
                self.bindings[slot.slot_id] = ("owned", "shared", None)
                continue
            x = _visit_table(self.config) if slot.name == "visits" else weights.tensors[slot.name]
            if isinstance(x, np.ndarray):
                buf = self.runner.ext.alloc_weight_buffer(slot.nbytes)
                with memoryview(buf) as dst:
                    dst[:] = memoryview(np.ascontiguousarray(x)).cast("B")
                buf.seal()
                x = buf
            if not hasattr(x, "__dlpack__"):
                x = ("weight_buf", x, None)
            self.bindings[slot.slot_id] = x

    def open_episode(self) -> InklingMultiStreamEpisode:
        return InklingMultiStreamEpisode(self)
