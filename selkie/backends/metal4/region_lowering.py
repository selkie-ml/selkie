"""Trace the authoritative registry into the final colored Metal bucket."""
from dataclasses import replace
from types import MappingProxyType

from ...contracts import require
from ...dsl import DeploymentOverlay
from ...ir import AccessMode
from ...lower.execution_ir import LaunchNode
from ...lower.region_lowering import CoverageReport, Dispatch, ExecutableResult, region_record, source_digest
from .compile_model import compile_model_metal4


class MetalAdapter:
    backend = "metal4_nax"

    def __init__(self, registry=None):
        self.registry = registry

    def realize(self, graph, profile, overlay):
        require(overlay == (graph.overlay or DeploymentOverlay()), "changed Metal overlay")
        width = graph.model.max_verify_m
        bucket = 1 if width == 1 else 4 if width <= 4 else 8
        kind = "target_ar" if bucket == 1 else "target_vacr"
        spans = {}

        def record(ctx, region, resolved, start, stop):
            if ctx.kind == kind or bucket == 1:
                names = tuple(f"{ctx.tape.ops[i][0]}_{i}" for i in range(start, stop))
                keys = tuple(entry.name for _, entry in resolved)
                spans[region.fused_id] = names, keys, resolved[0][0] != region

        native = compile_model_metal4(
            graph.model, graph.overlay, buckets=(bucket,), profile_or_hw=profile,
            ar_inplace=graph.ar_inplace, pack_state_slabs=graph.pack_state_slabs,
            registry=self.registry, fused_graph=graph, record_region=record)
        plan, = native.named_plans[kind]
        refs = {k.kernel_id: k for k in plan.kernels}
        weights = {w.name: w for pack in graph.model.weight_packs for w in pack.weights}
        owners = {op.op_id: e for e in plan.epochs for op in e.ops}
        artifacts, regions = {}, []
        for region in graph.ops:
            names, keys, fallback = spans[region.fused_id]
            epochs = []
            for e in dict.fromkeys(owners[n] for n in names):
                ops = tuple(op for op in e.ops if isinstance(op, LaunchNode) and op.op_id in names)
                if ops:
                    epochs.append(replace(e, ops=ops))
                for op in ops:
                    k = refs[op.kernel_id]
                    reads = tuple(plan.slots[b.slot_id].name for b in op.bindings if b.access is AccessMode.READ)
                    writes = tuple(plan.slots[b.slot_id].name for b in op.bindings if b.access is not AccessMode.READ)
                    artifacts[k.source_key] = Dispatch(k.entry_name, k.msl_source, reads, writes,
                                                       op.grid, op.threads, op.tg_mem_bytes, k)
            reason = "registry decomposition" if fallback else None
            if len(region.ops) > 1 and len(names) >= len(region.ops):
                reason = "no dispatch reduction or demonstrated body-time improvement"
            regions.append(region_record(region, profile, plan.slots, tuple(epochs), refs, keys,
                                         "decomposed" if reason else "native", reason,
                                         layout="metal4", weights=weights, artifacts=artifacts,
                                         max_len=graph.model.max_len,
                                         materialized=tuple(t.name for t in region.outputs)))
        return ExecutableResult(plan, tuple(regions), MappingProxyType(artifacts),
                                CoverageReport((), (), ()), source_digest(graph, overlay), native)
