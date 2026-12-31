"""Trace the authoritative registry into the final colored Metal bucket."""
from collections import defaultdict
from dataclasses import replace
from itertools import pairwise
from types import MappingProxyType

from ...contracts import require
from ...dsl import DeploymentOverlay
from ...ir import AccessMode
from ...lower.decode_work import decoder_operand_bytes
from ...lower.execution_ir import LaunchNode, StorageClass
from ...lower.region_lowering import CoverageReport, Dispatch, ExecutableResult, region_record, source_digest
from .compile_model import compile_model_metal4


def _binding_extents(graph, native, plan) -> dict[tuple[str, int], int]:
    """Recover logical views for pricing only. The tape retains its conservative effects."""
    launches = [op for e in plan.epochs for op in e.ops if isinstance(op, LaunchNode)]
    offsets = defaultdict(set)
    for op in launches:
        for b in op.bindings:
            slot = plan.slots[b.slot_id]
            if slot.storage is StorageClass.WEIGHT_RO:
                offsets[slot.name].add(b.byte_offset)

    views = {}
    slots = {slot.name: slot for slot in plan.slots}
    for pack in graph.weight_transforms:
        desc = native.weight_descs.get(pack.target_name)
        if pack.kind != "concat_axis0" or desc is None:
            continue
        for name in desc.slot_names:
            slot = slots[name]
            starts = sorted(offsets[name])
            # An incomplete set of source views cannot establish the boundaries.
            if not starts or len(starts) != len(pack.sources) or starts[0] != 0:
                continue
            for (lo, hi), source in zip(pairwise([*starts, slot.nbytes]), pack.sources, strict=True):
                if desc.layout == "dense":
                    rows = native.weight_descs[source].shape[0]
                    require((hi - lo) * desc.shape[0] == rows * slot.nbytes, "invalid Metal pack view")
                views[slot.slot_id, lo] = hi - lo

    states = {}
    for state in graph.model.state_slots:
        slot_id, offset, stride = native.logical_slot_map[state.name]
        if state.kind == "kv_linear" and stride == state.nbytes:
            states[slot_id, offset] = stride
    entries = {k.kernel_id: k.entry_name for k in plan.kernels}
    extents = {}
    for op in launches:
        for b in op.bindings:
            if b.nbytes or b.spans:
                continue
            slot = plan.slots[b.slot_id]
            key = b.slot_id, b.byte_offset
            if slot.storage is StorageClass.WEIGHT_RO:
                size = views.get(key, slot.nbytes - b.byte_offset)
            elif key in states and b.access is AccessMode.READ:
                size = states[key]
            elif key in states and entries[op.kernel_id] == "commit_kv_linear":
                # The slab base is shared by every member in this commit chunk.
                size = states[key] * op.grid[1]
            else:
                continue
            extents[op.op_id, b.arg_index] = size
    return extents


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
        binding_extents = _binding_extents(graph, native, plan)
        operand_bytes = decoder_operand_bytes(graph.model)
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
                                         operand_bytes=operand_bytes, binding_extents=binding_extents,
                                         max_len=graph.model.max_len,
                                         materialized=tuple(t.name for t in region.outputs)))
        return ExecutableResult(plan, tuple(regions), MappingProxyType(artifacts),
                                CoverageReport((), (), ()), source_digest(graph, overlay), native)
