"""Shared Metal tape translation and episode teardown."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from struct import Struct

from ...contracts import require
from ...lower.execution_plan import BarrierKind, FillNode, LaunchNode


INDIRECT_GRID = Struct("<3I")


@dataclass(frozen=True)
class IndirectGridRef:
    slot_id: int
    byte_offset: int
    producer_op_id: str

    def __post_init__(self):
        require(type(self.slot_id) is int and self.slot_id >= 0
                and type(self.byte_offset) is int and self.byte_offset >= 0 and not self.byte_offset % 4
                and isinstance(self.producer_op_id, str) and bool(self.producer_op_id),
                "invalid indirect grid reference")

    @classmethod
    def normalize(cls, ref):
        if isinstance(ref, dict):
            return cls(**ref)
        return cls(ref.slot_id, ref.byte_offset, ref.producer_op_id)

    def validate(self, op, plan, slots):
        """Check the portable write extent before serialization drops span metadata."""
        i, end = self.slot_id, self.byte_offset + INDIRECT_GRID.size
        require(not op.dispatch_threads and i not in (plan.rcb_slot, plan.out_slot)
                and i < len(slots) and slots[i]["storage"] and slots[i].get("align", 128) >= 4
                and end <= slots[i]["nbytes"], "invalid indirect threadgroup storage")
        producer = None
        for span in plan.segments:
            for epoch in plan.epochs[span.start_epoch:span.end_epoch]:
                if any(node.op_id == op.op_id for node in epoch.ops):
                    require(span.kind == "direct" and epoch.pre_barrier == BarrierKind.DEVICE_RAW
                            and producer == self.producer_op_id, "missing direct grid producer or DEVICE_RAW")
                    return
                for node in epoch.ops:
                    if not isinstance(node, LaunchNode):
                        if getattr(node, "dst_slot", getattr(node, "slot_id", None)) == i:
                            producer = None
                        continue
                    for b in node.bindings:
                        if b.slot_id != i or b.access.value == "read":
                            continue
                        count = b.nbytes or slots[i]["nbytes"] - b.byte_offset
                        valid = (span.kind == "direct" and b.access.value == "write"
                                 and b.byte_offset <= self.byte_offset and end <= b.byte_offset + count)
                        if b.spans:
                            valid &= any(s.access.value == "write" and b.byte_offset+s.lo <= self.byte_offset
                                         and end <= b.byte_offset+s.hi for s in b.spans)
                        producer = node.op_id if valid else None
        raise ValueError("missing indirect consumer")


def _validate_wipe(receipt, mutable_bytes):
    """Never publish a positive receipt without accounting for all mutable slots."""
    if not (receipt.verified_zero is True and receipt.residency_detached is True
            and receipt.quarantine_triggered is False
            and type(receipt.verify_zero_status) is int and receipt.verify_zero_status == 0
            and type(receipt.allocation_count) is int and receipt.allocation_count == 0
            and type(receipt.wiped_bytes) is int and receipt.wiped_bytes >= mutable_bytes):
        raise RuntimeError("Metal episode cleanup failed: invalid teardown receipt")
    return receipt


@contextmanager
def _managed_episode(runner, guard_state, open_args, wrapper, metadata, close_native):
    """Keep claims until a verified close, even if allocating the wrapper fails."""
    ext = runner.ext
    session = None
    capsule = ext.open_episode(*open_args)
    try:
        del open_args
        session = wrapper(ext, capsule, metadata)
        yield session
    finally:
        try:
            if session is None:
                close_native(ext, capsule, metadata)
            else:
                runner.close_episode(session)
        except BaseException:
            if guard_state is not None:
                guard_state["pin"] = True
            raise


def _op_spec(op, threads, plan, slots):
    # A whole-slab clear or release covers the shared allocation, even in
    # buckets that only need the first generation. Keep partial resets local.
    if (isinstance(op, FillNode) and op.slot_id == plan.ltw_slab_slot and op.value == 0
            and op.offset == 0 and op.nbytes == plan.slots[op.slot_id].nbytes):
        op = replace(op, nbytes=slots[op.slot_id]["nbytes"])
    if not isinstance(op, LaunchNode):
        # The portable window is resolved before encoding. Native blits take
        # only the final byte ranges and retain their original dictionary ABI.
        fields = asdict(op)
        fields.pop("work_window")
        return dict(kind="fill" if isinstance(op, FillNode) else "copy", **fields)
    require(threads.setdefault(op.kernel_id, op.threads) == op.threads,
            f"inconsistent Metal threadgroup for {op.kernel_id}")
    spec = dict(kind="launch", op_id=op.op_id, kernel_id=op.kernel_id,
                grid=op.grid, threads=op.threads, tg_mem_bytes=op.tg_mem_bytes,
                tg_mem_index=op.tg_mem_index, uses_rcb=op.uses_rcb,
                dispatch_threads=op.dispatch_threads, grid_policy=op.grid_policy.value,
                bindings=[dict(arg_index=b.arg_index, slot_id=b.slot_id,
                               byte_offset=b.byte_offset, access=b.access.value)
                          for b in op.bindings])
    ref = getattr(op, "indirect_grid", None)
    if ref is None:
        ref = getattr(op, "indirect_grid_ref", None)
    if ref is not None:
        grid = IndirectGridRef.normalize(ref)
        grid.validate(op, plan, slots)
        spec.update(grid_policy="indirect_threadgroups", indirect_grid=asdict(grid))
    return spec
