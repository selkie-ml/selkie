"""Shared Metal tape translation and episode teardown."""
from contextlib import contextmanager
from dataclasses import asdict, replace

from ...contracts import require
from ...lower.execution_plan import FillNode, LaunchNode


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
    return dict(kind="launch", op_id=op.op_id, kernel_id=op.kernel_id,
                grid=op.grid, threads=op.threads, tg_mem_bytes=op.tg_mem_bytes,
                tg_mem_index=op.tg_mem_index, uses_rcb=op.uses_rcb,
                dispatch_threads=op.dispatch_threads, grid_policy=op.grid_policy.value,
                bindings=[dict(arg_index=b.arg_index, slot_id=b.slot_id,
                               byte_offset=b.byte_offset, access=b.access.value)
                          for b in op.bindings])
