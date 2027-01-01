"""Offline code generation for validated row programs."""

from ..contracts import OrderPolicy
from .common import (
    BACKEND_TARGETS, EmittedBundle, EmittedKernel, SubgraphSchedule, TargetSpec,
    _check_order_policy, _target, _with_order_policy, schedule_program,
)
from .cuda_emitter import emit_cuda
from .hip_emitter import emit_hip
from .msl_emitter import emit_msl
from .pallas_emitter import emit_pallas

__all__ = (
    "TargetSpec", "EmittedKernel", "EmittedBundle", "SubgraphSchedule",
    "schedule_program", "emit_program", "emit_msl", "emit_cuda", "emit_hip",
    "emit_pallas", "BACKEND_TARGETS",
)


def emit_program(program, target, *, order_policy: OrderPolicy | None = None):
    """Emit a complete translation unit, or a bundle for a sequence of targets."""
    _check_order_policy(order_policy)
    if isinstance(target, (tuple, list)):
        return EmittedBundle(tuple(emit_program(program, t, order_policy=order_policy) for t in target))
    target = _target(target)
    if target.backend == "pallas":
        if order_policy is OrderPolicy.EXACT:
            raise ValueError("OrderPolicy.EXACT is not supported for Pallas")
        return _with_order_policy(emit_pallas(program, target), order_policy)
    emit = {"msl": emit_msl, "cuda": emit_cuda, "hip": emit_hip}
    return emit[target.backend](program, target, order_policy=order_policy)
