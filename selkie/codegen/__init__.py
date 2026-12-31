"""Offline code generation for validated row programs."""

from .common import (
    BACKEND_TARGETS, EmittedBundle, EmittedKernel, SubgraphSchedule, TargetSpec,
    _target, schedule_program,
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


def emit_program(program, target):
    """Emit a complete translation unit, or a bundle for a sequence of targets."""
    if isinstance(target, (tuple, list)):
        return EmittedBundle(tuple(emit_program(program, t) for t in target))
    target = _target(target)
    emit = {"msl": emit_msl, "cuda": emit_cuda, "hip": emit_hip, "pallas": emit_pallas}
    return emit[target.backend](program, target)
