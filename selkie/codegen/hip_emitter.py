"""HIP kernels with explicit wave geometry and padded local storage."""

from ..contracts import OrderPolicy
from .common import HIP_WAVE32, HIP_WAVE64, _target, emit_c


def emit_hip(program, target=None, *, wave_size=None, order_policy: OrderPolicy | None = None):
    """Select a wave size consistent with the device compilation target."""
    if target is None:
        target = HIP_WAVE32 if wave_size == 32 else HIP_WAVE64
    else:
        target = _target(target)
    if wave_size is not None and wave_size != target.wave_size:
        raise ValueError("inconsistent wave size")
    return emit_c(program, target, "hip", """#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <math.h>""", order_policy=order_policy)
