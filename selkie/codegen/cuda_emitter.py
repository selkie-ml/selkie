"""CUDA kernels with C linkage for driver module loading."""

from ..contracts import OrderPolicy
from .common import CUDA_SM90, emit_c


def emit_cuda(program, target=CUDA_SM90, *, order_policy: OrderPolicy | None = None):
    """Use the target architecture and disable fast math when building the module."""
    return emit_c(program, target, "cuda", """#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>""", order_policy=order_policy)
