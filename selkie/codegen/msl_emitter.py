"""Metal row kernels with uniform threadgroup barriers."""

from ..contracts import OrderPolicy
from .common import MSL_4_1, emit_c


def emit_msl(program, target=MSL_4_1, *, order_policy: OrderPolicy | None = None):
    """Compile the returned source in safe math mode at language version 4.1."""
    return emit_c(program, target, "msl", """// MTLLanguageVersion4_1 MTLMathModeSafe
#include <metal_stdlib>
using namespace metal;""", order_policy=order_policy)
