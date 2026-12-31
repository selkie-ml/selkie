"""E4M3FN storage conversion. Preserve sign bits even under finite-math-only."""
import numpy as np

from selkie.numeric import swar_e4m3fn_pack as encode_e4m3fn
from selkie.numeric import swar_e4m3fn_unpack as decode_e4m3fn
from ..metal_common.runtime import _definition, metal_available


E4M3FN_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline half unpack_e4m3fn_half(uchar code) {
    uint mag = code & 127u, sign = (uint(code) & 128u) << 8;
    uint body = mag == 127u ? 0x7e00u :
                mag < 8u ? uint(as_type<ushort>(half(float(mag) / 512.f))) :
                (mag + 64u) << 7;
    return as_type<half>(ushort(sign | body));
}
inline float unpack_e4m3fn(uchar code) {
    uint mag = code & 127u, sign = (uint(code) & 128u) << 24;
    uint body = mag == 127u ? 0x7fc00000u :
                mag < 8u ? as_type<uint>(float(mag) / 512.f) :
                (mag + 960u) << 20;
    return as_type<float>(sign | body);
}
inline uchar pack_e4m3fn(float x) {
    uint bits = as_type<uint>(x);
    uint mag = bits & 0x7fffffffu, sign = (bits >> 24) & 128u;
    if (mag > 0x7f800000u) return uchar(sign | 127u);
    if (mag >= 0x43e00000u) return uchar(sign | 126u);
    if (mag < 0x3c800000u)
        return uchar(sign | uint(rint(as_type<float>(mag) * 512.f)));
    uint rounded = mag + 0x7ffffu + ((mag >> 20) & 1u);
    return uchar(sign | ((rounded >> 20) - 960u));
}
"""


def run_swar_e4m3fn_metal3(mx, codes_or_floats, *, encode=False, as_half=False):
    """Return bytes when encoding, otherwise FP32 or FP16 of the input shape."""
    if mx is np or not metal_available():
        if encode:
            return encode_e4m3fn(codes_or_floats)
        values = decode_e4m3fn(codes_or_floats)
        return values.astype(np.float16) if as_half else values
    fn = "pack_e4m3fn" if encode else "unpack_e4m3fn_half" if as_half else "unpack_e4m3fn"
    dest = mx.uint8 if encode else mx.float16 if as_half else mx.float32
    src = mx.array(codes_or_floats, dtype=mx.float32 if encode else mx.uint8)
    if not src.size:
        return src.astype(dest)
    body = f"uint i = thread_position_in_grid.x; dst[i] = {fn}(src[i]);"
    kernel = _definition(mx, "selkie_" + fn, E4M3FN_HEADER, body, ("src",), ("dst",))
    return kernel(inputs=[src], output_shapes=[src.shape], output_dtypes=[dest],
                  grid=(src.size, 1, 1), threadgroup=(min(256, src.size), 1, 1))[0]
