"""Apple SIMD-group Q4 uses the original row-major planes."""
import numpy as np

from selkie.lower.atom_repack import build_atom_spec, pack_atom
from selkie.weight_stream import check_alignment


APPLE_PAGE_BYTES = 16384


def is_page_aligned(arr, page_bytes=APPLE_PAGE_BYTES):
    return check_alignment(arr.ctypes.data, page_bytes)


def assert_not_col_panel64(codec="q4_g64", layout="apple_simdgroup_u4"):
    if codec != "q4_g64" or layout != "apple_simdgroup_u4":
        raise ValueError("Q4 requires apple_simdgroup_u4 and cannot use int8 col_panel64")


def _identity(codes, scale, bias):
    dtype = {np.dtype("uint16"): "bf16", np.dtype("float16"): "f16",
             np.dtype("float32"): "f32"}.get(scale.dtype)
    if (dtype is None or scale.ndim not in (2, 3) or bias.dtype != scale.dtype
            or codes.dtype not in (np.uint32, np.uint8)):
        raise ValueError("expected Q4 words and matching metadata")
    n, g = scale.shape[-2:]
    spec = build_atom_spec("apple_simdgroup_u4", n, 64*g, meta_dtype=dtype,
                           e=scale.shape[0] if scale.ndim == 3 else 1)
    packed = pack_atom(spec, (codes, scale, bias))
    if not all(np.shares_memory(x, y) for x, y in zip((codes, scale, bias), packed.values())):
        raise ValueError("Apple Q4 requires identity planes")
    return packed


def check_zero_copy_eligible(codes, scale, bias, *, page_bytes=APPLE_PAGE_BYTES):
    try:
        planes = _identity(codes, scale, bias)
        for name, plane in planes.items():
            if not is_page_aligned(plane, page_bytes):
                return False, f"{name} is not aligned to {page_bytes} bytes"
    except ValueError as exc:
        return False, str(exc)
    return True, "aligned identity planes"


def alias_apple_q4(codes, scale, bias, *, arena=None, require_page_aligned=False,
                   name="apple_simdgroup_u4", layout="apple_simdgroup_u4"):
    """Borrow typed views and optionally register the corresponding byte spans."""
    assert_not_col_panel64(layout=layout)
    planes = _identity(codes, scale, bias)
    if require_page_aligned and not all(is_page_aligned(v) for v in planes.values()):
        raise ValueError("Apple Q4 requires 16384-byte page alignment")
    if arena is not None:
        arena.alias_view(name, planes)
    return codes.view(), scale.view(), bias.view()
