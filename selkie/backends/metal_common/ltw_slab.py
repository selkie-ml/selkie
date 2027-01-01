"""Round-private Metal last-tile-wins counters."""
import numpy as np

from selkie.contracts import require
from .runtime import _definition, metal_available

LTW_SLAB_WORDS = 393217  # 12,288 disjoint 128-byte counter slots plus one word
LTW_STRIDE = 32


def clear_ltw_slab(mx, pos_arr, words=LTW_SLAB_WORDS, *, available=metal_available, definition=_definition):
    """Create a private round temporary. Give each launch disjoint counter slots.

    The kernel does not track writes via inputs. Pass a live position to the clear
    inside the compiled graph and never retain or recycle a slab across rounds.
    """
    require(type(words) is int and 8192 <= words <= (1 << 31) - 1, "invalid slab size")
    metal = mx is not None and mx is not np and available()
    if metal or pos_arr is not None:
        if isinstance(pos_arr, np.ndarray):
            integer = pos_arr.dtype.kind in "iu"
        else:
            array_type = getattr(mx, "array", None)
            integer = (isinstance(array_type, type) and isinstance(pos_arr, array_type)
                       and mx.issubdtype(pos_arr.dtype, mx.integer))
        require(integer and pos_arr.size == 1, "pos_arr must be a one-element integer array")
    if not metal:
        return np.zeros((words,), dtype=np.uint32)
    if pos_arr.shape != (1,):
        pos_arr = pos_arr.reshape((1,))
    if isinstance(pos_arr, np.ndarray):
        pos_arr = mx.array(pos_arr)
    source = """
    uint i = (thread_position_in_grid.x + uint(pos_arr[0]) % Words) % Words;
    slab[i] = 0u;
    """
    fn = definition(mx, "w18_forge_clear_ltw_slab", "", source, ("pos_arr",), ("slab",))
    return fn(inputs=[pos_arr], template=[("Words", words)], grid=(words, 1, 1), threadgroup=(256, 1, 1),
              output_shapes=[(words,)], output_dtypes=[mx.uint32])[0]
