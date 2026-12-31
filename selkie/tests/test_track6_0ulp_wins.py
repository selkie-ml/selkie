"""CPU contracts and 0-ULP bit-exact equivalence tests for Track 6 row-batched ms_mix_up."""
from __future__ import annotations

import numpy as np
import pytest

def _bf16_round_f32(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) & np.uint32(0xFFFF0000)).view(np.float32)


def _sim_mix_up(raw, msg, low, w, *, live, rows_cap, count, stride, row_batch, z_msg=0):
    """Exact lane/warp FP32 simulation of ms_mix_up for any row_batch."""
    d = raw.shape[-1]
    out = raw.copy()
    for gz in range(count):
        p = 3 if count == 1 else gz
        # Each half-warp reads the same 16 groups of four inputs, with
        # separate weights for the two gates. Batch only independent products.
        weights = w[2 * p:2 * p + 2].reshape(2, d, 16, 4)
        for base in range(0, rows_cap, row_batch):
            if base >= live:
                break
            n = min(row_batch, live - base)
            start = gz * stride + base
            inputs = low[start:start + n].reshape(n, 1, 1, 16, 4)
            products = inputs * weights
            lanes = ((products[..., 0] + products[..., 1])
                     + (products[..., 2] + products[..., 3]))
            # Preserve the FP32 left fold from +0, including signed zero.
            sums = np.zeros((n, 2, d), dtype=np.float32)
            for lane in range(16):
                sums += lanes[..., lane]
            for i in range(n):
                row = start + i
                for gx in range((d + 7) // 8):
                    for warp in range(8):
                        col = gx * 8 + warp
                        if col >= d:
                            continue
                        fx = np.float32(np.tanh(sums[i, 0, col]))
                        fy = np.float32(np.tanh(sums[i, 1, col]))
                        out[row, col] = np.float32(
                            np.float32(np.float32(np.float32(1.0) - fx) * out[row, col])
                            + np.float32(fy * msg[(z_msg + p) * stride + base + i, col])
                        )
    return out

@pytest.mark.parametrize("row_batch", [2, 4, 8, 16])
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("live", [1, 3, 4, 5, 7, 15, 16, 33, 64])
def test_mix_up_row_batch_0ulp_bit_exact(row_batch, count, live):
    rng = np.random.default_rng(17 + row_batch * 31 + count * 7 + live)
    d, stride = 16, 64
    raw = rng.standard_normal((count * stride, d), dtype=np.float32)
    msg = rng.standard_normal((4 * stride, d), dtype=np.float32)
    low = _bf16_round_f32(rng.standard_normal((count * stride, 64), dtype=np.float32))
    w = _bf16_round_f32(rng.standard_normal((8, d, 64), dtype=np.float32))
    # Inject signed zero and extreme magnitude to verify exact bit preservation.
    raw[0, 0] = np.float32(-0.0)
    raw[min(live - 1, stride - 1), 1] = np.float32(1e12)

    ref = _sim_mix_up(raw, msg, low, w, live=live, rows_cap=64, count=count, stride=stride, row_batch=1)
    cand = _sim_mix_up(raw, msg, low, w, live=live, rows_cap=64, count=count, stride=stride, row_batch=row_batch)
    assert np.array_equal(ref.view(np.uint32), cand.view(np.uint32))
    # Inactive tail rows remain untouched bit-for-bit.
    for gz in range(count):
        if live < stride:
            assert np.array_equal(
                cand[gz * stride + live:(gz + 1) * stride].view(np.uint32),
                raw[gz * stride + live:(gz + 1) * stride].view(np.uint32),
            )
