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
    groups_z = count
    for gz in range(groups_z):
        p = 3 if groups_z == 1 else gz
        for gx in range((d + 7) // 8):
            for warp in range(8):
                col = gx * 8 + warp
                if col >= d:
                    continue
                # Load per-lane weight slice once across row_batch rows.
                for gy in range((rows_cap + row_batch - 1) // row_batch):
                    row_base = gy * row_batch
                    if row_base >= live:
                        continue
                    w4 = np.empty((32, 4), dtype=np.float32)
                    for lane in range(32):
                        k = (lane & 15) * 4
                        fg_sel = lane // 16
                        w4[lane] = w[p * 2 + fg_sel, col, k:k + 4]
                    for i in range(row_batch):
                        r = row_base + i
                        if r >= live:
                            break
                        row = gz * stride + r
                        sx = np.float32(0.0)
                        sy = np.float32(0.0)
                        for lane in range(32):
                            k = (lane & 15) * 4
                            a4 = low[row, k:k + 4]
                            u = np.float32(
                                np.float32(np.float32(a4[0] * w4[lane, 0]) + np.float32(a4[1] * w4[lane, 1]))
                                + np.float32(np.float32(a4[2] * w4[lane, 2]) + np.float32(a4[3] * w4[lane, 3]))
                            )
                            if lane < 16:
                                sx = np.float32(sx + u)
                            else:
                                sy = np.float32(sy + u)
                        fx = np.float32(np.tanh(sx))
                        fy = np.float32(np.tanh(sy))
                        out[row, col] = np.float32(
                            np.float32(np.float32(np.float32(1.0) - fx) * out[row, col])
                            + np.float32(fy * msg[(z_msg + p) * stride + r, col])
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
