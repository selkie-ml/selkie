"""Bucketed W8A8 head. Each shortlist position owns a column, including repeats."""
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from ...lower.algebraic_exposure import bf16_round_np, validate_shortlist_static
from ...lower.execution_plan import select_shortlist_bucket
from ...numeric import fwht128_sign
from ...numpy_ref import _cap, blocked_matmul, quantize_int8


@dataclass(frozen=True)
class ShortlistW8A8Descriptor:
    shortlist_len: int
    hidden_dim: int
    m_rows: int
    vocab_size: int
    tile_n: int = 64
    bucket_n: int = field(init=False)
    sentinel: ClassVar[int] = -1
    preserve_duplicates: ClassVar[bool] = True

    def __post_init__(self):
        for size in (self.hidden_dim, self.m_rows, self.vocab_size):
            if type(size) is not int or not 0 < size < 2**31:
                raise ValueError("Invalid shortlist matrix extent")
        if self.hidden_dim * 128**2 >= 2**31:
            raise ValueError("Possible int32 accumulator overflow")
        if type(self.tile_n) is not int or self.tile_n not in (32, 64):
            raise ValueError("Expected a 32 or 64 column tile")
        object.__setattr__(self, "bucket_n", select_shortlist_bucket(self.shortlist_len))

    @property
    def padding(self) -> int:
        return self.bucket_n - self.shortlist_len

    @property
    def cache_key(self) -> tuple[int, ...]:
        return self.bucket_n, self.hidden_dim, self.m_rows, self.vocab_size, self.tile_n


def pack_shortlist_ids(desc: ShortlistW8A8Descriptor, static: np.ndarray,
                       fifo: np.ndarray) -> np.ndarray:
    """Build the kernel's signed int32 ID buffer, validating before conversion."""
    validate_shortlist_static(static, desc.vocab_size)
    if (type(fifo) is not np.ndarray or fifo.ndim != 1 or fifo.dtype != np.int32
            or static.size + fifo.size != desc.shortlist_len):
        raise ValueError("Invalid shortlist IDs")
    ids = np.full(desc.bucket_n, desc.sentinel, np.int32)
    ids[:static.size] = static.astype(np.int32)
    valid = (fifo > 0) & (fifo <= desc.vocab_size)
    ids[static.size:desc.shortlist_len][valid] = fifo[valid] - 1
    return ids


def reference_shortlist_w8a8(
    desc: ShortlistW8A8Descriptor, hidden: np.ndarray, codes: np.ndarray, scales: np.ndarray,
    static: np.ndarray, fifo: np.ndarray, *, rot128: bool = False, softcap: float = 0.,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack zero-based static and one-based FIFO IDs and return the logical output."""
    if (hidden.shape != (desc.m_rows, desc.hidden_dim) or codes.dtype != np.int8
            or codes.shape != (desc.vocab_size, desc.hidden_dim)
            or scales.shape != (desc.vocab_size,)):
        raise ValueError("Invalid shortlist bindings")
    ids = pack_shortlist_ids(desc, static, fifo)
    valid = ids != desc.sentinel
    out = np.full((desc.m_rows, desc.bucket_n), -np.inf, np.float32)
    rows = ids[valid]
    if rows.size:
        x = fwht128_sign(bf16_round_np(hidden)) if rot128 else hidden
        q, sx = quantize_int8(x)
        dots = blocked_matmul(q, codes[rows].T).astype(np.float32)
        dots *= sx[:, None] * scales[rows]
        out[:, valid] = bf16_round_np(_cap(dots, softcap))
    return out[:, :desc.shortlist_len], ids[:desc.shortlist_len]


def emit_shortlist_w8a8_msl(desc: ShortlistW8A8Descriptor) -> str:
    """Dispatch (bucket_n, M) threads in (tile_n, 1) groups.

    Supply row-quantized activations (rotate before quantizing when requested)
    and signed int32 IDs from pack_shortlist_ids. Only the output has a padded
    row stride. Disable fast math to preserve the scale product and nonfinite values.
    """
    n, k, m, vocab, tile = desc.cache_key
    return f"""#include <metal_stdlib>
using namespace metal;
#define FP(n,k) device const float *n [[buffer(k)]]
kernel void shortlist_w8a8(
    device const char *x [[buffer(0)]], FP(sx,1),
    device const char *codes [[buffer(2)]], FP(sw,3),
    device const int *ids [[buffer(4)]],
    constant uint &shortlist_len [[buffer(5)]],
    constant float &softcap [[buffer(6)]],
    device float *out [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {{
    const uint col = pos.x, row = pos.y;
    if (row >= {m}u || col >= {n}u) return;
    int id = -1;
    if (col < shortlist_len) id = ids[col];
    const bool valid = id >= 0 && id < {vocab};
    threadgroup char tile_x[{tile}];
    int acc = 0;
    for (uint base = 0; base < {k}u; base += {tile}u) {{
        if (base + lane < {k}u) tile_x[lane] = x[ulong(row) * {k}u + base + lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {{
            for (uint j = 0; j < min({tile}u, {k}u - base); ++j)
                acc += int(tile_x[j]) * int(codes[ulong(id) * {k}u + base + j]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    float value = -INFINITY;
    if (valid) {{
        value = float(acc) * (sx[row] * sw[id]);
        if (softcap > 0.0f && isfinite(value)) value = softcap * tanh(value / softcap);
        uint bits = as_type<uint>(value);
        bits = isnan(value) ? 0x7fc00000u : (bits + 0x7fffu + ((bits >> 16) & 1u));
        value = as_type<float>(bits & 0xffff0000u);
    }}
    out[ulong(row) * {n}u + col] = value;
}}
#undef FP
"""
