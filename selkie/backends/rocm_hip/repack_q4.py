"""Offline gfx942 MFMA Q4 record emitter and bounded NumPy transfer."""
from itertools import combinations

import numpy as np


def build_hip_repack_source():
    """Launch one thread per (record, row). Each thread owns eight words."""
    return r"""
template<bool INV>
__device__ void transfer(unsigned *codes, unsigned short *scale, unsigned short *bias,
                         unsigned *packed, int records, int g) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int rec = t / 16, row = t % 16;
    if (rec >= records) return;
    int group = ((rec / g)*16 + row)*g + rec % g;
    unsigned *q = codes + group*8, *p = packed + rec*144;
    unsigned words[8] = {};
    #pragma unroll
    for (int i=0; i<64; ++i) {
        int tile = i/16, lane = (i/4)%4, j = i%4;
        int src = i/8, a = 4*(i%8);
        int dst = 2*lane + tile/2, b = 16*(j%2) + 8*(tile%2) + 4*(j/2);
        if (INV) words[src] |= ((p[32*lane+2*row+tile/2] >> b) & 15u) << a;
        else words[dst] |= ((q[src] >> a) & 15u) << b;
    }
    #pragma unroll
    for (int i=0; i<8; ++i) {
        if (INV) q[i] = words[i];
        else p[32*(i/2)+2*row+i%2] = words[i];
    }
    if (INV) {
        scale[group] = p[128+row] & 65535u;
        bias[group] = p[128+row] >> 16;
    } else p[128+row] = scale[group] | (unsigned(bias[group]) << 16);
}
extern "C" __global__ void forward(unsigned *q, unsigned short *s, unsigned short *b,
                                    unsigned *p, int records, int g) {
    transfer<false>(q,s,b,p,records,g);
}
extern "C" __global__ void inverse(unsigned *q, unsigned short *s, unsigned short *b,
                                    unsigned *p, int records, int g) {
    transfer<true>(q,s,b,p,records,g);
}
"""


def repack_gfx942_mfma16(codes, scale=None, bias=None, *, inverse=False, chunk_records=256, out=None):
    """Transfer [N,K/8] words to [N/16,K/64,576] bytes or back.

    A flat inverse input needs a scale shape template. Supply out (e.g. a
    memmap) to stream directly to final storage with no resident second copy.
    """
    if type(chunk_records) is not int or chunk_records < 1:
        raise ValueError("expected a positive chunk_records")
    if inverse:
        packed = codes
        if packed.dtype != np.uint8 or not packed.flags.c_contiguous:
            raise ValueError("expected contiguous record bytes")
        if packed.ndim == 3 and packed.shape[2] == 576:
            n, g = packed.shape[0]*16, packed.shape[1]
        elif scale is not None:
            n, g = scale.shape
        else:
            raise ValueError("flat records require a scale template")
        if packed.size != n*g*36:
            raise ValueError("incorrect record size")
        if out is None:
            out = (np.empty((n, g*8), "u4"), np.empty((n, g), "f2"), np.empty((n, g), "f2"))
        codes, scale, bias = out
    else:
        n, g = scale.shape
        packed = np.empty((n//16, g, 576), "u1") if out is None else out
    if (min(n, g) < 1 or n % 16 or codes.dtype != np.uint32 or codes.shape != (n, g*8)
            or any(x.dtype != np.float16 or x.shape != (n, g) for x in (scale, bias))
            or packed.dtype != np.uint8 or packed.size != n*g*36
            or not all(x.flags.c_contiguous for x in (codes, scale, bias, packed))
            or any(np.shares_memory(packed, x) for x in (codes, scale, bias))
            or inverse and any(np.shares_memory(a, b) for a, b in combinations(out, 2))
            or not all(x.flags.writeable for x in (out if inverse else (packed,)))):
        raise ValueError("invalid MFMA16 Q4 buffers")
    records = packed.reshape(-1, 576)
    groups = codes.reshape(n, g, 8)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    # Per-record axes of the logical nibbles and their MFMA wire order.
    order = (0, 4, 1, 2, 6, 3, 5)
    reverse = tuple(np.argsort(order))
    for start in range(0, len(records), chunk_records):
        span = records[start:start + chunk_records]
        ids = np.arange(start, start + len(span))[:, None]
        idx = (ids // g * 16 + np.arange(16), ids % g)
        words = span[:, :512].view("u4").reshape(-1, 16, 8)
        pairs = span[:, 512:].view("f2").reshape(-1, 16, 2)
        source = words if inverse else groups[idx]
        digits = (source[..., None] >> shifts) & 15
        shape = (-1, 4, 16, 2, 2, 2, 2) if inverse else (-1, 16, 2, 2, 4, 2, 2)
        lane = digits.reshape(shape).transpose(reverse if inverse else order)
        result = np.bitwise_or.reduce(lane.reshape(-1, 16, 8, 8) << shifts, axis=-1)
        if inverse:
            groups[idx], scale[idx], bias[idx] = result, pairs[..., 0], pairs[..., 1]
        else:
            words[:], pairs[..., 0], pairs[..., 1] = result, scale[idx], bias[idx]
    return (codes, scale, bias) if inverse else packed
