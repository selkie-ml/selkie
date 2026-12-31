"""Host staging and fixed-shape TPU repacking for affine Q4 groups."""
from functools import cache

import numpy as np


MICRO_K = 64
TILE_N = 128
REPACK_MICRO_KERNEL_SIGNATURE = ("q4_g64", "tpu_8x128_panel", MICRO_K, TILE_N)
_BATCH = 256


def _checked_f16_bits(arr: np.ndarray, *, allow_lossy: bool = False) -> np.ndarray:
    """Preserve raw half bits, including signed zero and NaN payloads."""
    if arr.dtype == np.float16:
        return arr.view(np.uint16).astype(np.uint32)
    if arr.dtype != np.float32:
        raise ValueError("expected float16 or float32 metadata")
    with np.errstate(over="ignore", invalid="ignore"):
        narrowed = arr.astype(np.float16)
    if not allow_lossy and (not np.isfinite(arr).all() or not np.array_equal(
            narrowed.astype(np.float32).view(np.uint32), arr.view(np.uint32))):
        raise ValueError("lossy float32->float16 metadata narrowing rejected; "
                         "pass allow_lossy_meta=True or float16 inputs")
    return narrowed.view(np.uint16).astype(np.uint32)


def micro_tile_batch_shape(e: int, n: int, k: int) -> tuple[int, int, int]:
    """Logical code batch in expert, 128-column strip, K-group order."""
    if any(type(x) is not int or x <= 0 for x in (e, n, k)) or k % MICRO_K:
        raise ValueError("expected positive E, N and complete Q4 groups")
    return e * ((n + TILE_N - 1) // TILE_N) * (k // MICRO_K), 8, TILE_N


def _micro_inputs(words, scale, bias, allow_lossy):
    words, scale, bias = map(np.asarray, (words, scale, bias))
    if words.ndim != 3 or words.dtype != np.uint32:
        raise ValueError("expected uint32 words[E, N, K/8]")
    e, n, width = words.shape
    m, _, _ = micro_tile_batch_shape(e, n, width * 8)
    groups = width // 8
    if scale.shape != (e, n, groups) or bias.shape != scale.shape:
        raise ValueError("expected scale and bias per Q4 group")

    def tiles(a, rows):
        data = np.pad(a, ((0, 0), (0, -n % TILE_N), (0, 0)))
        strips = data.reshape(e, -1, TILE_N, groups, rows).transpose(0, 1, 3, 4, 2)
        return np.ascontiguousarray(strips.reshape(m, rows, TILE_N))

    def metadata(a):
        bits = _checked_f16_bits(a, allow_lossy=allow_lossy)
        return tiles(bits.astype(np.uint16), 1)[:, 0]

    return tiles(words, 8), metadata(scale), metadata(bias)


def pack_micro_tiles_q4(words, scale, bias, *, allow_lossy=False) -> tuple[np.ndarray, np.ndarray]:
    codes, lo, hi = _micro_inputs(words, scale, bias, allow_lossy)
    meta = lo.astype(np.uint32) | (hi.astype(np.uint32) << 16)
    return codes, meta[:, None, :]


def _transpose_nibbles(rows):
    """Exchange one bit of word and nibble indices per pass. Self-inverse."""
    for stride, mask in ((1, 0x0F0F0F0F), (2, 0x00FF00FF), (4, 0x0000FFFF)):
        shift = 4 * stride
        for i in range(8):
            if not i & stride:
                a, b = rows[i], rows[i + stride]
                swap = ((a >> shift) ^ b) & mask
                rows[i], rows[i + stride] = a ^ (swap << shift), b ^ swap
    return rows


def repack_micro_tiles_q4_numpy(code_tiles, meta_tiles) -> np.ndarray:
    if (code_tiles.ndim != 3 or code_tiles.shape[1:] != (8, TILE_N)
            or meta_tiles.shape != (len(code_tiles), 1, TILE_N)
            or code_tiles.dtype != np.uint32 or meta_tiles.dtype != np.uint32):
        raise ValueError("expected uint32 code[M,8,128] and metadata[M,1,128]")
    rows = _transpose_nibbles([code_tiles[:, i] for i in range(8)])
    return np.stack([*rows, meta_tiles[:, 0]], axis=1)


def _panel_shape(e, n, k, bn, bk, split):
    micro_tile_batch_shape(e, n, k)
    if any(type(x) is not int or x <= 0 or x % 128 for x in (bn, bk)):
        raise ValueError("panel sizes must be positive multiples of 128")
    if split and (n % 2 or n > bn):
        raise ValueError("fused gate/up halves must fit in one panel")
    rows = bk // 8 + bk // 64 + (-(bk // 64) % 8)
    return e, (n + bn - 1) // bn, (k + bk - 1) // bk, rows, bn


def _panel_views(panels, n, k, bk, split):
    """Pair logical N/K ranges with their physical code and metadata views."""
    e, nt, kt, _, bn = panels.shape
    width = n // 2 if split else bn
    for j in range(2 if split else nt):
        start = j * (bn // 2) if split else 0
        cols = slice(j * width, min(n, (j + 1) * width))
        count = cols.stop - cols.start
        for p in range(kt):
            groups = slice(p * (bk // 64), min(k // 64, (p + 1) * (bk // 64)))
            size = groups.stop - groups.start
            panel = panels[:, 0 if split else j, p, :, start:start + count]
            codes = panel[:, :size * 8].reshape(e, size, 8, count).transpose(0, 3, 1, 2)
            meta = panel[:, bk // 8:bk // 8 + size].swapaxes(1, 2)
            yield (slice(None), cols, groups), codes, meta


def _logical_view(tiles, e, k):
    strips = tiles.reshape(e, -1, k // MICRO_K, 9, TILE_N)
    return strips.transpose(0, 1, 4, 2, 3).reshape(e, -1, k // MICRO_K, 9)


def assemble_panels_from_micro_tiles(packed_tiles, *, e, n, k, bn, bk, split=False) -> np.ndarray:
    m, _, _ = micro_tile_batch_shape(e, n, k)
    if packed_tiles.shape != (m, 9, TILE_N) or packed_tiles.dtype != np.uint32:
        raise ValueError("expected packed uint32 tiles[M,9,128]")
    panels = np.zeros(_panel_shape(e, n, k, bn, bk, split), np.uint32)
    logical = _logical_view(packed_tiles, e, k)
    for idx, codes, meta in _panel_views(panels, n, k, bk, split):
        codes[...] = logical[idx][..., :8]
        meta[...] = logical[idx][..., 8]
    return panels


def repack_q4_tpu_numpy(words, scale, bias, *, bn=128, bk=128, split=False,
                        allow_lossy=False) -> np.ndarray:
    tiles = repack_micro_tiles_q4_numpy(*pack_micro_tiles_q4(words, scale, bias, allow_lossy=allow_lossy))
    e, n, width = words.shape
    return assemble_panels_from_micro_tiles(tiles, e=e, n=n, k=width*8, bn=bn, bk=bk, split=split)


def unpack_q4_tpu_numpy(panels, *, n, k, bn=128, bk=128, split=False):
    e = len(panels)
    if panels.dtype != np.uint32 or panels.shape != _panel_shape(e, n, k, bn, bk, split):
        raise ValueError("incorrect panel shape or dtype")
    words = np.empty((e, n, k // 64, 8), np.uint32)
    metadata = np.empty((e, n, k // 64), np.uint32)
    for idx, codes, meta in _panel_views(panels, n, k, bk, split):
        words[idx] = np.stack(_transpose_nibbles([codes[..., i] for i in range(8)]), axis=-1)
        metadata[idx] = meta
    return (words.reshape(e, n, k // 8), metadata.astype(np.uint16).view(np.float16),
            (metadata >> 16).astype(np.uint16).view(np.float16))


@cache
def _pallas_batch(interpret):
    """One cached callable per execution mode. No model dimensions enter tracing."""
    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
    except ImportError as exc:
        raise ImportError("TPU Q4 repacking requires JAX with Pallas") from exc

    # Sixteen metadata rows make a whole uint16 vector block on TPU.
    block = 16

    def kernel(codes, scale, bias, out):
        meta = scale[...].astype(jnp.uint32) | (bias[...].astype(jnp.uint32) << 16)
        for i in range(block):
            words = codes[i, :, :]
            rows = _transpose_nibbles([words[r:r+1, :] for r in range(8)])
            out[i, :, :] = jnp.concatenate([*rows, meta[i:i+1, :]], axis=0)

    half = pl.BlockSpec((block, TILE_N), lambda i: (i, 0))
    call = pl.pallas_call(
        kernel, grid=(_BATCH // block,), interpret=interpret,
        in_specs=(pl.BlockSpec((block, 8, TILE_N), lambda i: (i, 0, 0)), half, half),
        out_specs=pl.BlockSpec((block, 9, TILE_N), lambda i: (i, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((_BATCH, 9, TILE_N), jnp.uint32))
    return jax.jit(call)


def repack_q4_tpu_pallas(words, scale, bias, *, bn=128, bk=128, split=False,
                         allow_lossy=False, interpret=False) -> np.ndarray:
    """Stage and assemble on the host, padding the final launch to the same fixed batch."""
    launch = _pallas_batch(interpret)
    inputs = _micro_inputs(words, scale, bias, allow_lossy)
    e, n, width = words.shape
    tiles = np.empty((len(inputs[0]), 9, TILE_N), np.uint32)
    for start in range(0, len(tiles), _BATCH):
        count = min(_BATCH, len(tiles) - start)
        batch = [a[start:start + count] for a in inputs]
        if count < _BATCH:
            batch = [np.pad(a, [(0, _BATCH - count)] + [(0, 0)] * (a.ndim - 1)) for a in batch]
        tiles[start:start + count] = np.asarray(launch(*batch))[:count]
    return assemble_panels_from_micro_tiles(tiles, e=e, n=n, k=width*8, bn=bn, bk=bk, split=split)
