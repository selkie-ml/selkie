"""Grouped-query FlashAttention with one ordered KV traversal per output."""
from typing import NamedTuple

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from .primitives import _tile_bytes, swar_e4m3fn_decode_jax, tile_size


def _unpack_measurement(input_bytes, dev_ms, gbs):
    # Same element count in each reduction, so compare time, not byte rates.
    return dict(input_bytes=input_bytes, dev_ms=dev_ms, gbs=gbs,
                speedup_vs_e4m3fn=.6526754 / dev_ms,
                speedup_vs_bf16=.6896196000000001 / dev_ms,
                source="pass8_run2_fp8_attn.json")


TRILLIUM_V6E_KV_UNPACK_LAW = {
    "bfloat16": _unpack_measurement(1 << 30, .6896196000000001, 1557.0059551671673),
    "float8_e4m3fn": _unpack_measurement(1 << 29, .6526754, 822.5695529508237),
    "float8_e5m2": _unpack_measurement(1 << 29, .3554716, 1510.306061018658),
    "int8": _unpack_measurement(1 << 29, .36255180000000004, 1480.81160264547),
}
DEFAULT_FAST_KV_DTYPE = "int8"
INT4_KV_DTYPE = "int4_g64"
FAST_KV_DTYPES = (jnp.int8, jnp.float8_e5m2, jnp.float8_e4m3fn, jnp.uint8)
_DTYPES = {t.__name__: t for t in (*FAST_KV_DTYPES, jnp.bfloat16)}
_DTYPES.update(bf16=jnp.bfloat16, e4m3fn=jnp.float8_e4m3fn, e5m2=jnp.float8_e5m2)


class PackedInt4KvCache(NamedTuple):
    """Layer-major KV. Word i stores tokens 8*i through 8*i+7, low nibble first."""

    codes: jax.Array   # uint32 [L,2,B,KV,S/8,D]
    scales: jax.Array  # BF16 [L,2,B,KV,D/64,8,S/8]


_H64 = tuple(tuple(-.125 if (i & j).bit_count() % 2 else .125 for j in range(64))
             for i in range(64))


def kv_fwht_b64_jax(x):
    """Apply the symmetric, orthonormal Walsh-Hadamard matrix per 64 channels."""
    if not x.ndim or not x.size or x.shape[-1] % 64 or not jnp.issubdtype(x.dtype, jnp.floating):
        raise ValueError("expected a nonempty floating array with a multiple of 64 channels")
    rows = x.astype(jnp.float32).reshape(-1, 64)
    return jnp.matmul(rows, jnp.asarray(_H64, jnp.float32), precision=lax.Precision.HIGHEST).reshape(x.shape)


def _int4_components(x, fwht_b64):
    x = kv_fwht_b64_jax(x) if fwht_b64 else x.astype(jnp.float32)
    groups = x.reshape(*x.shape[:-1], -1, 64)
    peak = jnp.abs(groups).max(-1)
    # The absolute peak is nonnegative. Division preserves zero, NaN and infinity.
    scale = (peak / 15.).astype(jnp.bfloat16)
    unit = scale.astype(jnp.float32)
    safe = jnp.where(unit > 0, unit, 1.)
    q = jnp.clip(jnp.floor(groups / (2. * safe[..., None])), -8., 7.).astype(jnp.int32)
    return (q.reshape(x.shape) & 15).astype(jnp.uint32), scale


def quantize_kv_int4_g64(x, *, fwht_b64=False) -> PackedInt4KvCache:
    """Pack [L,2,B,KV,S,D] along time, preserving the full HBM lane dimension."""
    if (x.ndim != 6 or x.shape[1] != 2 or min(x.shape) < 1
            or x.shape[-2] % 8 or x.shape[-1] % 64):
        raise ValueError("expected [L,2,B,KV,S,D] with S divisible by 8 and D divisible by 64")
    *prefix, s, d = x.shape
    q, scale = _int4_components(x.reshape(*prefix, s//8, 8, d), fwht_b64)
    shifts = 4 * jnp.arange(8, dtype=jnp.uint32)[:, None]
    codes = (q << shifts).sum(-2, dtype=jnp.uint32)
    return PackedInt4KvCache(codes, scale.swapaxes(-3, -1))


def _validate_int4_cache(cache):
    codes, scales = cache
    if (codes.ndim != 6 or codes.shape[1] != 2 or min(codes.shape) < 1 or codes.shape[-1] % 64
            or codes.dtype != jnp.uint32 or scales.dtype != jnp.bfloat16
            or scales.shape != (*codes.shape[:-2], codes.shape[-1]//64, 8, codes.shape[-2])):
        raise ValueError("invalid int4_g64 code or scale geometry or dtype")


def _int4_level(w, k):
    # Arithmetic right shift sign-extends the nibble and leaves room for the odd bit.
    return ((w if k == 7 else w << (28 - 4*k)) >> 27) | 1


def dequantize_kv_int4_g64(cache, *, fwht_b64=False):
    """Restore a packed bank in chronological order and the original FP32 basis."""
    _validate_int4_cache(cache)
    codes, scales = cache
    *prefix, s8, d = codes.shape
    w = codes.astype(jnp.int32)
    levels = jnp.stack([_int4_level(w, k).astype(jnp.int8) for k in range(8)], axis=-2)
    groups = levels.reshape(*prefix, s8, 8, d//64, 64)
    x = (groups * scales.swapaxes(-3, -1)[..., None].astype(jnp.float32)).reshape(*prefix, 8*s8, d)
    return kv_fwht_b64_jax(x) if fwht_b64 else x


def encode_kv_int4_g64_token(pair, *, fwht_b64=False):
    """Return unshifted uint32 nibbles and BF16 scales for one [2,B,KV,D] token."""
    if pair.ndim != 4 or pair.shape[0] != 2 or min(pair.shape) < 1 or pair.shape[-1] % 64:
        raise ValueError("expected [2,B,KV,D] with D divisible by 64")
    return _int4_components(pair, fwht_b64)


def _as_int32_scalar(val, name):
    if isinstance(val, bool):
        raise ValueError(f"{name} must be an integer scalar")
    arr = jnp.asarray(val)
    if arr.ndim != 0 or not jnp.issubdtype(arr.dtype, jnp.integer):
        raise ValueError(f"{name} must be an integer scalar")
    return arr.astype(jnp.int32)


def append_kv_int4_g64(cache, layer, pos, pair, *, fwht_b64=False) -> PackedInt4KvCache:
    """Update one token's codes and scales. Out-of-bounds dynamic indices do nothing."""
    _validate_int4_cache(cache)
    codes, scales = cache
    if (pair.shape != (*codes.shape[1:4], codes.shape[-1])
            or type(layer) is int and not 0 <= layer < len(codes)
            or type(pos) is int and not 0 <= pos < codes.shape[-2]*8):
        raise ValueError("invalid int4_g64 token shape, layer or position")
    layer_i = _as_int32_scalar(layer, "layer")
    pos_i = _as_int32_scalar(pos, "pos")
    q, scale = encode_kv_int4_g64_token(pair, fwht_b64=fwht_b64)
    layers, _, b, h, s8, d = codes.shape
    z = jnp.int32(0)
    in_bounds = (pos_i >= 0) & (pos_i < s8*8) & (layer_i >= 0) & (layer_i < layers)
    safe_l = jnp.clip(layer_i, 0, layers-1)
    safe_p = jnp.clip(pos_i, 0, s8*8-1)
    word, lane = safe_p >> 3, safe_p & 7
    shift = jnp.asarray(4 * lane, jnp.uint32)

    # Preserve the TPU (8,128) tiles. A single-word slice can make XLA
    # transpose the head and sequence dimensions of the entire bank.
    win_c = 8 if s8 % 8 == 0 else 1
    w_base = (word // win_c) * win_c
    w_off = word - w_base
    st_c = (safe_l, z, z, z, w_base, z)
    old = lax.dynamic_slice(codes, st_c, (1, 2, b, h, win_c, d))
    token = q[None, ..., None, :]
    new = (old & ~(jnp.uint32(15) << shift)) | (token << shift)
    row_mask = (jnp.arange(win_c, dtype=jnp.int32) == w_off) & in_bounds
    codes = lax.dynamic_update_slice(codes, jnp.where(row_mask[:, None], new, old), st_c)

    win_s = 128 if s8 % 128 == 0 else 1
    s_base = (word // win_s) * win_s
    s_off = word - s_base
    st_s = (safe_l, z, z, z, z, z, s_base)
    old_scales = lax.dynamic_slice(scales, st_s, (1, 2, b, h, d//64, 8, win_s))
    scale_mask = ((jnp.arange(8, dtype=jnp.int32)[:, None] == lane)
                  & (jnp.arange(win_s, dtype=jnp.int32)[None, :] == s_off) & in_bounds)
    updated = jnp.where(scale_mask, scale[None, ..., None, None], old_scales)
    scales = lax.dynamic_update_slice(scales, updated, st_s)
    return PackedInt4KvCache(codes, scales)


def resolve_kv_dtype(spec):
    """Resolve a cache format without allocating a device array."""
    if isinstance(spec, str):
        if spec in _DTYPES:
            return _DTYPES[spec]
    elif spec in (*FAST_KV_DTYPES, jnp.bfloat16):
        return jnp.dtype(spec).type
    raise ValueError(f"unsupported KV dtype {spec!r}")


def kv_dtype_max(dtype):
    dtype = resolve_kv_dtype(dtype)
    if dtype == jnp.bfloat16:
        raise ValueError("expected a one-byte KV dtype")
    return 127. if dtype == jnp.int8 else 57344. if dtype == jnp.float8_e5m2 else 448.


def probability_gain(dtype):
    """E5M2 and BF16 already cover the softmax range without rescaling."""
    if dtype == jnp.int8:
        return 127.
    return 448. if dtype == jnp.float8_e4m3fn else 1.


def _block_width(scale, shape, block_size):
    b, h, s, _ = shape
    if scale.ndim != 4 or scale.shape[:2] != (b, h) or not scale.shape[2] or scale.shape[3] != 1:
        raise ValueError("expected scales [B,KV,blocks,1]")
    blocks = scale.shape[2]
    if block_size is None:
        if s % blocks:
            raise ValueError("provide block_size for a partial final block")
        block_size = s // blocks
    if type(block_size) is not int or block_size <= 0 or (s+block_size-1)//block_size != blocks:
        raise ValueError("incompatible cache scale block_size")
    return block_size


def encode_kv(x, scale, dtype=jnp.float8_e4m3fn, *, as_bytes=False):
    """Saturate before conversion. Only E4M3FN has a portable byte carrier."""
    dtype = resolve_kv_dtype(dtype)
    if dtype == jnp.uint8:
        dtype, as_bytes = jnp.float8_e4m3fn, True
    if as_bytes and dtype != jnp.float8_e4m3fn:
        raise ValueError("as_bytes requires E4M3FN")
    limit = kv_dtype_max(dtype)
    scaled = jnp.clip(x.astype(jnp.float32) / scale, -limit, limit)
    if dtype == jnp.int8:
        return jnp.rint(jnp.where(jnp.isnan(scaled), 0., scaled)).astype(dtype)
    codes = scaled.astype(dtype)
    return lax.bitcast_convert_type(codes, jnp.uint8) if as_bytes else codes


def encode_fp8(x, scale, *, as_bytes=False):
    return encode_kv(x, scale, as_bytes=as_bytes)


def quantize_query(query, dtype):
    """Encode scaled query rows for a native low-precision contraction."""
    unit = jnp.maximum(jnp.abs(query).max(-1, keepdims=True), 1.e-12) / kv_dtype_max(dtype)
    return encode_kv(query, unit, dtype), unit


def quantize_kv(x, *, dtype=jnp.float8_e4m3fn, block_size=None, scale=None, as_bytes=False):
    """Quantize one [B,KV,S,D] plane and return codes and [B,KV,blocks,1] scales."""
    b, h, s, d = x.shape
    if scale is None:
        width = s if block_size is None else block_size
        if type(width) is not int or width <= 0:
            raise ValueError("invalid block_size")
        padded = jnp.pad(x, ((0, 0), (0, 0), (0, -s % width), (0, 0)))
        peak = jnp.max(jnp.abs(padded.reshape(b, h, -1, width, d)), axis=(-2, -1))
        scale = jnp.where(peak > 0, peak.astype(jnp.float32) / kv_dtype_max(dtype), 1.)[..., None]
    scale = jnp.asarray(scale, jnp.float32)
    width = _block_width(scale, x.shape, block_size)
    factors = scale if width >= s else jnp.repeat(scale, width, axis=2)[:, :, :s]
    return encode_kv(x, factors, dtype, as_bytes=as_bytes), scale


def quantize_fp8_kv(x, *, block_size=None, scale=None, as_bytes=False):
    return quantize_kv(x, block_size=block_size, scale=scale, as_bytes=as_bytes)


def dequantize_kv(x, scale, *, block_size=None):
    """Expand one cache plane to FP32. Only uint8 contains E4M3FN bits."""
    width = _block_width(scale, x.shape, block_size)
    factors = scale if width >= x.shape[2] else jnp.repeat(scale, width, axis=2)[:, :, :x.shape[2]]
    raw = swar_e4m3fn_decode_jax(x) if x.dtype == jnp.uint8 else x.astype(jnp.float32)
    return raw * factors


def dequantize_fp8_kv(x, scale, *, block_size=None):
    return dequantize_kv(x, scale, block_size=block_size)


def _reset(maximum, mass, numerator):
    maximum[...] = jnp.full(maximum.shape, -jnp.inf, jnp.float32)
    mass[...] = jnp.zeros(mass.shape, jnp.float32)
    numerator[...] = jnp.zeros(numerator.shape, jnp.float32)


def _update(q, key, value, valid, maximum, mass, numerator, *, scales=None, fast=False):
    if key.dtype == jnp.uint8:
        key = swar_e4m3fn_decode_jax(key)
        value = swar_e4m3fn_decode_jax(value)
        if scales is None:
            key *= jnp.float32(1.0 / 16.0)
            value *= jnp.float32(1.0 / 32.0)
    else:
        key, value = key.astype(jnp.float32), value.astype(jnp.float32)
    if scales is not None:
        key, value = key * scales[0], value * scales[1]

    def dot(a, b):
        if fast:
            return jnp.dot(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16),
                           precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
        return jnp.dot(a, b, precision=lax.Precision.HIGHEST)

    scores = dot(q[...].astype(jnp.float32), key.T)
    scores *= q.shape[-1] ** -0.5
    # A masked value must never contribute through 0 * NaN in the second
    # contraction. Carry the poison only into rows that selected its token.
    finite = jnp.abs(value) < jnp.inf
    bad_value = jnp.max((~finite).astype(jnp.int32), axis=1)
    value = jnp.where(finite, value, 0.)
    scores = jnp.where(bad_value[None, :] != 0, jnp.nan, scores)
    scores = jnp.where(valid, scores, -jnp.inf)
    old_max = maximum[...][:, :1]
    new_max = jnp.maximum(old_max, jnp.max(scores, axis=1, keepdims=True))
    # Use a finite origin until this row receives its first unmasked key.
    origin = jnp.where(new_max == -jnp.inf, 0., new_max)
    rescale = jnp.exp(old_max - origin)
    prob = jnp.exp(scores - origin)
    total = mass[...][:, :1] * rescale + jnp.sum(prob, axis=1, keepdims=True)
    acc = numerator[...] * rescale + dot(prob, value)
    maximum[...] = jnp.broadcast_to(new_max, maximum.shape)
    mass[...] = jnp.broadcast_to(total, mass.shape)
    numerator[...] = acc
    return acc, total


def _kernel(q, k, v, mask, out, maximum, mass, numerator):
    step = pl.program_id(3)

    @pl.when(step == 0)
    def initialize():
        _reset(maximum, mass, numerator)

    acc, total = _update(q, k[...], v[...], mask[...] != 0, maximum, mass, numerator)

    @pl.when(step == pl.num_programs(3) - 1)
    def publish():
        out[...] = acc / jnp.where(total == 0., 1., total)


def _causal_steps(r, bq, group, m, s, bk):
    # The exclusive row end can cut through a group or extend into Q padding.
    end = lax.div((r + 1) * bq + group - 1, jnp.int32(group))
    length = jnp.maximum(0, jnp.minimum(s, s - m + end))
    return lax.div(length + bk - 1, jnp.int32(bk))


def _causal_valid(r, t, bq, group, m, s, bk):
    rows = r * bq + jnp.arange(bq, dtype=jnp.int32)[:, None]
    keys = t * bk + jnp.arange(bk, dtype=jnp.int32)[None, :]
    # Compare in grouped-row units to avoid vector integer division.
    return (rows < m * group) & (keys < s) & (rows >= (keys + m - s) * group)


def _causal_attention(q, k, v, bq, group, m, s, bk, interpret):
    """One output owner with two explicit DMA slots for the visible KV prefix."""
    b, kv, rows, d = q.shape
    panels = (b, kv, k.shape[2] // bk, bk, d)

    def kernel(query, keys, values, out, maximum, mass, numerator, kb, vb, ks, vs):
        i, h, r = pl.program_id(0), pl.program_id(1), pl.program_id(2)
        steps = _causal_steps(r, bq, group, m, s, bk)

        def copies(t):
            slot = t & 1
            return (pltpu.make_async_copy(keys.at[i, h, t], kb.at[slot], ks.at[slot]),
                    pltpu.make_async_copy(values.at[i, h, t], vb.at[slot], vs.at[slot]))

        @pl.when(steps > 0)
        def start():
            for op in copies(jnp.int32(0)):
                op.start()

        _reset(maximum, mass, numerator)

        def visit(t, _):
            @pl.when(t + 1 < steps)
            def prefetch():
                for op in copies(t + 1):
                    op.start()

            for op in copies(t):
                op.wait()
            valid = _causal_valid(r, t, bq, group, m, s, bk)
            _update(query, kb[t & 1], vb[t & 1], valid, maximum, mass, numerator)

        lax.fori_loop(jnp.int32(0), steps, visit, None)
        total = mass[...][:, :1]
        out[...] = numerator[...] / jnp.where(total == 0., 1., total)

    query = pl.BlockSpec((None, None, bq, d), lambda i, h, r: (i, h, r, 0))
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    stat = pltpu.VMEM((bq, 128), jnp.float32)
    buf = pltpu.VMEM((2, bk, d), k.dtype)
    dma = pltpu.SemaphoreType.DMA
    return pl.pallas_call(
        kernel, out_shape=jax.ShapeDtypeStruct(q.shape, jnp.float32),
        grid=(b, kv, rows // bq), in_specs=(query, hbm, hbm), out_specs=query,
        scratch_shapes=(stat, stat, pltpu.VMEM((bq, d), jnp.float32),
                        buf, buf, dma((2,)), dma((2,))),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",) * 3),
        interpret=interpret, name="flash_attn_fp8_kv_causal",
    )(q, k.reshape(panels), v.reshape(panels))


def default_kv_tile(arch, dtype, s):
    if arch == "v5e" and dtype == jnp.uint8 and s >= 512:
        return 512
    if arch == "v5e" and dtype != jnp.float32 and s >= 256:
        return 256
    return tile_size(arch)


def flash_attn_fp8_kv(q, k, v, mask=None, *, arch="v6e", interpret=False, tile_kv=None,
                      tile_q=None, implicit_causal=True, kv_heads_first=False,
                      k_scale=None, v_scale=None, block_size=None, fast=False):
    """Return FP32 [B,M,H,D] for queries and [B,S,KV,D] cache planes.

    Scales [B,KV,blocks,1] multiply native FP8, INT8 or uint8 codes in VMEM.
    Without scales uint8 retains K*16 and V*32, native types use unity.
    fast selects BF16 dots with FP32 accumulation.
    An explicit boolean [B,M,S] mask defines the entire visibility
    relation, including speculative ancestry. Default is suffix causal.
    tile_q optionally caps the number of grouped query rows resident in VMEM.
    kv_heads_first accepts native [B,KV,S,D] planes without a transpose.
    """
    tile = tile_size(arch)
    q, k, v = map(jnp.asarray, (q, k, v))
    b, m, heads, d = q.shape
    s, kv = k.shape[1:3][::-1] if kv_heads_first else k.shape[1:3]
    layout = (b, kv, s, d) if kv_heads_first else (b, s, kv, d)
    if (min(b, m, heads, s, kv) <= 0 or heads % kv or d not in (128, 256)
            or k.shape != v.shape or k.shape != layout or k.dtype != v.dtype
            or k.dtype not in (*FAST_KV_DTYPES, jnp.bfloat16, jnp.float32)):
        raise ValueError("invalid grouped attention layout or cache dtype")
    if mask is None and not implicit_causal:
        causal = jnp.arange(s)[None, :] <= s - m + jnp.arange(m)[:, None]
        mask = jnp.broadcast_to(causal, (b, m, s))
    if mask is not None and (mask.shape != (b, m, s) or mask.dtype != jnp.bool_):
        raise ValueError("expected boolean attention mask [B,M,S]")
    if tile_kv is None:
        kv_tile = default_kv_tile(arch, k.dtype, s)
    else:
        if type(tile_kv) is not int or tile_kv < 128 or tile_kv % 128:
            raise ValueError("tile_kv must be a positive multiple of 128")
        kv_tile = tile_kv
    group = heads // kv
    rows = m * group
    # Limit the FP32 debug path to 64 rows to fit its double-buffered KV.
    bq = min((rows + 7) // 8 * 8, tile // 2, 64 if k.dtype == jnp.float32 else 128)
    if tile_q is not None:
        if type(tile_q) is not int or tile_q <= 0 or tile_q % 8:
            raise ValueError("tile_q must be a positive multiple of eight")
        bq = min(bq, tile_q)
    qpad, kpad = -rows % bq, -s % kv_tile
    q = q.reshape(b, m, kv, group, d).transpose(0, 2, 1, 3, 4).reshape(b, kv, rows, d)
    q = jnp.pad(q, ((0, 0), (0, 0), (0, qpad), (0, 0)))

    def cache(x):
        if not kv_heads_first:
            x = x.transpose(0, 2, 1, 3)
        return jnp.pad(x, ((0, 0), (0, 0), (0, kpad), (0, 0))) if kpad else x

    if (k_scale is None) != (v_scale is None):
        raise ValueError("supply both k_scale and v_scale")
    if k_scale is not None or fast or k.dtype in (jnp.float8_e4m3fn, jnp.float8_e5m2, jnp.int8):
        if k_scale is None:
            unit = jnp.ones((b, kv, 1, 1), jnp.float32)
            k_scale, v_scale = (unit/16, unit/32) if k.dtype == jnp.uint8 else (unit, unit)
        width = _block_width(k_scale, (b, kv, s, d), block_size)
        _block_width(v_scale, (b, kv, s, d), width)
        if mask is None:
            mask = jnp.broadcast_to(jnp.arange(s) <= s-m+jnp.arange(m)[:, None], (b, m, s))
        # Each aligned metadata panel contains two scale rows and six padding rows.
        scales = jnp.concatenate((k_scale, v_scale), axis=-1).astype(jnp.float32)
        per_head = width >= s
        if per_head:
            # Reuse one pair of vectors for the entire KV traversal.
            scales = jnp.broadcast_to(scales.swapaxes(2, 3), (b, kv, 2, d))
        else:
            scales = jnp.repeat(scales, width, axis=2)[:, :, :s].swapaxes(2, 3)
        scales = jnp.pad(scales, ((0, 0), (0, 0), (0, 6), (0, 0 if per_head else kpad)),
                         constant_values=1.)
        mask = jnp.pad(jnp.repeat(mask, group, axis=1), ((0, 0), (0, qpad), (0, kpad)))
        result = _masked_attention(q, cache(k), cache(v), mask, bq, kv_tile, interpret, scales, fast, per_head)
    elif mask is None:
        result = _causal_attention(q, cache(k), cache(v), bq, group, m, s, kv_tile, interpret)
    else:
        mask = jnp.pad(jnp.repeat(mask, group, axis=1), ((0, 0), (0, qpad), (0, kpad)))
        result = _masked_attention(q, cache(k), cache(v), mask, bq, kv_tile, interpret)
    result = result[:, :, :rows].reshape(b, kv, m, group, d)
    return result.transpose(0, 2, 1, 3, 4).reshape(b, m, heads, d)


def _masked_attention(q, k, v, mask, bq, kv_tile, interpret, scales=None, fast=False, per_head=False):
    b, kv, rows, d = q.shape
    query = pl.BlockSpec((None, None, bq, d), lambda i, h, r, t: (i, h, r, 0))
    keys = pl.BlockSpec((None, None, kv_tile, d), lambda i, h, r, t: (i, h, t, 0))
    visible = pl.BlockSpec((None, bq, kv_tile), lambda i, h, r, t: (i, r, t))
    stat = pltpu.VMEM((bq, 128), jnp.float32)

    def scaled(query, key, value, live, factors, out, maximum, mass, numerator):
        step = pl.program_id(3)

        @pl.when(step == 0)
        def initialize():
            _reset(maximum, mass, numerator)

        if per_head:
            pair = factors[:1], factors[1:2]
        else:
            pair = tuple(jnp.broadcast_to(factors[i:i+1], (128, kv_tile)).T[:, :1] for i in (0, 1))
        acc, total = _update(query, key[...], value[...], live[...] != 0, maximum, mass,
                             numerator, scales=pair, fast=fast)

        @pl.when(step == pl.num_programs(3) - 1)
        def publish():
            out[...] = acc / jnp.where(total == 0., 1., total)

    metadata = pl.BlockSpec((None, None, 8, d if per_head else kv_tile),
                            lambda i, h, r, t: (i, h, 0, 0 if per_head else t))
    extra = () if scales is None else (metadata,)
    return pl.pallas_call(
        _kernel if scales is None else scaled, out_shape=jax.ShapeDtypeStruct(q.shape, jnp.float32),
        grid=(b, kv, rows // bq, k.shape[2] // kv_tile),
        in_specs=(query, keys, keys, visible, *extra), out_specs=query,
        scratch_shapes=(stat, stat, pltpu.VMEM((bq, d), jnp.float32)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        interpret=interpret, name="flash_attn_fp8_kv",
    )(q, k, v, mask.astype(jnp.int32), *(() if scales is None else (scales,)))


def _validate_num_splits(num_splits: int | None) -> None:
    if num_splits is not None and (type(num_splits) is not int or num_splits <= 0):
        raise ValueError("num_splits must be a positive integer or None")


def _validate_ring_options(fp8_dot, v_mask):
    if fp8_dot is not None and type(fp8_dot) is not bool:
        raise ValueError("fp8_dot must be bool or None")
    if type(v_mask) is not bool and v_mask not in ("auto", "tail"):
        raise ValueError("v_mask must be auto, tail or bool")


def _decode_control(pos, s, layer_idx, layers):
    if layers < 1 or type(layer_idx) is int and not 0 <= layer_idx < layers:
        raise ValueError("invalid layer_idx for KV bank")
    layer = jnp.clip(_as_int32_scalar(layer_idx, "layer_idx"), 0, layers-1)
    length = jnp.clip(_as_int32_scalar(pos, "pos"), -1, s-1) + 1
    return jnp.stack((length, layer))


def flash_attn_fp8_kv_decode(q, k, v, pos, *, k_scale=None, v_scale=None, block_size=None,
                             tile_kv=512, fp8_dot: bool | None = None, interpret=False, layer_idx=None,
                             backend="pallas_decode", num_splits: int | None = None,
                             fwht_b64: bool = False, v_mask: str | bool = "auto"):
    """Decode [B,KV,G,D] against an inclusive prefix of [B,KV,S,D].

    For a carried bank pass k=[L,2,B,KV,S,D], v=None and layer_idx. DMA
    indexes the bank directly, without a dynamic slice of the entire layer.
    Scales use the same conventions as flash_attn_fp8_kv. Empty prefixes
    return zero. Native FP8 and INT8 dots are optional lower-precision probes.
    v6e_split_kv_decode assigns num_splits programs per head, choosing
    automatically from the cache length and head count when omitted.
    For packed INT4, k includes both planes and scales. Set fwht_b64 to
    match the encoder. Only disable V masking for finite one-byte tails.
    """
    import math

    _validate_num_splits(num_splits)
    _validate_ring_options(fp8_dot, v_mask)
    b, h, g, d = q.shape
    bank = layer_idx is not None
    if isinstance(k, PackedInt4KvCache):
        _validate_int4_cache(k)
        if (backend != "v6e_batch_ring_decode" or not bank or v is not None or fp8_dot
                or k_scale is not None or v_scale is not None or block_size is not None
                or not 0 < g <= 8 or d != 128 or k.codes.shape[2:4] != (b, h)
                or k.codes.shape[-1] != d):
            raise ValueError("int4_g64 requires v6e_batch_ring_decode, D=128 and a valid layer_idx")
        s = k.codes.shape[-2] * 8
        control = _decode_control(pos, s, layer_idx, k.codes.shape[0])
        out = _batch_ring_decode(kv_fwht_b64_jax(q) if fwht_b64 else q, k, control, None, None,
                                 interpret, isinstance(pos, int) and pos == s-1)
        return kv_fwht_b64_jax(out) if fwht_b64 else out
    if fwht_b64:
        raise ValueError("fwht_b64 requires int4_g64")
    s = k.shape[-2]
    if (not 0 < g <= 8 or d not in (128, 256) or s < 1 or k.shape[-4:] != (b, h, s, d)
            or k.dtype not in FAST_KV_DTYPES
            or bank and (k.ndim != 6 or k.shape[1] != 2 or v is not None)
            or not bank and (k.ndim != 4 or v is None or k.shape != v.shape or k.dtype != v.dtype)
            or type(tile_kv) is not int or tile_kv <= 0 or tile_kv % 128):
        raise ValueError("invalid quantized decode geometry or dtype")
    if backend == "v6e_int8_mxu_batched" and k.dtype != jnp.int8:
        raise ValueError("native INT8 dots require int8 KV")
    if (fp8_dot and k.dtype in (jnp.uint8, jnp.int8)
            or backend == "v6e_fp8_mxu_batched" and k.dtype == jnp.int8):
        raise ValueError("native FP8 dots require FP8 KV")
    if (k_scale is None) != (v_scale is None):
        raise ValueError("supply both k_scale and v_scale")
    if k_scale is None:
        unit = jnp.ones((b, h, 1, 1), jnp.float32)
        k_scale, v_scale = (unit/16, unit/32) if k.dtype == jnp.uint8 else (unit, unit)
    width = _block_width(k_scale, k.shape[-4:], block_size)
    _block_width(v_scale, k.shape[-4:], width)
    blocks = k_scale.shape[2]
    bk = tile_kv if blocks == 1 else math.gcd(width, tile_kv)
    if bk % 128:
        raise ValueError("decode scale blocks must be multiples of 128 tokens")
    # Pad only the sequence tail. Production banks are already aligned.
    def panels(a):
        if s % bk:
            a = jnp.pad(a, ((0, 0),)*(a.ndim-2) + ((0, -s % bk), (0, 0)))
        return a.reshape(*a.shape[:-2], -1, bk, d)

    arrays = (panels(k),) if bank else (panels(k), panels(v))
    control = _decode_control(pos, s, layer_idx if bank else 0, k.shape[0] if bank else 1)
    if backend != "pallas_decode":
        complete = isinstance(pos, int) and pos == s-1 and s % bk == 0
        if backend == "v6e_batch_ring_decode":
            if not bank or blocks != 1:
                raise ValueError("v6e_batch_ring_decode requires a layer-major bank and per-head scales")
            return _batch_ring_decode(q, arrays, control, k_scale, v_scale, interpret, complete,
                                      fp8_dot=fp8_dot, v_mask=v_mask)
        if backend not in PIPELINED_DECODE or fp8_dot:
            raise ValueError("invalid pipelined decode backend or dot type")
        return _pipelined_decode(q, arrays, control, k_scale, v_scale, width, bank,
                                 backend, interpret, complete, num_splits)
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    specs = (hbm,)*len(arrays)
    query = q.astype(jnp.float32) * d**-.5
    if blocks == 1:
        query = query * k_scale
    else:
        factors = jnp.concatenate((k_scale, v_scale), -1)[..., None]
        factors = jnp.broadcast_to(jnp.tile(factors, (1, 1, 1, 4, 1)), (b, h, blocks, 8, 128))
        arrays += (factors.astype(jnp.float32),)
        specs += (pl.BlockSpec((None, None, blocks, 8, 128), lambda i, j, ctl: (i, j, 0, 0, 0)),)
    # Align the BlockSpec itself, including GQA groups smaller than eight.
    if g < 8:
        query = jnp.pad(query, ((0, 0), (0, 0), (0, 8-g), (0, 0)))
    dtype = k.dtype if fp8_dot else jnp.bfloat16
    if fp8_dot:
        # Row scaling also keeps small per-head dequant factors representable.
        query, q_unit = quantize_query(query, dtype)
        gain = probability_gain(dtype)
        arrays += (jnp.broadcast_to(q_unit, (b, h, 8, 128)),)
        specs += (pl.BlockSpec((None, None, 8, 128), lambda i, j, ctl: (i, j, 0, 0)),)

    def kernel(ctl, qr, *refs):
        *src, out, kb, vb, ks, vs = refs
        i, j = pl.program_id(0), pl.program_id(1)
        length = ctl[0]
        steps = lax.div(length+bk-1, jnp.int32(bk))
        full = lax.div(length, jnp.int32(bk))

        def copies(t):
            slot = t & 1
            if bank:
                key = src[0].at[ctl[1], 0, i, j, t]
                value = src[0].at[ctl[1], 1, i, j, t]
            else:
                key, value = (a.at[i, j, t] for a in src[:2])
            return (pltpu.make_async_copy(key, kb.at[slot], ks.at[slot]),
                    pltpu.make_async_copy(value, vb.at[slot], vs.at[slot]))

        @pl.when(steps > 0)
        def start():
            for op in copies(jnp.int32(0)):
                op.start()

        lhs = qr[...]
        if fp8_dot:
            unit = src[-1][...][:, :1]

        def unpack(a):
            if a.dtype == jnp.uint8:
                a = swar_e4m3fn_decode_jax(a)
            return a.astype(dtype)

        def dot(a, w):
            return jnp.dot(a, w, precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)

        def visit(t, state):
            @pl.when(t + 1 < steps)
            def prefetch():
                for op in copies(t+1):
                    op.start()

            key, value = copies(t)
            key.wait()
            score = dot(lhs, unpack(kb[t & 1]).T)
            if fp8_dot:
                score = score * unit
            if blocks > 1:
                index = lax.div(t, jnp.int32(width//bk))
                factors = src[1 if bank else 2][index]
                score = score * factors[:1, :1]
            value.wait()
            val = unpack(vb[t & 1])

            def tail(pair):
                logits, vals = pair
                live = (t*bk + jnp.arange(bk, dtype=jnp.int32))[None, :] < length
                col = jnp.broadcast_to(live, (128, bk)).T[:, :1]
                return jnp.where(live, logits, -jnp.inf), jnp.where(col, vals, jnp.zeros_like(vals))

            score, val = lax.cond(t < full, lambda pair: pair, tail, (score, val))
            peak, mass, acc = state
            new = jnp.maximum(peak, jnp.max(score, axis=1, keepdims=True))
            rescale = jnp.exp(peak-new)
            prob = jnp.exp(score-new)
            if fp8_dot:
                partial = dot((prob * gain).astype(dtype), val) / gain
            else:
                partial = dot(prob.astype(dtype), val)
            if blocks > 1:
                partial = partial * factors[1:2, :1]
            return new, mass*rescale + jnp.sum(prob, axis=1, keepdims=True), acc*rescale + partial

        zero = jnp.zeros((8, 1), jnp.float32)
        initial = (zero-jnp.inf, zero, jnp.zeros((8, d), jnp.float32))
        _, mass, acc = lax.fori_loop(jnp.int32(0), steps, visit, initial)
        out[...] = acc / jnp.maximum(mass, 1.)

    spec = pl.BlockSpec((None, None, 8, d), lambda i, j, ctl: (i, j, 0, 0))
    buf = pltpu.VMEM((2, bk, d), k.dtype)
    sem = pltpu.SemaphoreType.DMA((2,))
    grid = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=(b, h),
                                       in_specs=(spec, *specs), out_specs=spec,
                                       scratch_shapes=(buf, buf, sem, sem))
    result = pl.pallas_call(kernel, grid_spec=grid, name="flash_attn_fp8_kv_decode",
                            out_shape=jax.ShapeDtypeStruct(query.shape, jnp.float32), interpret=interpret,
                            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)*2))(
                                control, query.astype(dtype), *arrays)
    result = result[:, :, :g]
    return result * v_scale if blocks == 1 else result


PIPELINED_DECODE = ("v6e_pipelined_bf16", "v6e_pipelined_xla_block", "v6e_batched_kv",
                    "v6e_batched_kv_exp2", "v6e_fp8_mxu_batched", "v6e_int8_mxu_batched",
                    "v6e_native_kv_pipelined", "v6e_split_kv_decode", "v6e_batch_ring_decode")


def _pipelined_decode(q, arrays, control, ks, vs, width, bank, backend, interpret, complete, num_splits):
    """Persistent DMA or Mosaic-buffered groups of contiguous heads.

    Flatten only the two adjacent batch/head dimensions. In particular, never
    transpose the layer bank or extract its active layer in XLA. A static final
    position lets Mosaic specialize away the entire prefix epilogue.
    """
    import inspect

    b, h, g, d = q.shape
    n = b*h
    tiles, bk = arrays[0].shape[-3:-1]
    split = backend == "v6e_split_kv_decode"
    # Target 32 independent programs for short batches. Large batches
    # already expose enough head parallelism to skip the LSE merge.
    splits = (num_splits or min(tiles, 8, (32+n-1)//n)) if split else 1
    manual = split or backend in ("v6e_pipelined_bf16", "v6e_native_kv_pipelined")
    native = backend in ("v6e_native_kv_pipelined", "v6e_int8_mxu_batched", "v6e_fp8_mxu_batched")
    integer = native and arrays[0].dtype == jnp.int8
    base2 = split or native or backend == "v6e_batched_kv_exp2"
    exp = jnp.exp2 if base2 else jnp.exp
    dtype = arrays[0].dtype if native else jnp.bfloat16
    if dtype == jnp.uint8:
        dtype = jnp.float8_e4m3fn
        arrays = tuple(lax.bitcast_convert_type(a, dtype) for a in arrays)
    acc_dtype = jnp.int32 if integer else jnp.float32
    gain = probability_gain(dtype)
    group = 2 if backend == "v6e_batched_kv" and n % 2 == 0 else 1
    if base2:
        group = 4 if n % 4 == 0 else 2 if n % 2 == 0 else 1
    blocks = ks.shape[-2]
    # Keep one persistent owner for ordinary per-head scales. Very fine
    # scale grids can otherwise consume more VMEM than the entire KV pipe.
    size = 1 if split else (n if manual else group)
    if manual:
        row_bytes = 2*8*d*(2+4) + (2*blocks*8*128*4 if blocks > 1 else 0)
        if native:
            row_bytes += 2*8*128*4
        if splits > 1:
            row_bytes += 2*2*8*128*4  # double-buffered FP32 peak and mass
        # Leave 2 MiB of the default 16 MiB for Mosaic temporaries.
        budget = 14 << 20
        while size > 1 and (n % size or size*row_bytes + 4*bk*d > budget):
            size -= 1
        if size*row_bytes + 4*bk*d > budget:
            raise ValueError(
                f"{backend} exceeds VMEM budget for single owner "
                f"(need {size*row_bytes + 4*bk*d} B > {budget} B; reduce tile_kv or increase block_size)"
            )
    query = q.astype(jnp.float32) * (d**-.5 * (1.4426950408889634 if base2 else 1.))
    if blocks == 1:
        query *= ks
    query = jnp.pad(query.reshape(n, g, d), ((0, 0), (0, 8-g), (0, 0)))
    if native:
        query, unit = quantize_query(query, dtype)
    planes = tuple(a.reshape(*a.shape[:-5], n, tiles, bk, d) for a in arrays)
    inputs = (query.astype(dtype), *planes)
    if blocks > 1:
        # Only multi-scale caches need VMEM factors. Rows 0/1 carry K/V.
        factors = jnp.concatenate((ks, vs), -1).reshape(n, blocks, 2, 1)
        inputs += (jnp.broadcast_to(jnp.tile(factors, (1, 1, 4, 1)), (n, blocks, 8, 128)),)
    if native:
        inputs += (jnp.broadcast_to(unit, (n, 8, 128)),)

    def dot(a, w):
        return jnp.dot(a.astype(dtype), w.astype(dtype), precision=lax.Precision.DEFAULT,
                       preferred_element_type=acc_dtype).astype(jnp.float32)

    def head(lhs, load, factors, length, q_unit=None, start=0, stop=None):
        zero = jnp.zeros((8, 1), jnp.float32)
        init = zero-jnp.inf, zero, jnp.zeros((8, d), jnp.float32)

        def visit(t, state, tail=False, terminal=False):
            key, val = load(t, terminal)
            if key.dtype == jnp.uint8:
                key, val = map(swar_e4m3fn_decode_jax, (key, val))
            score = dot(lhs, key.T)
            if native:
                score *= q_unit
            if blocks > 1:
                scale = factors[lax.div(t, jnp.int32(width//bk))]
                score *= scale[:1, :1]
            if tail:
                live = (t*bk + jnp.arange(bk))[None, :] < length
                score = jnp.where(live, score, -jnp.inf)
                # Future slots can contain NaNs even when probabilities are zero.
                mask = jnp.broadcast_to(live, (128, bk)).T[:, :1]
                val = jnp.where(mask, val, jnp.zeros_like(val))
            peak, mass, acc = state
            new = jnp.maximum(peak, jnp.max(score, axis=1, keepdims=True))
            factor = exp(peak-new)
            p = exp(score-new)
            if native:
                prob = jnp.rint(p * gain) if integer else p * gain
                partial = dot(prob, val) / gain
            else:
                partial = dot(p, val)
            if blocks > 1:
                partial *= scale[1:2, :1]
            return new, mass*factor + p.sum(axis=1, keepdims=True), acc*factor + partial

        if manual:
            # Peel the last transfer so all earlier visits enqueue t+1
            # unconditionally. Only the epilogue can advance to a new head.
            end = stop-1
            state = init if tiles <= splits else lax.fori_loop(start, end, visit, init)
            if complete and splits == 1:
                state = visit(end, state, terminal=True)
            else:
                def finish(a):
                    if complete:
                        return visit(end, a, terminal=True)
                    return lax.cond((end+1)*bk <= length,
                                    lambda x: visit(end, x, terminal=True),
                                    lambda x: visit(end, x, tail=True, terminal=True), a)
                state = lax.cond(stop > start, finish, lambda a: a, state)
        elif complete and tiles == 1:
            state = visit(jnp.int32(0), init)
        else:
            full = jnp.int32(tiles) if complete else lax.div(length, jnp.int32(bk))
            state = lax.fori_loop(jnp.int32(0), full, visit, init)
            if not complete:
                state = lax.cond(full*bk < length, lambda a: visit(full, a, True), lambda a: a, state)
        return state if splits > 1 else state[2] / jnp.maximum(state[1], 1.)

    def persistent(ctl, qr, *refs):
        if splits > 1:
            *src, out, peak_out, mass_out, kb, vb, ksem, vsem = refs
        else:
            *src, out, kb, vb, ksem, vsem = refs
        base = pl.program_id(0)*size if size != n else 0
        length = ctl[0]
        steps = jnp.int32(tiles) if complete else lax.div(length + bk-1, jnp.int32(bk))
        start, stop = jnp.int32(0), steps
        if splits > 1:
            # Divide the live prefix, including its one possible partial tile.
            part = pl.program_id(1)
            start = lax.div(part*steps, jnp.int32(splits))
            stop = lax.div((part+1)*steps, jnp.int32(splits))

        def copies(i, t, slot):
            i = base + i
            if bank:
                key, val = (src[0].at[ctl[1], plane, i, t] for plane in (0, 1))
            else:
                key, val = (a.at[i, t] for a in src[:2])
            return (pltpu.make_async_copy(key, kb.at[slot], ksem.at[slot]),
                    pltpu.make_async_copy(val, vb.at[slot], vsem.at[slot]))

        @pl.when(stop > start)
        def prime():
            for op in copies(jnp.int32(0), start, start & 1):
                op.start()

        def run(i, _, last=False):
            def load(t, terminal):
                # Continue alternating slots across odd-length prefixes.
                flat = i*steps + t
                slot = flat & 1
                if not terminal or not last:
                    next_i, next_t = (i+1, jnp.int32(0)) if terminal else (i, t+1)
                    for op in copies(next_i, next_t, slot ^ 1):
                        op.start()

                key, val = copies(i, t, slot)
                key.wait()
                k = kb[slot] if native or kb.dtype == jnp.uint8 else kb[slot].astype(jnp.bfloat16)
                val.wait()
                return k, vb[slot]

            factors = src[len(planes)].at[i] if blocks > 1 else None
            unit_i = src[-1][i][:, :1] if native else None
            result = head(qr[i], load, factors, length, unit_i, start, stop)
            if splits > 1:
                peak, mass, result = result
                peak_out[i] = jnp.broadcast_to(peak, (8, 128))
                mass_out[i] = jnp.broadcast_to(mass, (8, 128))
            out[i] = result

        if size > 1:
            lax.fori_loop(0, size-1, run, None)
        run(jnp.int32(size-1), None, last=True)

    def buffered(ctl, qr, *refs):
        *src, out = refs
        for i in range(group):
            def load(t, terminal):
                if bank:
                    return src[0][0, i, t], src[0][1, i, t]
                return src[0][i, t], src[1][i, t]

            factors = src[len(planes)].at[i] if blocks > 1 else None
            unit_i = src[-1][i][:, :1] if native else None
            out[i] = head(qr[i], load, factors, ctl[0], unit_i)

    rows = pl.BlockSpec((size, 8, d), lambda i, ctl: (i, 0, 0))
    scratch = ()
    if manual:
        specs = (pl.BlockSpec(memory_space=pl.ANY),)*len(planes)
        buf = pltpu.VMEM((2, bk, d), planes[0].dtype)
        sem = pltpu.SemaphoreType.DMA((2,))
        scratch = (buf, buf, sem, sem)
    else:
        opts = {}
        if hasattr(pl, "Buffered") and "pipeline_mode" in inspect.signature(pl.BlockSpec).parameters:
            # Mosaic BlockSpec lowering in JAX 0.11.2 and 0.12.1 caps this at two.
            opts["pipeline_mode"] = pl.Buffered(buffer_count=2)
        shape = (group, tiles, bk, d)
        if bank:
            specs = (pl.BlockSpec((None, 2, *shape), lambda i, ctl: (ctl[1], 0, i, 0, 0, 0), **opts),)
        else:
            specs = (pl.BlockSpec(shape, lambda i, ctl: (i, 0, 0, 0), **opts),)*2
    if blocks > 1:
        specs += (pl.BlockSpec((size, blocks, 8, 128), lambda i, *args: (i, 0, 0, 0)),)
    if native:
        specs += (pl.BlockSpec((size, 8, 128), lambda i, ctl: (i, 0, 0)),)
    shape = jax.ShapeDtypeStruct(query.shape, jnp.float32)
    dims, semantics, outputs = (n//size,), ("arbitrary" if manual else "parallel",), rows
    if split:
        dims, semantics = (n, splits), ("parallel", "parallel")
        rows = pl.BlockSpec((1, 8, d), lambda i, j, ctl: (i, 0, 0))
        outputs = pl.BlockSpec((1, None, 8, d), lambda i, j, ctl: (i, j, 0, 0))
        shape = jax.ShapeDtypeStruct((n, splits, 8, d), jnp.float32)
        if splits > 1:
            stat = pl.BlockSpec((1, None, 8, 128), lambda i, j, ctl: (i, j, 0, 0))
            stats = jax.ShapeDtypeStruct((n, splits, 8, 128), jnp.float32)
            outputs, shape = (outputs, stat, stat), (shape, stats, stats)
    grid = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=dims,
                                       in_specs=(rows, *specs), out_specs=outputs, scratch_shapes=scratch)
    result = pl.pallas_call(
        persistent if manual else buffered, grid_spec=grid, name=backend, interpret=interpret,
        out_shape=shape, compiler_params=pltpu.CompilerParams(dimension_semantics=semantics)
    )(control, *inputs)
    if splits > 1:
        acc, peak, mass = result
        peak, mass = peak[..., :1], mass[..., :1]
        origin = peak.max(axis=1, keepdims=True)
        w = jnp.exp2(peak - jnp.where(origin == -jnp.inf, 0., origin))
        result = (w*acc).sum(axis=1) / jnp.maximum((w*mass).sum(axis=1), 1.)
    elif split:
        result = result[:, 0]
    result = result[:, :g].reshape(q.shape)
    return result * vs if blocks == 1 else result


def _ring_value_dot(ph, vh, live_col):
    """Keep the full V dot branchless so Mosaic can overlap it with DMA."""
    if vh.dtype == jnp.uint8:
        vh = swar_e4m3fn_decode_jax(vh)
    vh = vh.astype(ph.dtype)
    if live_col is not None:
        vh = jnp.where(live_col, vh, jnp.zeros_like(vh))
    return jnp.dot(ph, vh, precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)


class _RingVmemError(ValueError):
    """Even a single head cannot fit alongside the ring's input and output buffers."""


def _interleave_matrix_2():
    """Exact [256, 256] BF16 2-way interleave permutation: M[128*j + r, 2*r + j] = 1."""
    rows = jnp.arange(256, dtype=jnp.int32)[:, None]
    cols = jnp.arange(256, dtype=jnp.int32)[None, :]
    r = rows & 127
    j = rows >> 7
    return (cols == (2 * r + j)).astype(jnp.bfloat16)


def _batch_ring_decode(q, arrays, control, ks, vs, interpret, complete, *,
                       fp8_dot: bool | None = None, v_mask: str | bool = "auto"):
    """One persistent four-slot ring, with full-sequence FP32 softmax in VMEM.

    Packed K/V and scales travel together. For aligned int4_g64 banks
    (seq_rows % 128 == 0), unpack uses 2-nibble BF16 magic bitcasts paired with
    a hoisted MXU 2-way scale interleave to eliminate int32->bf16 VPU stalls
    while keeping PackedInt4KvCache layout and VMEM footprint unchanged.
    """
    b, h, g, d = q.shape
    packed = isinstance(arrays, PackedInt4KvCache)
    kv = arrays[0]
    layers = kv.shape[0]
    s = 8*kv.shape[-2] if packed else kv.shape[-3]*kv.shape[-2]
    n, slots = b*h, 4
    seq_rows = s//8 if packed else s
    if packed and not interpret and seq_rows % 128:
        raise ValueError("int4_g64 v6e_batch_ring_decode requires S divisible by 1024 for TPU alignment")
    fast_bf16_pair = packed and (seq_rows % 128 == 0)
    n_blk = seq_rows // 128 if fast_bf16_pair else 0
    rows = 16 if packed else 8
    dtype = kv.dtype if fp8_dot else jnp.bfloat16
    scaled = bool(fp8_dot)
    # The query, output and optional FP32 units span every head and are
    # double-buffered. Only DMA scratch shrinks with the head group size.
    static_io = 2 * n * (rows*d*jnp.dtype(dtype).itemsize + 8*d*4)
    if scaled:
        static_io += 2 * n * rows*d*4
    head_bytes = _tile_bytes((seq_rows, d), kv.dtype)
    if packed:
        head_bytes += _tile_bytes((2, 8, seq_rows), arrays.scales.dtype)
    candidates = (16, 8, 4, 2, 1) if packed else (8, 4, 2, 1)
    ring_budget = min(24 << 20, (44 << 20) - static_io)
    gh = next((c for c in candidates if n % c == 0 and slots*c*head_bytes <= ring_budget), 1)
    if static_io + slots*gh*head_bytes >= (48 << 20):
        raise _RingVmemError("v6e_batch_ring_decode exceeds VMEM budget")
    groups = n//gh
    factor = d**-.5 * 1.4426950408889634
    query = q.astype(jnp.float32) * (factor if packed else ks * factor)
    query = jnp.pad(query.reshape(groups, gh, g, d), ((0, 0), (0, 0), (0, 8-g), (0, 0)))
    if packed:
        half = jnp.arange(d) < 64
        query = jnp.concatenate((jnp.where(half, query, 0.), jnp.where(half, 0., query)), axis=2)
    # Native FP8 remains opt-in because rounding Q and P changes prefix parity.
    if scaled:
        query, unit = quantize_query(query, dtype)
    else:
        query = query.astype(dtype)

    def block(r):
        return pl.BlockSpec((groups, gh, r, d), lambda i, c: (0, 0, 0, 0))

    hbm = pl.BlockSpec(memory_space=pl.ANY)
    inputs = (query, kv.reshape(layers, 2, groups, gh, seq_rows, d))
    specs = (block(rows), hbm)
    scratch = (pltpu.VMEM((slots, gh, seq_rows, d), kv.dtype), pltpu.SemaphoreType.DMA((slots,)))
    if scaled:
        inputs += (jnp.broadcast_to(unit, query.shape),)
        specs += (block(rows),)
    if packed:
        scales = arrays.scales.reshape(layers, 2, groups, gh, 2, 8, seq_rows)
        inputs += (scales,)
        specs += (hbm,)
        scratch += (pltpu.VMEM((slots, gh, 2, 8, seq_rows), scales.dtype), pltpu.SemaphoreType.DMA((slots,)))

    total_dma, ahead = groups*2, slots-1
    mask_v = not packed and not complete and kv.dtype != jnp.int8 and v_mask is not False
    gain = probability_gain(dtype) if fp8_dot else 1.

    def unpack(words):
        if fast_bf16_pair:
            # Flip nibble MSBs (signed [-8,7] -> unsigned u in [0,15]), then pack two
            # exact BF16 values 33+2*u per uint32 via 0x42044204 and subtract 48 -> 2*q+1.
            wu = words ^ jnp.uint32(0x88888888)
            shifts = (wu << 3, wu >> 1, wu >> 5, wu >> 9)
            return jnp.concatenate([
                pltpu.bitcast((x & jnp.uint32(0x00780078)) | jnp.uint32(0x42044204), jnp.bfloat16)
                - jnp.bfloat16(48.0)
                for x in shifts
            ], axis=0)
        w = words.astype(jnp.int32)
        return jnp.concatenate([_int4_level(w, k).astype(jnp.bfloat16) for k in range(8)], axis=0)

    def interleave_group_scales(sc_grp, m2, live_slab=None):
        # Vectorized 2-way interleave across all gh heads in one MXU dot:
        # (gh, 2, 8, seq_rows) -> (gh, 2, 4, 2*seq_rows) matching unpack() pair order.
        # Zero inactive slab entries BEFORE the permutation dot so 0 * NaN from
        # poisoned tail slots can never bleed across interleaved outputs.
        if live_slab is not None:
            sc_grp = jnp.where(live_slab[None, None, :, :], sc_grp, jnp.bfloat16(0.0))
        s6 = sc_grp.reshape(gh, 2, 2, 4, n_blk, 128)
        mat = jnp.concatenate((s6[:, :, 0], s6[:, :, 1]), axis=-1).reshape(gh * 8 * n_blk, 256)
        out = lax.dot_general(mat, m2, (((1,), (0,)), ((), ())),
                              precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
        return out.reshape(gh, 2, s)

    def kernel(ctl_ref, q_ref, kv_ref, *refs):
        length, li = ctl_ref[0], ctl_ref[1]
        pv = length - 1
        if scaled:
            units, *refs = refs
        if packed:
            scale_ref, o_ref, buf, sem, sbuf, ssem = refs
        else:
            o_ref, buf, sem = refs
        m2 = _interleave_matrix_2() if fast_bf16_pair else None

        def copy_seq(seq, wait):
            slot = seq & (slots-1)
            idx = (li, seq & 1, seq >> 1)
            op = pltpu.make_async_copy(kv_ref.at[idx], buf.at[slot], sem.at[slot])
            op.wait() if wait else op.start()
            if packed:
                sop = pltpu.make_async_copy(scale_ref.at[idx], sbuf.at[slot], ssem.at[slot])
                sop.wait() if wait else sop.start()

        for j in range(min(ahead, total_dma)):
            copy_seq(jnp.int32(j), False)
        live_slab = None
        if not complete:
            if fast_bf16_pair:
                slab_ids = 8 * jnp.arange(seq_rows, dtype=jnp.int32)[None, :] + jnp.arange(8, dtype=jnp.int32)[:, None]
                live_slab = slab_ids <= pv
                pair_len = jnp.int32(2 * seq_rows)
                idx = jnp.arange(s, dtype=jnp.int32)[None, :]
                p_idx = lax.div(idx, pair_len)
                rem = idx - p_idx * pair_len
                ids = ((rem >> 1) << 3) + p_idx + ((rem & 1) << 2)
            elif packed:
                ids = 8*jnp.arange(seq_rows)[None, :] + jnp.arange(8)[:, None]
            else:
                ids = jnp.arange(s)
            live = ids.reshape(1, s) <= pv
        live_col = jnp.arange(s)[:, None] <= pv if mask_v else None

        def group_body(g_i, _):
            qg = q_ref[g_i]
            if scaled:
                q_unit = units[g_i]
            seq_k = g_i << 1
            seq_v = seq_k + 1

            @pl.when(seq_k + ahead < total_dma)
            def _pk():
                copy_seq(seq_k + ahead, False)

            copy_seq(seq_k, True)
            kb = buf[seq_k & (slots-1)]
            if packed:
                k_scales = (interleave_group_scales(sbuf[seq_k & (slots-1)], m2, live_slab)
                            if fast_bf16_pair else sbuf[seq_k & (slots-1)])
            probs, denoms = [], []
            for i in range(gh):
                kh = kb[i]
                if packed:
                    kh = unpack(kh)
                elif kv.dtype == jnp.uint8:
                    kh = swar_e4m3fn_decode_jax(kh)
                sc = lax.dot_general(qg[i], kh.astype(dtype), (((1,), (1,)), ((), ())),
                                     precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
                if scaled:
                    sc *= q_unit[i, :, :1]
                if packed:
                    if fast_bf16_pair:
                        ks0, ks1 = k_scales[i, 0:1], k_scales[i, 1:2]
                    else:
                        ks0, ks1 = k_scales[i].reshape(2, s).astype(jnp.float32)
                    sc = sc[:8]*ks0 + sc[8:]*ks1
                if not complete:
                    sc = jnp.where(live, sc, -jnp.inf)
                mx = sc.max(axis=1, keepdims=True)
                pr = jnp.exp2(sc - jnp.where(mx == -jnp.inf, 0., mx))
                denom = jnp.maximum(pr.sum(axis=1, keepdims=True), 1.)
                if gain != 1.:
                    pr, denom = pr * gain, denom * gain
                denoms.append(denom)
                probs.append(pr if packed else pr.astype(dtype))

            @pl.when(seq_v + ahead < total_dma)
            def _pv():
                copy_seq(seq_v + ahead, False)

            copy_seq(seq_v, True)
            vb = buf[seq_v & (slots-1)]
            if packed:
                v_scales = (interleave_group_scales(sbuf[seq_v & (slots-1)], m2, live_slab)
                            if fast_bf16_pair else sbuf[seq_v & (slots-1)])
            outs = []
            for i in range(gh):
                ph = probs[i]
                if packed:
                    factors = v_scales[i] if fast_bf16_pair else v_scales[i].reshape(2, s).astype(jnp.float32)
                    if not complete:
                        factors = jnp.where(live, factors, 0.)
                    p_both = jnp.concatenate((ph*factors[:1], ph*factors[1:]), axis=0)
                    # INT8 row scaling discards the mass of long, low-probability tails.
                    acc = jnp.dot(p_both.astype(jnp.bfloat16), unpack(vb[i]), precision=lax.Precision.DEFAULT,
                                  preferred_element_type=jnp.float32)
                    oh = jnp.where(jnp.arange(d) < 64, acc[:8], acc[8:])
                else:
                    oh = _ring_value_dot(ph, vb[i], live_col)
                outs.append(oh / denoms[i])
            o_ref[g_i] = jnp.stack(outs, axis=0)

        lax.fori_loop(0, groups, group_body, None)

    out = pl.pallas_call(
        kernel, name="v6e_batch_ring_decode", interpret=interpret,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(1,), in_specs=specs, out_specs=block(8), scratch_shapes=scratch),
        out_shape=jax.ShapeDtypeStruct((groups, gh, 8, d), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=48 << 20),
    )(control, *inputs)
    out = out[:, :, :g, :].reshape(b, h, g, d)
    return out if packed else out * vs
