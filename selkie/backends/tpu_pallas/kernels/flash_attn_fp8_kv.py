"""Grouped-query FlashAttention with one ordered KV traversal per output."""
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from .primitives import swar_e4m3fn_decode_jax, tile_size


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
FAST_KV_DTYPES = (jnp.int8, jnp.float8_e5m2, jnp.float8_e4m3fn, jnp.uint8)
_DTYPES = {t.__name__: t for t in (*FAST_KV_DTYPES, jnp.bfloat16)}
_DTYPES.update(bf16=jnp.bfloat16, e4m3fn=jnp.float8_e4m3fn, e5m2=jnp.float8_e5m2)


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


def flash_attn_fp8_kv_decode(q, k, v, pos, *, k_scale=None, v_scale=None, block_size=None,
                             tile_kv=512, fp8_dot=False, interpret=False, layer_idx=None,
                             backend="pallas_decode", num_splits: int | None = None):
    """Decode [B,KV,G,D] against an inclusive prefix of [B,KV,S,D].

    For a carried bank pass k=[L,2,B,KV,S,D], v=None and layer_idx. DMA
    indexes the bank directly, without a dynamic slice of the entire layer.
    Scales use the same conventions as flash_attn_fp8_kv. Empty prefixes
    return zero. Native FP8 and INT8 dots are optional lower-precision probes.
    v6e_split_kv_decode assigns num_splits programs per head, choosing
    automatically from the cache length and head count when omitted.
    """
    import math

    _validate_num_splits(num_splits)
    b, h, g, d = q.shape
    bank = layer_idx is not None
    s = k.shape[-2]
    if (not 0 < g <= 8 or d not in (128, 256) or s < 1 or k.shape[-4:] != (b, h, s, d)
            or k.dtype not in FAST_KV_DTYPES
            or bank and (k.ndim != 6 or k.shape[1] != 2 or v is not None)
            or not bank and (k.ndim != 4 or v is None or k.shape != v.shape or k.dtype != v.dtype)
            or type(tile_kv) is not int or tile_kv <= 0 or tile_kv % 128
            or jnp.ndim(pos) != 0):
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
    control = jnp.stack((jnp.clip(jnp.asarray(pos, jnp.int32)+1, 0, s),
                         jnp.asarray(layer_idx if bank else 0, jnp.int32)))
    if backend != "pallas_decode":
        if backend not in PIPELINED_DECODE or fp8_dot:
            raise ValueError("invalid pipelined decode backend or dot type")
        complete = isinstance(pos, int) and pos == s-1 and s % bk == 0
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
    if backend == "v6e_batch_ring_decode":
        return _batch_ring_decode(q, arrays, control, ks, vs, width, bank, interpret, complete)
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


def _batch_ring_decode(q, arrays, control, ks, vs, width, bank, interpret, complete):
    """Single-dispatch persistent KV ring for long-context batched decode.

    Streams contiguous (group_heads, S, D) K/V blocks through a 4-slot DMA ring
    with full-sequence in-VMEM exp2 softmax (zero HBM logits spill).
    """
    b, h, g, d = q.shape
    if not bank or ks.shape[-2] != 1:
        raise ValueError("v6e_batch_ring_decode requires a layer-major bank and per-head scales")
    n = b * h
    kv = arrays[0]
    layers = kv.shape[0]
    s = kv.shape[-3] * kv.shape[-2]
    slots = 4
    # Target 4 MiB DMA blocks (e.g. gh=8 at S=4096, D=128) within 24 MiB ring VMEM.
    gh = 0
    for cand in (8, 4, 2, 1):
        if n % cand == 0 and slots * cand * s * d <= (24 << 20):
            gh = cand
            break
    if gh == 0:
        raise ValueError(f"v6e_batch_ring_decode exceeds VMEM ring budget for S={s}, D={d}")
    groups = n // gh
    dtype = kv.dtype
    b_view = kv.reshape(layers, 2, groups, gh, s, d)
    query = q.astype(jnp.float32) * (ks * (d ** -0.5 * 1.4426950408889634))
    query = jnp.pad(query.reshape(groups, gh, g, d), ((0, 0), (0, 0), (0, 8 - g), (0, 0))).astype(jnp.bfloat16)
    # control is [pos+1 (clamped), layer_idx]; convert back to inclusive pos.
    ctl = jnp.stack((control[1], control[0] - jnp.int32(1)))
    total_dma = groups * 2
    ahead = slots - 1

    def kernel(ctl_ref, q_ref, kv_ref, o_ref, buf, sem):
        li, pv = ctl_ref[0], ctl_ref[1]

        def copy_seq(seq, wait):
            slot = seq & (slots - 1)
            op = pltpu.make_async_copy(kv_ref.at[li, seq & 1, seq >> 1], buf.at[slot], sem.at[slot])
            op.wait() if wait else op.start()

        for j in range(min(ahead, total_dma)):
            copy_seq(jnp.int32(j), False)
        live_row = None if complete else (jnp.arange(s, dtype=jnp.int32)[None, :] <= pv)
        live_col = None if complete else (jnp.arange(s, dtype=jnp.int32)[:, None] <= pv)

        def group_body(g_i, _):
            qg = q_ref[g_i]
            seq_k = g_i << 1
            seq_v = seq_k + 1

            @pl.when(seq_k + ahead < total_dma)
            def _pk():
                copy_seq(seq_k + ahead, False)

            copy_seq(seq_k, True)
            kb = buf[seq_k & (slots - 1)]
            probs, denoms = [], []
            for h_i in range(gh):
                kh = kb[h_i]
                if dtype == jnp.uint8:
                    kh = swar_e4m3fn_decode_jax(kh)
                kh = kh.astype(jnp.bfloat16)
                sc_h = lax.dot_general(qg[h_i], kh, (((1,), (1,)), ((), ())),
                                       precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
                if not complete:
                    sc_h = jnp.where(live_row, sc_h, -jnp.inf)
                mx = sc_h.max(axis=1, keepdims=True)
                mx = jnp.where(mx == -jnp.inf, 0.0, mx)
                pr_h = jnp.exp2(sc_h - mx)
                denoms.append(jnp.maximum(pr_h.sum(axis=1, keepdims=True), 1.0))
                probs.append(pr_h.astype(jnp.bfloat16))

            @pl.when(seq_v + ahead < total_dma)
            def _pv():
                copy_seq(seq_v + ahead, False)

            copy_seq(seq_v, True)
            vb = buf[seq_v & (slots - 1)]
            outs = []
            for h_i in range(gh):
                vh = vb[h_i]
                if dtype == jnp.uint8:
                    vh = swar_e4m3fn_decode_jax(vh)
                vh = vh.astype(jnp.bfloat16)
                if not complete:
                    vh = jnp.where(live_col, vh, jnp.zeros_like(vh))
                oh = lax.dot_general(probs[h_i], vh, (((1,), (0,)), ((), ())),
                                     precision=lax.Precision.DEFAULT, preferred_element_type=jnp.float32)
                outs.append(oh / denoms[h_i])
            o_ref[g_i] = jnp.stack(outs, axis=0)

        lax.fori_loop(0, groups, group_body, None)

    out = pl.pallas_call(
        kernel, name="v6e_batch_ring_decode", interpret=interpret,
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1, grid=(1,),
            in_specs=(pl.BlockSpec((groups, gh, 8, d), lambda i, c: (0, 0, 0, 0)),
                      pl.BlockSpec(memory_space=pl.ANY)),
            out_specs=pl.BlockSpec((groups, gh, 8, d), lambda i, c: (0, 0, 0, 0)),
            scratch_shapes=(pltpu.VMEM((slots, gh, s, d), dtype), pltpu.SemaphoreType.DMA((slots,))),
        ),
        out_shape=jax.ShapeDtypeStruct((groups, gh, 8, d), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",), vmem_limit_bytes=48 << 20),
    )(ctl, query, b_view)
    return out[:, :, :g, :].reshape(b, h, g, d) * vs
