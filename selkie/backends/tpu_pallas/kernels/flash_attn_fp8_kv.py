"""Grouped-query FlashAttention with one ordered KV traversal per output."""
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from .primitives import swar_e4m3fn_decode_jax, tile_size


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


def encode_fp8(x, scale, *, as_bytes=False):
    """Saturate before conversion. Scales are positive dequantization factors."""
    codes = jnp.clip(x.astype(jnp.float32) / scale, -448., 448.).astype(jnp.float8_e4m3fn)
    return lax.bitcast_convert_type(codes, jnp.uint8) if as_bytes else codes


def quantize_fp8_kv(x, *, block_size=None, scale=None, as_bytes=False):
    """Quantize one [B,KV,S,D] plane and return codes and [B,KV,blocks,1] scales."""
    b, h, s, d = x.shape
    if scale is None:
        width = s if block_size is None else block_size
        if type(width) is not int or width <= 0:
            raise ValueError("invalid block_size")
        padded = jnp.pad(x, ((0, 0), (0, 0), (0, -s % width), (0, 0)))
        peak = jnp.max(jnp.abs(padded.reshape(b, h, -1, width, d)), axis=(-2, -1))
        scale = jnp.where(peak > 0, peak.astype(jnp.float32) / 448., 1.)[..., None]
    scale = jnp.asarray(scale, jnp.float32)
    width = _block_width(scale, x.shape, block_size)
    factors = scale if width >= s else jnp.repeat(scale, width, axis=2)[:, :, :s]
    return encode_fp8(x, factors, as_bytes=as_bytes), scale


def dequantize_fp8_kv(x, scale, *, block_size=None):
    """Decode native E4M3FN or its portable unsigned-byte representation."""
    width = _block_width(scale, x.shape, block_size)
    factors = scale if width >= x.shape[2] else jnp.repeat(scale, width, axis=2)[:, :, :x.shape[2]]
    raw = swar_e4m3fn_decode_jax(x) if x.dtype == jnp.uint8 else x.astype(jnp.float32)
    return raw * factors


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

    Scales [B,KV,blocks,1] multiply native FP8 or uint8 codes in VMEM.
    Without scales uint8 retains K*16 and V*32, native FP8 uses unity.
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
            or k.dtype not in (jnp.uint8, jnp.float8_e4m3fn, jnp.bfloat16, jnp.float32)):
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
    if k_scale is not None or fast or k.dtype == jnp.float8_e4m3fn:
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


def flash_attn_fp8_kv_decode(q, k, v, pos, *, k_scale=None, v_scale=None, block_size=None,
                             tile_kv=512, fp8_dot=False, interpret=False, layer_idx=None):
    """Decode [B,KV,G,D] against an inclusive prefix of [B,KV,S,D].

    For a carried bank pass k=[L,2,B,KV,S,D], v=None and layer_idx. DMA
    indexes the bank directly, without a dynamic slice of the entire layer.
    Scales use the same conventions as flash_attn_fp8_kv. Empty prefixes
    return zero. Native FP8 dots are an optional lower-precision probe.
    """
    import math

    b, h, g, d = q.shape
    bank = layer_idx is not None
    s = k.shape[-2]
    if (not 0 < g <= 8 or d not in (128, 256) or s < 1 or k.shape[-4:] != (b, h, s, d)
            or k.dtype not in (jnp.uint8, jnp.float8_e4m3fn)
            or bank and (k.ndim != 6 or k.shape[1] != 2 or v is not None)
            or not bank and (k.ndim != 4 or v is None or k.shape != v.shape or k.dtype != v.dtype)
            or type(tile_kv) is not int or tile_kv <= 0 or tile_kv % 128
            or fp8_dot and k.dtype == jnp.uint8 or jnp.ndim(pos) != 0):
        raise ValueError("invalid FP8 decode geometry or dtype")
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
    dtype = jnp.float8_e4m3fn if fp8_dot else jnp.bfloat16
    if fp8_dot:
        # Row scaling also keeps small per-head dequant factors representable.
        q_unit = jnp.maximum(jnp.abs(query).max(-1, keepdims=True), 1.e-12) / 448.
        query = encode_fp8(query, q_unit)
        arrays += (jnp.broadcast_to(q_unit, (b, h, g, 128)),)
        specs += (pl.BlockSpec((None, None, g, 128), lambda i, j, ctl: (i, j, 0, 0)),)

    def kernel(ctl, qr, *refs):
        *src, out, kb, vb, ks, vs = refs
        i, j = pl.program_id(0), pl.program_id(1)
        length = ctl[0]
        steps = lax.div(length+bk-1, jnp.int32(bk))
        full = lax.div(length, jnp.int32(bk))

        def rows(a):
            return a if g == 8 else jnp.pad(a, ((0, 8-g), (0, 0)))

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

        lhs = rows(qr[...])
        if fp8_dot:
            unit = rows(src[-1][...])[:, :1]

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
                partial = dot((prob * 448.).astype(dtype), val) / 448.
            else:
                partial = dot(prob.astype(dtype), val)
            if blocks > 1:
                partial = partial * factors[1:2, :1]
            return new, mass*rescale + jnp.sum(prob, axis=1, keepdims=True), acc*rescale + partial

        zero = jnp.zeros((8, 1), jnp.float32)
        initial = (zero-jnp.inf, zero, jnp.zeros((8, d), jnp.float32))
        _, mass, acc = lax.fori_loop(jnp.int32(0), steps, visit, initial)
        out[...] = (acc / jnp.maximum(mass, 1.))[:g]

    control = jnp.stack((jnp.clip(jnp.asarray(pos, jnp.int32)+1, 0, s),
                         jnp.asarray(layer_idx if bank else 0, jnp.int32)))
    spec = pl.BlockSpec((None, None, g, d), lambda i, j, ctl: (i, j, 0, 0))
    buf = pltpu.VMEM((2, bk, d), k.dtype)
    sem = pltpu.SemaphoreType.DMA((2,))
    grid = pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=(b, h),
                                       in_specs=(spec, *specs), out_specs=spec,
                                       scratch_shapes=(buf, buf, sem, sem))
    result = pl.pallas_call(kernel, grid_spec=grid, name="flash_attn_fp8_kv_decode",
                            out_shape=jax.ShapeDtypeStruct(q.shape, jnp.float32), interpret=interpret,
                            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)*2))(
                                control, query.astype(dtype), *arrays)
    return result * v_scale if blocks == 1 else result
