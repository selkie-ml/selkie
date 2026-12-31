"""Grouped-query FlashAttention with one ordered KV traversal per output."""
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from .primitives import swar_e4m3fn_decode_jax, tile_size


def _kernel(q, k, v, mask, out, maximum, mass, numerator):
    step = pl.program_id(3)

    @pl.when(step == 0)
    def initialize():
        maximum[...] = jnp.full(maximum.shape, -jnp.inf, jnp.float32)
        mass[...] = jnp.zeros(mass.shape, jnp.float32)
        numerator[...] = jnp.zeros(numerator.shape, jnp.float32)

    key, value = k[...], v[...]
    if key.dtype == jnp.uint8:
        key = swar_e4m3fn_decode_jax(key) * jnp.float32(1.0 / 16.0)
        value = swar_e4m3fn_decode_jax(value) * jnp.float32(1.0 / 32.0)
    else:
        key, value = key.astype(jnp.float32), value.astype(jnp.float32)
    valid = mask[...] != 0
    scores = jnp.dot(q[...].astype(jnp.float32), key.T, precision=lax.Precision.HIGHEST)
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
    acc = numerator[...] * rescale + jnp.dot(prob, value, precision=lax.Precision.HIGHEST)
    maximum[...] = jnp.broadcast_to(new_max, maximum.shape)
    mass[...] = jnp.broadcast_to(total, mass.shape)
    numerator[...] = acc

    @pl.when(step == pl.num_programs(3) - 1)
    def publish():
        out[...] = acc / jnp.where(total == 0., 1., total)


def default_kv_tile(arch, dtype, s):
    if arch == "v5e" and dtype == jnp.uint8 and s >= 512:
        return 512
    if arch == "v5e" and dtype != jnp.float32 and s >= 256:
        return 256
    return tile_size(arch)


def flash_attn_fp8_kv(q, k, v, mask=None, *, arch="v6e", interpret=False, tile_kv=None,
                      tile_q=None):
    """Return FP32 [B,M,H,D] for queries and [B,S,KV,D] cache planes.

    Uint8 caches use E4M3FN with K*16 and V*32. Floating caches are already
    decoded. An explicit boolean [B,M,S] mask defines the entire visibility
    relation, including speculative ancestry. Default is suffix causal.
    tile_q optionally caps the number of grouped query rows resident in VMEM.
    """
    tile = tile_size(arch)
    q, k, v = map(jnp.asarray, (q, k, v))
    b, m, heads, d = q.shape
    _, s, kv, _ = k.shape
    if (min(b, m, heads, s, kv) <= 0 or heads % kv or d not in (128, 256)
            or k.shape != v.shape or k.shape != (b, s, kv, d) or k.dtype != v.dtype
            or k.dtype not in (jnp.uint8, jnp.bfloat16, jnp.float32)):
        raise ValueError("invalid grouped attention layout or cache dtype")
    if mask is None:
        causal = jnp.arange(s)[None, :] <= s - m + jnp.arange(m)[:, None]
        mask = jnp.broadcast_to(causal, (b, m, s))
    if mask.shape != (b, m, s) or mask.dtype != jnp.bool_:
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
    mask = jnp.pad(jnp.repeat(mask, group, axis=1), ((0, 0), (0, qpad), (0, kpad)))

    def cache(x):
        return jnp.pad(x.transpose(0, 2, 1, 3), ((0, 0), (0, 0), (0, kpad), (0, 0)))

    query = pl.BlockSpec((None, None, bq, d), lambda i, h, r, t: (i, h, r, 0))
    keys = pl.BlockSpec((None, None, kv_tile, d), lambda i, h, r, t: (i, h, t, 0))
    visible = pl.BlockSpec((None, bq, kv_tile), lambda i, h, r, t: (i, r, t))
    stat = pltpu.VMEM((bq, 128), jnp.float32)
    result = pl.pallas_call(
        _kernel, out_shape=jax.ShapeDtypeStruct(q.shape, jnp.float32),
        grid=(b, kv, (rows + qpad) // bq, (s + kpad) // kv_tile),
        in_specs=(query, keys, keys, visible), out_specs=query,
        scratch_shapes=(stat, stat, pltpu.VMEM((bq, d), jnp.float32)),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        interpret=interpret, name="flash_attn_fp8_kv",
    )(q, cache(k), cache(v), mask.astype(jnp.int32))
    result = result[:, :, :rows].reshape(b, kv, m, group, d)
    return result.transpose(0, 2, 1, 3, 4).reshape(b, m, heads, d)
