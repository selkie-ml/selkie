"""Split a read-only prefix across programs, then finish attention per stream."""
from dataclasses import replace
from functools import partial

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp

from selkie.dsl import SharedPrefixAttnTile
from .primitives import swar_e4m3fn_decode_jax, tile_size


FLT_MAX_NEG = -jnp.finfo(jnp.float32).max


def merge_lse_monoid(acc_a, max_a, mass_a, acc_b, max_b, mass_b):
    """Merge unnormalized FP32 softmax states, treating zero mass as empty."""
    acc_a, max_a, mass_a, acc_b, max_b, mass_b = (
        jnp.asarray(x, jnp.float32) for x in (acc_a, max_a, mass_a, acc_b, max_b, mass_b))
    a, b = mass_a > 0, mass_b > 0
    maximum = jnp.where(a & b, jnp.maximum(max_a, max_b),
                        jnp.where(a, max_a, jnp.where(b, max_b, FLT_MAX_NEG)))

    def rescale(has, acc, origin, mass):
        delta = jnp.where(has, origin - maximum, 0.)
        weight = jnp.where(has, jnp.exp(delta), 0.)
        total = jnp.where(has, mass, 0.) * weight
        # Accept scalar stats, one stat per row, and DMA-replicated stats.
        if has.ndim == acc.ndim - 1:
            has, weight = has[..., None], weight[..., None]
        elif has.ndim and has.shape[-1] == 128 and acc.shape[-1] == 256:
            has, weight = has[..., :1], weight[..., :1]
        return jnp.where(has, acc, 0.) * weight, total

    x, u = rescale(a, acc_a, max_a, mass_a)
    y, v = rescale(b, acc_b, max_b, mass_b)
    return x + y, maximum, u + v


def _check_splits(splits):
    if type(splits) is not int or not 1 <= splits <= 32:
        raise ValueError("prefix_kv_splits must be an integer in [1,32]")


def validate_shared_prefix_tile(tile: SharedPrefixAttnTile, *, prefix_len: int):
    """Check the shared-prefix contract at the lowering boundary."""
    if (type(tile) is not SharedPrefixAttnTile or tile.suffix_mode != "stream_grouped_cascade"
            or type(prefix_len) is not int or prefix_len <= 0):
        raise ValueError("expected a stream-grouped FP32 cascade tile and positive prefix span")
    replace(tile)  # Re-run the DSL invariants even for deserialized tiles.


def _layout(q, k, v, *, shared):
    b, m, heads, d = q.shape
    length, kv, width = k.shape[-3:]
    if (k.shape[:-3] != (() if shared else (b,)) or k.shape != v.shape or width != d
            or min(b, m, heads, kv) <= 0 or heads % kv or d not in (128, 256)
            or q.dtype not in (jnp.bfloat16, jnp.float32) or k.dtype != v.dtype
            or k.dtype not in (jnp.uint8, jnp.bfloat16, jnp.float32)):
        raise ValueError("invalid grouped attention layout or dtype")
    group = heads // kv
    packed = q.reshape(b, m, kv, group, d).transpose(2, 0, 1, 3, 4)
    return packed.reshape(kv, b, m * group, d), length


def _kv_tile(arch, length, dtype, tile_kv):
    base = tile_size(arch)
    if tile_kv is not None:
        if type(tile_kv) is not int or tile_kv <= 0 or tile_kv % 128:
            raise ValueError("tile_kv must be a positive multiple of 128")
        return tile_kv
    if dtype == jnp.float32:
        return 128
    if dtype == jnp.uint8 and length >= 512:
        return 512
    return 256 if length >= 256 else base


def _vmem_bytes(bq, d, cache_bytes, mask_rows, bk, splits=0):
    # Count the double-buffered DMA blocks and one VMEM copy of the running
    # state. Pass 1 exports one state, pass 2 imports all splits and exports Q-sized rows.
    state = 4 * bq * (d + 256)
    dma = 4 * bq * d + 2 * cache_bytes * bk * d + 4 * mask_rows * bk
    dma += splits * state + 4 * bq * d if splits else state
    return 2 * dma + state


def _default_q_macro(arch, flat, d, cache_bytes, mask_rows, bk):
    if cache_bytes == 4:
        return 64
    # Preserve all three exported plane extents, including their padded tails.
    if (arch == "v6e" and flat >= 256 and -flat % 256 == -flat % 128
            and _vmem_bytes(256, d, cache_bytes, mask_rows, bk) <= 12 << 20):
        return 256
    return 128


def _compiler(arch, bq, d, cache_bytes, mask_rows, bk, splits=0):
    limit = (16 if arch == "v5e" else 48) << 20
    if _vmem_bytes(bq, d, cache_bytes, mask_rows, bk, splits) >= limit:
        raise ValueError("cascade attention tiles exceed VMEM limit")
    return pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
        vmem_limit_bytes=limit)


def _scratch(bq, d):
    stat = pltpu.VMEM((bq, 128), jnp.float32)
    return pltpu.VMEM((bq, d), jnp.float32), stat, stat


def _store(acc, maximum, mass, x, origin, total):
    acc[...] = x
    maximum[...] = jnp.broadcast_to(origin, maximum.shape)
    mass[...] = jnp.broadcast_to(total, mass.shape)


def _update(q, k, v, valid, acc, maximum, mass):
    """One ordered online-softmax step. Stats are replicated over 128 lanes."""
    key, value = k[...], v[...]
    if key.dtype == jnp.uint8:
        key = swar_e4m3fn_decode_jax(key) * jnp.float32(1. / 16.)
        value = swar_e4m3fn_decode_jax(value) * jnp.float32(1. / 32.)
    else:
        key, value = key.astype(jnp.float32), value.astype(jnp.float32)
    scores = jnp.dot(q[...].astype(jnp.float32), key.T, precision=lax.Precision.HIGHEST)
    scores *= q.shape[-1] ** -0.5

    # Never contract through a bad value, even with a zero probability. Keep
    # poison in the numerator only so a later mass guard cannot erase it.
    finite = jnp.abs(value) < jnp.inf
    bad_value = jnp.max((~finite).astype(jnp.int32), axis=1)
    value = jnp.where(finite, value, 0.)
    finite_score = jnp.abs(scores) < jnp.inf
    bad = ~finite_score | (bad_value[None, :] != 0)
    scores = jnp.where(finite_score, scores, 0.)
    if valid is not None:
        bad = bad & valid
        scores = jnp.where(valid, scores, FLT_MAX_NEG)
    poison = jnp.max(bad.astype(jnp.int32), axis=1, keepdims=True) != 0
    old = maximum[...][:, :1]
    old_mass = mass[...][:, :1]
    origin = jnp.maximum(old, jnp.max(scores, axis=1, keepdims=True))
    scale = jnp.exp(jnp.where(old_mass > 0., old - origin, 0.))
    if valid is None:
        prob = jnp.exp(scores - origin)
    else:
        delta = jnp.where(valid, scores - origin, 0.)
        prob = jnp.where(valid, jnp.exp(delta), 0.)
    total = old_mass * scale + jnp.sum(prob, axis=1, keepdims=True)
    x = acc[...] * scale + jnp.dot(prob, value, precision=lax.Precision.HIGHEST)
    _store(acc, maximum, mass, jnp.where(poison, jnp.nan, x), origin, total)


def cascade_prefix_attn_pass1(q, prefix_k, prefix_v, prefix_mask=None, *,
                              prefix_kv_splits=4, tile_kv=None, q_macro=None,
                              arch="v6e", interpret=False, allow_empty_prefix=False):
    """Attend [B,M,H,D] queries to shared [P,KV,D] K/V, optionally masked by [P].

    Return FP32 (acc, max, mass) in [KV,sk_eff,rows_flat_pad,D or 128].
    Rows flatten (batch, query, head within group), padded to a query tile.
    sk_eff = min(prefix_kv_splits, ceil(P/tile_kv)). An explicitly allowed
    empty prefix returns one identity split. Byte caches encode E4M3FN K*16, V*32.
    """
    _check_splits(prefix_kv_splits)
    q, k, v = map(jnp.asarray, (q, prefix_k, prefix_v))
    packed, p = _layout(q, k, v, shared=True)
    kv, b, rows, d = packed.shape
    bk = _kv_tile(arch, p, k.dtype, tile_kv)
    if q_macro is None:
        mask_rows = 8 if prefix_mask is not None or p % bk else 0
        q_macro = _default_q_macro(arch, b * rows, d, k.dtype.itemsize, mask_rows, bk)
    if type(q_macro) is not int or q_macro <= 0 or q_macro % 8:
        raise ValueError("q_macro must be a positive multiple of 8")
    if prefix_mask is not None:
        prefix_mask = jnp.asarray(prefix_mask)
        if prefix_mask.shape != (p,) or prefix_mask.dtype != jnp.bool_:
            raise ValueError("expected boolean prefix_mask [P]")
    flat = b * rows
    bq = min(q_macro, (flat + 7) // 8 * 8)
    qpad, kpad = -flat % bq, -p % bk
    tiles = (p + kpad) // bk
    sk = min(prefix_kv_splits, max(1, tiles))
    shape = (kv, sk, flat + qpad)
    if not p:
        if not allow_empty_prefix:
            raise ValueError("a positive prefix length is required")
        return (jnp.zeros((*shape, d), jnp.float32),
                jnp.full((*shape, 128), FLT_MAX_NEG, jnp.float32),
                jnp.zeros((*shape, 128), jnp.float32))

    # Give the first remainder splits one extra tile. On the last sweep,
    # shorter splits point at an in-bounds block and skip the update.
    count, remainder = divmod(tiles, sk)
    steps = count + int(remainder != 0)

    def index(s, t):
        return jnp.minimum(s * count + jnp.minimum(s, remainder) + t, tiles - 1)

    def kernel(query, key, value, mask, out, out_max, out_mass, acc, maximum, mass):
        step = pl.program_id(3)

        @pl.when(step == 0)
        def initialize():
            acc[...] = jnp.zeros(acc.shape, jnp.float32)
            maximum[...] = jnp.full(maximum.shape, FLT_MAX_NEG, jnp.float32)
            mass[...] = jnp.zeros(mass.shape, jnp.float32)

        @pl.when((step < count) | (pl.program_id(1) < remainder))
        def update():
            valid = None if mask is None else mask[...][:1, :] != 0
            _update(query, key, value, valid, acc, maximum, mass)

        @pl.when(step == steps - 1)
        def publish():
            out[...] = acc[...]
            out_max[...] = maximum[...]
            out_mass[...] = mass[...]

    def cache(x):
        return jnp.pad(x.transpose(1, 0, 2), ((0, 0), (0, kpad), (0, 0)))

    def output(width):
        return pl.BlockSpec((None, None, bq, width), lambda h, s, r, t: (h, s, r, 0))

    q = jnp.pad(packed.reshape(kv, flat, d), ((0, 0), (0, qpad), (0, 0)))
    query = pl.BlockSpec((None, bq, d), lambda h, s, r, t: (h, r, 0))
    keys = pl.BlockSpec((None, bk, d), lambda h, s, r, t: (h, index(s, t), 0))
    visible = mask = None
    if prefix_mask is not None or kpad:
        bits = jnp.ones(p, jnp.bool_) if prefix_mask is None else prefix_mask
        mask = jnp.broadcast_to(jnp.pad(bits, (0, kpad)).astype(jnp.int32), (8, p + kpad))
        visible = pl.BlockSpec((8, bk), lambda h, s, r, t: (0, index(s, t)))
    return pl.pallas_call(
        kernel, grid=(kv, sk, (flat + qpad) // bq, steps),
        in_specs=(query, keys, keys, visible), out_specs=(output(d), output(128), output(128)),
        out_shape=tuple(jax.ShapeDtypeStruct((*shape, w), jnp.float32) for w in (d, 128, 128)),
        scratch_shapes=_scratch(bq, d),
        compiler_params=_compiler(arch, bq, d, k.dtype.itemsize, 0 if mask is None else 8, bk),
        name="cascade_prefix_attn_pass1", interpret=interpret,
    )(q, cache(k), cache(v), mask)


def cascade_prefix_attn_pass2(q, partials, suffix_k, suffix_v, suffix_mask=None, *,
                              arch="v6e", interpret=False, tile_kv=None):
    """Merge prefix splits in VMEM and finish each stream against [B,S,KV,D].

    A boolean [B,M,S] mask specifies the complete suffix visibility relation.
    Default visibility is j <= S-M+i. S=0 performs only the merge and division.
    """
    q, k, v = map(jnp.asarray, (q, suffix_k, suffix_v))
    packed, s = _layout(q, k, v, shared=False)
    kv, b, rows, d = packed.shape
    m, heads = q.shape[1:3]
    bk = _kv_tile(arch, s, k.dtype, tile_kv)
    x, origin, total = map(jnp.asarray, partials)
    nh, sk, flat, width = x.shape
    _check_splits(sk)
    if (nh != kv or flat < b * rows or width != d or origin.shape != (kv, sk, flat, 128)
            or total.shape != origin.shape or any(a.dtype != jnp.float32 for a in (x, origin, total))):
        raise ValueError("invalid FP32 prefix partials")
    if suffix_mask is not None:
        suffix_mask = jnp.asarray(suffix_mask)
        if suffix_mask.shape != (b, m, s) or suffix_mask.dtype != jnp.bool_:
            raise ValueError("expected boolean suffix_mask [B,M,S]")
    # Bound double-buffered partials even at 32 splits and D=256.
    bq = min((rows + 7) // 8 * 8, 64 if sk > 16 or k.dtype == jnp.float32 else 128)
    qpad, kpad = -rows % bq, -s % bk
    steps = max(1, (s + kpad) // bk)

    def kernel(query, nums, maxima, masses, key, value, mask, out, acc, maximum, mass):
        step = pl.program_id(3)

        @pl.when(step == 0)
        def initialize():
            def load(i):
                return nums[i, :, :], maxima[i, :, :][:, :1], masses[i, :, :][:, :1]

            def merge(i, state):
                return merge_lse_monoid(*state, *load(i))

            # A single split bypasses the merge, including its empty-state guard.
            num, peak, weight = load(0)
            live = weight > 0.
            state = (jnp.where(live, num, 0.), jnp.where(live, peak, FLT_MAX_NEG),
                     jnp.where(live, weight, 0.))
            if sk > 1:
                state = lax.fori_loop(1, sk, merge, state)
            _store(acc, maximum, mass, *state)

        if s:
            _update(query, key, value, mask[...] != 0, acc, maximum, mass)

        @pl.when(step == steps - 1)
        def publish():
            denom = mass[...][:, :1]
            out[...] = acc[...] / jnp.where(denom > 0, denom, 1.)

    def split_spec(width):
        return pl.BlockSpec((None, sk, None, bq, width), lambda h, i, r, t: (h, 0, i, r, 0))

    def per_stream(a):
        live = a[:, :, :b * rows].reshape(kv, sk, b, rows, a.shape[-1])
        return jnp.pad(live, ((0, 0), (0, 0), (0, 0), (0, qpad), (0, 0)))

    def cache(a):
        return jnp.pad(a.transpose(2, 0, 1, 3), ((0, 0), (0, 0), (0, kpad), (0, 0)))

    q = jnp.pad(packed, ((0, 0), (0, 0), (0, qpad), (0, 0)))
    query = pl.BlockSpec((None, None, bq, d), lambda h, i, r, t: (h, i, r, 0))
    keys = visible = mask = None
    if s:
        if suffix_mask is None:
            causal = jnp.arange(s)[None, :] <= s - m + jnp.arange(m)[:, None]
            suffix_mask = jnp.broadcast_to(causal, (b, m, s))
        mask = jnp.repeat(suffix_mask, heads // kv, axis=1)
        mask = jnp.pad(mask, ((0, 0), (0, qpad), (0, kpad))).astype(jnp.int32)
        keys = pl.BlockSpec((None, None, bk, d), lambda h, i, r, t: (h, i, t, 0))
        visible = pl.BlockSpec((None, bq, bk), lambda h, i, r, t: (i, r, t))
    result = pl.pallas_call(
        kernel, grid=(kv, b, (rows + qpad) // bq, steps),
        in_specs=(query, split_spec(d), split_spec(128), split_spec(128), keys, keys, visible),
        out_specs=query, out_shape=jax.ShapeDtypeStruct(q.shape, jnp.float32),
        scratch_shapes=_scratch(bq, d),
        compiler_params=_compiler(arch, bq, d, k.dtype.itemsize, bq, bk if s else 0, sk),
        name="cascade_prefix_attn_pass2", interpret=interpret,
    )(q, per_stream(x), per_stream(origin), per_stream(total),
      cache(k) if s else None, cache(v) if s else None, mask)
    result = result[:, :, :rows].reshape(kv, b, m, heads // kv, d)
    return result.transpose(1, 2, 0, 3, 4).reshape(b, m, heads, d)


def cascade_prefix_attn(q, prefix_k, prefix_v, suffix_k, suffix_v, *,
                        prefix_mask=None, suffix_mask=None, tile: SharedPrefixAttnTile | None = None,
                        prefix_kv_splits=4, tile_kv=None, q_macro=None, arch="v6e", interpret=False):
    """Return FP32 [B,M,H,D] attention over the shared prefix and private suffix."""
    if tile is not None:
        validate_shared_prefix_tile(tile, prefix_len=prefix_k.shape[0])
        prefix_kv_splits = tile.prefix_kv_splits
    partials = cascade_prefix_attn_pass1(
        q, prefix_k, prefix_v, prefix_mask, prefix_kv_splits=prefix_kv_splits,
        tile_kv=tile_kv, q_macro=q_macro, arch=arch, interpret=interpret)
    return cascade_prefix_attn_pass2(q, partials, suffix_k, suffix_v, suffix_mask,
                                     arch=arch, interpret=interpret, tile_kv=tile_kv)


def lower_shared_prefix_attn_tile(tile: SharedPrefixAttnTile, *, arch="v6e", interpret=False):
    """Bind the static contract now and check the actual prefix span at call time."""
    validate_shared_prefix_tile(tile, prefix_len=1)
    tile_size(arch)
    return partial(cascade_prefix_attn, tile=tile, prefix_kv_splits=tile.prefix_kv_splits,
                   arch=arch, interpret=interpret)
