"""Single-token QKV postprocessing with optional aliased HBM cache updates."""
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from ....codegen.rope_mxu import rope_mxu128
from ..train_emit import _rope_tables
from .flash_attn_fp8_kv import FAST_KV_DTYPES, _block_width, encode_kv, resolve_kv_dtype


def rope_mxu128_jax(x, cos, sin):
    """Interleaved RoPE with three BF16 residual dots per signed permutation."""
    if x.shape[-1] != 128:
        raise ValueError("interleaved RoPE requires head_dim=128")
    # Pair adjacent heads so two 64-lane angle rows fill one MXU input.
    rows = x.size // 128

    def paired(a, lanes):
        a = jnp.broadcast_to(a, x.shape[:-1] + (lanes,)).reshape(rows, lanes)
        if rows % 2:
            a = jnp.concatenate((a, a[-1:]), axis=0)
        return a.reshape(-1, 2*lanes)

    y = rope_mxu128(paired(x.astype(jnp.float32), 128), paired(cos, 64), paired(sin, 64),
                    256, lax, jnp)
    return y.reshape(-1, 128)[:rows].reshape(x.shape)


def post_qkv_rope_kv_write(
    qkv, pos, *, n_heads, kv_heads, head_dim=128, theta=1_000_000.0,
    eps=1e-6, q_norm=None, k_norm=None, interleaved=False,
    cache=None, layer_idx=None, scales=None, block_size=None,
    kv_dtype=None, fuse_kv_write="split", cos_sin=None, interpret=False,
):
    """Return grouped FP32 queries and a KV token, or the updated layer bank.

    Without a cache, multi-block scales need an explicit block_size. Inplace
    mode aliases the cache and transfers one aligned window around pos.
    """
    if qkv.ndim != 2:
        raise ValueError("expected a [B, QKV] matrix")
    b, d, h = qkv.shape[0], head_dim, kv_heads
    heads = n_heads + 2*h
    if (min(b, n_heads, h, d) < 1 or n_heads % h or d % 128 or interleaved and d != 128
            or qkv.shape != (b, heads*d) or qkv.dtype not in (jnp.float32, jnp.bfloat16)):
        raise ValueError("expected aligned QKV with divisible head counts and 128-lane interleaved heads")
    if fuse_kv_write not in ("split", "inplace"):
        raise ValueError("expected split or inplace KV write")
    inplace = fuse_kv_write == "inplace"
    if cache is not None:
        win_req = 8 if jnp.dtype(cache.dtype).itemsize >= 2 else 32
        if (cache.ndim != 6 or cache.shape[1:4] != (2, b, h) or cache.shape[-1] != d
                or not len(cache) or not cache.shape[-2] or inplace and cache.shape[-2] % win_req):
            raise ValueError(f"expected [L,2,B,KV,S,D] cache with S divisible by {win_req} for inplace")
        if isinstance(pos, int) and not 0 <= pos < cache.shape[-2]:
            raise ValueError("pos outside cache")
        if layer_idx is None or isinstance(layer_idx, int) and not 0 <= layer_idx < len(cache):
            raise ValueError("expected valid layer_idx")
        layer_idx = jnp.asarray(layer_idx)
        if layer_idx.shape or layer_idx.dtype != jnp.int32:
            raise ValueError("expected scalar int32 layer_idx")
        if kv_dtype is not None and resolve_kv_dtype(kv_dtype) != cache.dtype:
            raise ValueError("kv_dtype disagrees with cache")
        kv_dtype = cache.dtype
    elif inplace:
        raise ValueError("inplace requires cache and layer_idx")
    pos = jnp.asarray(pos)
    if pos.shape or pos.dtype != jnp.int32:
        raise ValueError("expected scalar int32 pos")
    dtype = resolve_kv_dtype(jnp.bfloat16 if kv_dtype is None else kv_dtype)
    if (dtype in FAST_KV_DTYPES) != (scales is not None):
        raise ValueError("quantized KV requires calibrated scales, BF16 requires none")

    mq = b*n_heads + (-b*n_heads % 8)
    mk = b*h + (-b*h % 8)
    if cos_sin is None:
        cos_sin = _rope_tables(pos, d, theta, 1.)
    if any(t.shape != (d//2,) for t in cos_sin) or len(cos_sin) != 2:
        raise ValueError("expected cosine and sine vectors of length head_dim/2")
    # Pack shared vectors in one aligned block. The input stays in QKV order.
    vectors = [jnp.concatenate(cos_sin)]

    def add_norm(norm):
        if norm is None:
            return None
        if norm.shape != (d,):
            raise ValueError("expected head_dim normalization weights")
        vectors.append(norm)
        return len(vectors)-1

    q_row, k_row = add_norm(q_norm), add_norm(k_norm)
    tables = jnp.pad(jnp.stack(vectors).astype(jnp.float32), ((0, 8-len(vectors)), (0, 0)))
    src = qkv.reshape(b, heads, d)
    if heads % 8:
        src = jnp.pad(src, ((0, 0), (0, -heads % 8), (0, 0)))
    inputs = (src, tables)
    if scales is not None:
        if scales.ndim != 5 or scales.shape[0] != 2:
            raise ValueError("expected scales [2,B,KV,blocks,1]")
        if cache is None and scales.shape[-2] > 1 and block_size is None:
            raise ValueError("multiple scale blocks without a cache require block_size")
        shape = cache.shape[-4:] if cache is not None else (b, h, (block_size or 1)*scales.shape[-2], d)
        width = _block_width(scales[0], shape, block_size)
        scale = lax.dynamic_index_in_dim(scales, pos // width, -2, keepdims=False)
        # Pack both planes into aligned tiles, broadcasting only in VMEM.
        scale = jnp.pad(scale.reshape(2, b*h), ((0, 0), (0, -b*h % 512)), constant_values=1.)
        inputs += (scale.reshape(-1, 128),)

    def kernel(*refs):
        if inplace:
            layer, position, *refs, bank, query, dest, tokens, tile, rsem, wsem = refs
        else:
            *refs, query, dest = refs
        source, table, *units = refs
        angles = table[:1, :]
        c, s = angles[:, :d//2], angles[:, d//2:]
        x = source[...]

        def plane(start, count, rows, norm_row=None):
            a = x[:, start:start+count, :].reshape(b*count, d).astype(jnp.float32)
            if b*count < rows:
                a = jnp.concatenate((a, jnp.zeros((rows-b*count, d), a.dtype)))
            if norm_row is not None:
                a = a * lax.rsqrt(jnp.mean(a*a, axis=-1, keepdims=True) + eps)
                a *= table[norm_row:norm_row+1, :]
            return a

        qk = jnp.concatenate((plane(0, n_heads, mq, q_row), plane(n_heads, h, mk, k_row)))
        if interleaved:
            qk = rope_mxu128_jax(qk, c, s)
        else:
            u, v = qk[:, :d//2], qk[:, d//2:]
            qk = jnp.concatenate((u*c - v*s, u*s + v*c), axis=-1)
        query[...] = qk[:mq]
        pair = jnp.stack((qk[mq:], plane(n_heads+h, h, mk)))
        if units:
            pair = encode_kv(pair, units[0][...].reshape(2, -1)[:, :mk, None], dtype)
        else:
            pair = pair.astype(dtype)
        if not inplace:
            dest[...] = pair
            return

        tokens[...] = jnp.pad(pair, ((0, 0), (0, mk_win-mk), (0, 0)))
        p = position[0]
        # Trillium HBM tile height is 32 rows for 1-byte dtypes and 8 rows for 2-byte dtypes.
        start = pl.multiple_of(lax.div(p, jnp.int32(win)) * jnp.int32(win), win)
        window = pl.ds(start, win)
        mask = jnp.arange(win)[:, None] == (p & (win - 1))

        def patch(block_k, block_v, j, slot):
            sel = jnp.arange(win)[:, None] == j

            def pick(block):
                zeros = jnp.zeros_like(block)
                if dtype in (jnp.int8, jnp.uint8):
                    return jnp.sum(jnp.where(sel, block, zeros).astype(jnp.int32), axis=0, keepdims=True).astype(dtype)
                if dtype == jnp.bfloat16:
                    bits = lax.bitcast_convert_type(block, jnp.int16).astype(jnp.int32)
                    row_bits = jnp.sum(jnp.where(sel, bits, jnp.int32(0)), axis=0, keepdims=True).astype(jnp.int16)
                    return lax.bitcast_convert_type(row_bits, dtype)
                bits = lax.bitcast_convert_type(block, jnp.uint8).astype(jnp.int32)
                row_bits = jnp.sum(jnp.where(sel, bits, 0), axis=0, keepdims=True).astype(jnp.uint8)
                return lax.bitcast_convert_type(row_bits, dtype)

            tile[0, slot] = jnp.where(mask, pick(block_k), tile[0, slot])
            tile[1, slot] = jnp.where(mask, pick(block_v), tile[1, slot])

        def wave(chunk, n_items, block_k, block_v, t, _):
            base = t * rmw_batch
            count = rmw_batch if n_items == win else jnp.minimum(rmw_batch, n_items - base)

            def copies(slot, write):
                i = chunk + base + slot
                batch, head = lax.div(i, jnp.int32(h)), lax.rem(i, jnp.int32(h))
                for plane in (0, 1):
                    idx = (layer[0], plane, batch, head, window, slice(None))
                    buf = tile.at[plane, slot]
                    if write:
                        yield pltpu.make_async_copy(buf, dest.at[idx], wsem.at[plane, slot])
                    else:
                        yield pltpu.make_async_copy(bank.at[idx], buf, rsem.at[plane, slot])

            def start_reads(slot, _):
                for read in copies(slot, False):
                    read.start()

            def wait_and_patch(slot, _):
                for read in copies(slot, False):
                    read.wait()
                patch(block_k, block_v, base + slot, slot)

            def start_writes(slot, _):
                for write in copies(slot, True):
                    write.start()

            def wait_writes(slot, _):
                for write in copies(slot, True):
                    write.wait()

            # Drain both planes before the next wave reuses any slot.
            lax.fori_loop(0, count, start_reads, None)
            lax.fori_loop(0, count, wait_and_patch, None)
            lax.fori_loop(0, count, start_writes, None)
            lax.fori_loop(0, count, wait_writes, None)

        # Mosaic needs literal aligned VMEM starts even when the loop
        # induction variable is known to advance in whole tiles.
        for chunk in range(0, b*h, win):
            block_k = tokens[0, chunk:chunk+win, :]
            block_v = tokens[1, chunk:chunk+win, :]
            n_items = min(win, b*h-chunk)
            n_waves = (n_items + rmw_batch - 1) // rmw_batch
            lax.fori_loop(0, n_waves, partial(wave, chunk, n_items, block_k, block_v), None)

    specs = (pl.BlockSpec(),)*len(inputs)
    scratch, controls, aliases = (), (), {}
    second = jax.ShapeDtypeStruct((2, mk, d), dtype)
    out_spec = pl.BlockSpec()
    if inplace:
        win = 8 if jnp.dtype(dtype).itemsize >= 2 else 32
        rmw_batch = min(8, win)
        mk_win = mk + (-mk % win)
        controls = (layer_idx.reshape(1), pos.reshape(1))
        aliases = {len(controls)+len(inputs): 1}
        inputs += (cache,)
        out_spec = pl.BlockSpec(memory_space=pl.ANY)
        specs += (out_spec,)
        scratch = (pltpu.VMEM((2, mk_win, d), dtype), pltpu.VMEM((2, rmw_batch, win, d), dtype),
                   pltpu.SemaphoreType.DMA((2, rmw_batch)), pltpu.SemaphoreType.DMA((2, rmw_batch)))
        second = jax.ShapeDtypeStruct(cache.shape, dtype)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=len(controls), grid=(1,), in_specs=specs,
        out_specs=(pl.BlockSpec(), out_spec), scratch_shapes=scratch)
    q, result = pl.pallas_call(
        kernel, grid_spec=grid, input_output_aliases=aliases, interpret=interpret,
        out_shape=(jax.ShapeDtypeStruct((mq, d), jnp.float32), second),
        name="post_qkv_rope_kv_write",
    )(*controls, *inputs)
    q = q[:b*n_heads].reshape(b, h, n_heads//h, d)
    if not inplace:
        result = result[:, :b*h].reshape(2, b, h, d)
        if cache is not None:
            result = lax.dynamic_update_slice(cache, result[None, ..., None, :], (layer_idx, 0, 0, 0, pos, 0))
    return q, result
