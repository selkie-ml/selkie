"""Four-token sparse attention on a caller-supplied visible path."""
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

from ....contracts import require
from ....dsl import AlgebraicRuleId
from ....lower.execution_plan import IndexBudgetBinding, resolve_index_budget_window
from .flash_attn_fp8_kv import _reset, _update, default_kv_tile, flash_attn_fp8_kv
from .primitives import swar_e4m3fn_decode_jax, tile_size


def sparse_indexer_scores(index_q, index_k, lengths, *, arch="v6e", interpret=False):
    """Score completed, normalized rotary keys [B,N,128] with four query heads."""
    b, m, h, d = index_q.shape
    n = index_k.shape[1]
    if (min(b, m) < 1 or (h, d) != (4, 128) or index_k.shape != (b, n, d)
            or lengths.shape != (b, m) or not jnp.issubdtype(lengths.dtype, jnp.integer)):
        raise ValueError("invalid indexer geometry or prefix lengths")
    # Double-buffering FP32 oracle keys requires half the BF16 panel size.
    tile = min(tile_size(arch), 256 if index_k.dtype == jnp.bfloat16 else 128)
    q = jnp.pad(jnp.asarray(index_q, jnp.float32).transpose(0, 2, 1, 3),
                ((0, 0), (0, 0), (0, -m % 8), (0, 0)))
    k = jnp.pad(index_k, ((0, 0), (0, -n % tile if n else tile), (0, 0)))
    complete = jnp.pad(jnp.asarray(lengths, jnp.int32) // 4, ((0, 0), (0, -m % 8)))

    def score(query, key, count, out):
        dots = jnp.dot(query[...].reshape(32, 128), key[...].astype(jnp.float32).T,
                       precision=lax.Precision.HIGHEST)
        scores = jnp.maximum(dots, 0.).reshape(4, 8, tile).sum(axis=0) * (128 ** -0.5)
        ids = pl.program_id(2) * tile + jnp.arange(tile, dtype=jnp.int32)
        out[...] = jnp.where(ids[None, :] < count[...][:, :1], scores, -jnp.inf)

    result = pl.pallas_call(
        score, name="sparse_indexer_scores", interpret=interpret,
        grid=(b, q.shape[2] // 8, k.shape[1] // tile),
        in_specs=(pl.BlockSpec((None, 4, 8, 128), lambda i, r, c: (i, 0, r, 0)),
                  pl.BlockSpec((None, tile, 128), lambda i, r, c: (i, c, 0)),
                  pl.BlockSpec((None, 8, 128), lambda i, r, c: (i, r, 0))),
        out_specs=pl.BlockSpec((None, 8, tile), lambda i, r, c: (i, r, c)),
        out_shape=jax.ShapeDtypeStruct((b, q.shape[2], k.shape[1]), jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",) * 3),
    )(q, k, jnp.broadcast_to(complete[..., None], (*complete.shape, 128)))
    return result[:, :m, :n]


def _budget_blocks(budget):
    if type(budget) is not int or budget < 4 or budget % 4:
        raise ValueError("sparse attention budget must be a positive multiple of four")
    return budget // 4


def select_token_ids(scores, lengths, *, budget=2048):
    """Return budget + 4 slots with -1 padding. Ties favor lower block IDs."""
    limit = _budget_blocks(budget)
    complete = lengths[..., None] // 4
    eligible = jnp.arange(scores.shape[-1]) < complete
    scores = jnp.where(eligible & jnp.isfinite(scores), scores, -jnp.inf)
    scores = jnp.pad(scores, ((0, 0), (0, 0), (0, max(0, limit - scores.shape[-1]))),
                     constant_values=-jnp.inf)
    # XLA top_k breaks ties by original position. Keep the dense path in
    # natural order, including a partial block before the sparse threshold.
    _, blocks = lax.top_k(scores, limit)
    blocks = jnp.concatenate((blocks, complete), axis=-1)
    blocks = jnp.where(lengths[..., None] <= budget, jnp.arange(limit + 1), blocks)
    tokens = blocks[..., None] * 4 + jnp.arange(4)
    tokens = tokens.reshape(*lengths.shape, budget + 4)
    return jnp.where(tokens < lengths[..., None], tokens, -1).astype(jnp.int32)


def pack_sparse_kv(k, v):
    """Pack four K rows followed by four V rows per DMA unit at cache write."""
    b, s, kv, d = k.shape
    if d != 256 or k.shape != v.shape or k.dtype != v.dtype:
        raise ValueError("expected matching [B,S,KV,256] cache planes")
    count = (s + 3) // 4

    def plane(x):
        x = jnp.pad(x, ((0, 0), (0, -s % 4), (0, 0), (0, 0)))
        return x.transpose(0, 2, 1, 3).reshape(b, kv, count, 4, d)

    return jnp.concatenate((plane(k), plane(v)), axis=-2)


def _gather(source, ids, interpret):
    b, kv, count, _, d = source.shape
    m = ids.shape[1]
    # Inactive slots use in-bounds addresses. The Flash mask independently
    # excludes every invalid row, including the unwritten part of the tail.
    blocks = jnp.clip(ids[..., ::4] // 4, 0, count - 1)
    slots = blocks.shape[-1]

    def copy(selected, pair, out):
        out[...] = pair[...]

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(b, m, kv, slots),
        in_specs=(pl.BlockSpec((None, None, None, 8, d),
                               lambda i, r, h, t, selected: (i, h, selected[i, r, t], 0, 0)),),
        out_specs=pl.BlockSpec((None, None, None, None, 8, d),
                               lambda i, r, h, t, selected: (i, r, h, t, 0, 0)))
    pairs = pl.pallas_call(
        copy, grid_spec=grid, name="sparse_kv_gather", interpret=interpret,
        out_shape=jax.ShapeDtypeStruct((b, m, kv, slots, 8, d), source.dtype),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",) * 4),
    )(blocks, source)
    pairs = pairs.transpose(0, 1, 3, 4, 2, 5)
    return tuple(x.reshape(b * m, slots * 4, kv, d) for x in jnp.split(pairs, 2, axis=3))


def _sparse_panels(ids, count, bk):
    """Keep address clipping independent of visibility, including panel padding."""
    tokens = jnp.pad(ids, ((0, 0), (0, 0), (0, -ids.shape[-1] % bk)), constant_values=-1)
    blocks = jnp.clip(tokens[..., ::4] // 4, 0, count - 1)
    valid = (tokens >= 0) & (tokens < 4 * count)
    return blocks, valid.reshape(*ids.shape[:2], -1, bk)


def _sparse_gathered_attn(query, source, ids, arch, interpret):
    """Each query group owns its ordered Flash traversal and two indirect DMA panels."""
    b, kv, count, _, d = source.shape
    _, m, heads, _ = query.shape
    if (not kv or not heads or heads % kv
            or source.dtype not in (jnp.uint8, jnp.bfloat16, jnp.float32)):
        raise ValueError("invalid grouped attention layout or cache dtype")
    group = heads // kv
    bq = min((group + 7) // 8 * 8, tile_size(arch) // 2,
             64 if source.dtype == jnp.float32 else 128)
    bk = default_kv_tile(arch, source.dtype, ids.shape[-1])
    blocks, valid = _sparse_panels(ids, count, bk)
    panels, units = valid.shape[2], bk // 4
    q = query.reshape(b, m, kv, group, d)
    q = jnp.pad(q, ((0, 0), (0, 0), (0, 0), (0, -group % bq), (0, 0)))
    mask = jnp.broadcast_to(valid[..., None, :], (b, m, panels, 8, bk)).astype(jnp.int32)

    def kernel(selected, q_ref, cache, visible, out, maximum, mass, numerator, buf, sem):
        i, r, h = (pl.program_id(axis) for axis in range(3))

        def transfer(t, wait):
            # One byte-counting semaphore per panel. Retire every descriptor
            # before reading any of the panel, irrespective of completion order.
            slot = t & 1

            def block(u, _):
                index = selected[i, r, t * units + u]
                op = pltpu.make_async_copy(cache.at[i, h, index], buf.at[slot, u], sem.at[slot])
                op.wait() if wait else op.start()

            lax.fori_loop(0, units, block, None)

        transfer(jnp.int32(0), False)
        _reset(maximum, mass, numerator)

        def visit(t, _):
            transfer(t, True)

            @pl.when(t + 1 < panels)
            def prefetch():
                transfer(t + 1, False)

            pairs = buf[t & 1].reshape(units // 2, 2, 8, d)
            # Widen before slicing four sublanes, and join adjacent blocks
            # before flattening. Both reshapes preserve whole 8-row tiles.
            fp8 = source.dtype == jnp.uint8
            pairs = swar_e4m3fn_decode_jax(pairs) if fp8 else pairs.astype(jnp.float32)

            def plane(start):
                a, b = (pairs[:, side, start:start+4, :] for side in (0, 1))
                return jnp.concatenate((a, b), axis=1).reshape(bk, d)

            keys, values = plane(0), plane(4)
            if fp8:
                keys, values = keys * (1. / 16), values * (1. / 32)
            _update(q_ref, keys, values, visible[t, :, :][:1] != 0, maximum, mass, numerator)

        lax.fori_loop(0, panels, visit, None)
        total = mass[...][:, :1]
        out[...] = numerator[...] / jnp.where(total == 0., 1., total)

    spec = pl.BlockSpec((None, None, None, bq, d), lambda i, r, h, g, sel: (i, r, h, g, 0))
    stat = pltpu.VMEM((bq, 128), jnp.float32)
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(b, m, kv, q.shape[3] // bq),
        in_specs=(spec, pl.BlockSpec(memory_space=pl.ANY),
                  pl.BlockSpec((None, None, panels, 8, bk), lambda i, r, h, g, sel: (i, r, 0, 0, 0))),
        out_specs=spec,
        scratch_shapes=(stat, stat, pltpu.VMEM((bq, d), jnp.float32),
                        pltpu.VMEM((2, units, 8, d), source.dtype), pltpu.SemaphoreType.DMA((2,))))
    result = pl.pallas_call(
        kernel, grid_spec=grid, name="sparse_gathered_attn", interpret=interpret,
        out_shape=jax.ShapeDtypeStruct(q.shape, jnp.float32),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",) * 4),
    )(blocks, q, source, mask)
    return result[:, :, :, :group].reshape(query.shape)


def validate_index_budget(binding):
    require(isinstance(binding, IndexBudgetBinding)
            and binding.rule_id == AlgebraicRuleId.INDEX_BUDGET.value, "invalid index binding")
    start, rows, mask = binding.active_start, binding.active_rows, binding.demand_mask
    require(all(type(x) is int and x >= 0 for x in (start, rows, mask, binding.budget, binding.capacity))
            and 0 < binding.budget < 2**32 and binding.budget % 4 == 0
            and (binding.capacity == 0) == (rows == 0)
            and start + rows < 2**32 and binding.zero_dispatch is (rows == 0)
            and mask.bit_count() == rows and (not rows or (
                mask.bit_length() == start + rows and (mask & -mask).bit_length() == start + 1)),
            "invalid index budget demand")


def require_index_prefix(binding, prefix):
    if prefix is None and not binding.zero_dispatch:
        raise ValueError("prefix is required to reconstruct the dense budget cutoff when zero_dispatch is False")


def _index_window(binding, budget, prefix, t):
    """Demand can narrow the suffix to a contiguous observable interval."""
    validate_index_budget(binding)
    require(budget in (None, binding.budget), "index budget mismatch")
    start, rows = binding.active_start, binding.active_rows
    require_index_prefix(binding, prefix)
    if prefix is None:
        # Only a zero-dispatch binding records the cutoff itself in start.
        dense_end = start
    else:
        window = resolve_index_budget_window(binding.budget, prefix, t)
        require(start >= window.active_start if rows else start == window.active_start,
                "index demand precedes budget threshold")
        dense_end = window.active_start
    require(not rows or start + rows <= t, "index demand outside query bucket")
    return start, rows, dense_end


def sparse_indexer_attn(q_and_gate, k, v, index_q, index_k, lengths, *,
                        budget=None, prefix=None, index_budget=None, arch="v6e", interpret=False,
                        fuse_gather=True):
    """Attend over a packed prefix per query and return (gated output, token IDs).

    Q and K are post-norm, post-RoPE. The caller supplies rotary pooled index
    keys and contiguous KV paths. Each query head has its own [Q,gate] pair.
    Pass a prepacked cache [B,KV,blocks,8,256] as k and v=None to gather
    only selected blocks without repacking the full context on each call.
    Set fuse_gather=False to materialize the selected KV planes for comparison.

    A static prefix enables compact ranking and is required for a nonempty
    IndexBudgetBinding because demand may start after the dense cutoff. Only the
    demanded slice of index_q is needed (or pass None for both indices when
    zero-dispatch). Runtime lengths of zero denote unused query slots.
    """
    b, m = q_and_gate.shape[:2]
    compact = index_budget is not None or prefix is not None
    if index_budget is not None:
        start, active, dense_end = _index_window(index_budget, budget, prefix, m)
        budget = index_budget.budget
    else:
        budget = 2048 if budget is None else budget
        start, active = 0, m
        if compact:
            start, active, _ = resolve_index_budget_window(budget, prefix, m)
        dense_end = start
    _budget_blocks(budget)

    # Bound the cache before packing. The index planes are entirely optional
    # for an under-budget path, including a large preallocated KV bucket.
    s = k.shape[1] if v is not None else k.shape[2] * 4
    sparse_cache = s > budget
    if prefix is not None:
        s = min(s, prefix + m)
    if compact and not active:
        s = min(s, budget)
    if compact:
        if v is None:
            k = k[:, :, :(s + 3) // 4]
        else:
            k, v = k[:, :s], v[:, :s]
    source = pack_sparse_kv(k, v) if v is not None else k
    b, kv, count, rows, d = source.shape
    # A packed cache may include one incomplete block without a pooled key.
    if not compact or (active and s > budget):
        if v is None:
            s = min(s, 4 * index_k.shape[1] + 3)
        if (index_k.shape[1] < count - 1 or index_k.shape[1] < s // 4
                or index_k.shape[0] != b
                or index_q.shape[:2] not in ((b, m), (b, active))):
            raise ValueError("invalid sparse index planes")
    if (d != 256 or rows != 8 or s <= 0
            or q_and_gate.shape[:2] != (b, m) or q_and_gate.ndim not in (3, 4)
            or q_and_gate.ndim == 4 and q_and_gate.shape[-1] != 2*d):
        raise ValueError("invalid packed sparse attention layout")
    pairs = q_and_gate.reshape(b, m, -1, 2*d)
    q, gate = pairs[..., :d], pairs[..., d:]
    if not isinstance(lengths, jax.Array):
        raw_l = np.asarray(lengths)
        if raw_l.shape != (b, m) or raw_l.dtype.kind not in "iu":
            raise ValueError("expected integer [B,M] lengths")
        if raw_l.itemsize < 4:
            raw_l = raw_l.astype(np.int32)
        lengths = jnp.asarray(np.clip(raw_l, 0, s), dtype=jnp.int32)
    else:
        if lengths.shape != (b, m) or not jnp.issubdtype(lengths.dtype, jnp.integer):
            raise ValueError("expected integer [B,M] lengths")
        if lengths.dtype.itemsize < 4:
            lengths = lengths.astype(jnp.int32)
        lengths = jnp.clip(lengths, 0, s).astype(jnp.int32)

    def dense(query, visible):
        slots = jnp.arange(budget + 4, dtype=jnp.int32)
        ids = jnp.where(slots < visible[..., None], slots, -1)
        blocks = min(count, budget // 4)
        keys, values = (x.reshape(b, kv, blocks * 4, d).transpose(0, 2, 1, 3)
                        for x in jnp.split(source[:, :, :blocks], 2, axis=3))
        # Match the per-query Flash tile of the ranked path while sharing
        # the prefix cache across all queries, without a broadcast KV buffer.
        tile_q = ((query.shape[2] // kv + 7) // 8 * 8) if sparse_cache else None
        tile_kv = default_kv_tile(arch, keys.dtype, budget + 4) if sparse_cache else None
        return flash_attn_fp8_kv(query, keys, values, ids[..., :blocks*4] >= 0,
                                 arch=arch, interpret=interpret, tile_q=tile_q, tile_kv=tile_kv), ids

    if compact:
        # A certificate can leave unobservable rows between the dense prefix
        # and its first demanded rank, or after the last rank. Mask gates too.
        positions = jnp.arange(m)
        live = ((positions < min(dense_end, m)) & (lengths <= budget)) | (
            (positions >= min(start, m)) & (positions < min(start + active, m)))
        lengths = jnp.where(live, lengths, 0)
        q = jnp.where(lengths[..., None, None] > 0, q, 0.)
    if s <= budget:
        out, ids = dense(q, lengths)
    else:
        stop = start + active
        visible = lengths[:, start:stop]
        query = q[:, start:stop]

        def ranked():
            iq, ik = index_q, index_k
            if compact:
                # Slice before scoring and neutralize unused lanes of mixed tiles.
                if iq.shape[1] == m:
                    iq = iq[:, start:stop]
                ranks = visible > budget
                iq = jnp.where(ranks[..., None, None], iq, 0.)
                complete = jnp.max(jnp.where(ranks, visible // 4, 0), axis=1)
                ik = jnp.where((jnp.arange(s // 4) < complete[:, None])[..., None],
                               ik[:, :s // 4], 0.)
            scores = sparse_indexer_scores(iq, ik, visible, arch=arch, interpret=interpret)
            ids = select_token_ids(scores, visible, budget=budget)
            if fuse_gather:
                return _sparse_gathered_attn(query, source, ids, arch, interpret), ids
            keys, values = _gather(source, ids, interpret)
            out = flash_attn_fp8_kv(query.reshape(b*active, 1, -1, d), keys, values,
                                    ids.reshape(b*active, 1, -1) >= 0, arch=arch, interpret=interpret)
            return out.reshape(query.shape), ids

        if compact:
            # A runtime tail consisting entirely of padding needs no launches.
            def empty():
                return (jnp.zeros(query.shape, jnp.float32),
                        jnp.full((b, active, budget + 4), -1, jnp.int32))

            out, ids = lax.cond(jnp.any(visible > 0), ranked, empty)
        else:
            out, ids = ranked()
        if start:
            head, head_ids = dense(q[:, :start], lengths[:, :start])
            out = jnp.concatenate((head, out), axis=1)
            ids = jnp.concatenate((head_ids, ids), axis=1)
        if stop < m:
            out = jnp.pad(out, ((0, 0), (0, m-stop), (0, 0), (0, 0)))
            ids = jnp.pad(ids, ((0, 0), (0, m-stop), (0, 0)), constant_values=-1)
    gate = jnp.where(lengths[..., None, None] > 0, gate.astype(jnp.float32), 0.)
    return out.reshape(q.shape) * jax.nn.sigmoid(gate), ids
