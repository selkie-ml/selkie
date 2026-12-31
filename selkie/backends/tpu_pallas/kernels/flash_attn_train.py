"""Causal GQA training with independent query and KV gradient owners."""


def flash_train_live_bytes(qt, kt, dim):
    """Bound live score/probability/gradient tiles and double buffers."""
    return 24*qt*kt + 16*(qt+kt)*(dim + (-dim % 128)) + 128*qt


def flash_attn_train(q, k, v, *, window=None, q_tile=128, k_tile=128,
                     bf16_matmul=True, interpret=False, native_bf16=False, preclean_bwd=False,
                     block_q=None, block_kv=None, block_q_dq=None, block_kv_dq=None,
                     block_q_dkv=None, block_kv_dkv=None):
    """Return FP32 [B,H,T,D] attention, or native BF16 for fast BF16 inputs.

    Pad sequence and channel tails independently. Each program streams only
    its intersecting band. The transpose visits that same band in reverse
    ownership order, accumulating all query heads for one KV tile locally.
    bf16_matmul accepts "bf16_fast" (one MXU pass and BF16 carriers),
    "bf16_comp" (True) or "fp32" (False). All reductions stay FP32.
    block_q and block_kv override the forward tiles. Both backward owners
    inherit them unless independently tuned.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    b, h, t, dim = q.shape
    kv = k.shape[1]
    if (min(b, h, kv, t, dim) < 1 or h % kv or k.shape != (b, kv, t, dim)
            or v.shape != k.shape or any(x.dtype not in (jnp.float32, jnp.bfloat16) for x in (q, k, v))):
        raise ValueError("expected matching FP32/BF16 grouped attention heads")
    qt = q_tile if block_q is None else block_q
    kt = k_tile if block_kv is None else block_kv
    forward_tiles = qt, kt
    dq_tiles = (qt if block_q_dq is None else block_q_dq, kt if block_kv_dq is None else block_kv_dq)
    dkv_tiles = (qt if block_q_dkv is None else block_q_dkv, kt if block_kv_dkv is None else block_kv_dkv)
    if any(type(n) is not int or n <= 0 or n % 128 for n in (qt, kt, *dq_tiles, *dkv_tiles)):
        raise ValueError("attention tiles must be positive multiples of 128")
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("expected positive window")
    window = min(window or t, t)
    group = h // kv
    d = dim + (-dim % 128)
    fp = jnp.float32
    if bf16_matmul not in (True, False, "bf16_fast", "bf16_fast_exp", "bf16_comp", "fp32"):
        raise ValueError("invalid attention matmul mode")
    fast = bf16_matmul in ("bf16_fast", "bf16_fast_exp")
    base2 = bf16_matmul == "bf16_fast"
    carrier = jnp.bfloat16 if fast else fp
    scale = dim ** -0.5
    log2e = 1.4426950408889634
    score_scale = scale * log2e if base2 else scale
    exponential = jnp.exp2 if base2 else jnp.exp
    if native_bf16 and (not fast or any(x.dtype != carrier for x in (q, k, v))):
        raise ValueError("native BF16 requires fast BF16 inputs")
    io_dtype = carrier if native_bf16 else fp
    live_bytes = max(flash_train_live_bytes(a, c, dim) for a, c in ((qt, kt), dq_tiles, dkv_tiles))
    if live_bytes >= 48 << 20:
        raise ValueError("attention tiles exceed VMEM budget")

    def pad(x, tile):
        x = x.astype(io_dtype)
        if t % tile == 0 and d == dim:
            return x
        return jnp.pad(x, ((0, 0), (0, 0), (0, -t % tile), (0, d-dim)))

    def dot(a, w):
        if bf16_matmul in (False, "fp32"):
            return jnp.dot(a, w, precision=lax.Precision.HIGHEST, preferred_element_type=fp)

        def mxu(x, y):
            return jnp.dot(x, y, precision=lax.Precision.DEFAULT, preferred_element_type=fp)

        # Retain the first residual of both operands. Plain BF16 rounding
        # alone can exceed the gradient error budget even for unit inputs.
        ah, wh = a.astype(jnp.bfloat16), w.astype(jnp.bfloat16)
        if fast:
            return mxu(ah, wh)
        al = (a - ah.astype(fp)).astype(jnp.bfloat16)
        wl = (w - wh.astype(fp)).astype(jnp.bfloat16)
        return (mxu(al, wh) + mxu(ah, wl)) + mxu(ah, wh)

    def clean(key, value):
        finite = (jnp.abs(key) < jnp.inf) & (jnp.abs(value) < jnp.inf)
        bad = jnp.max((~finite).astype(jnp.int32), axis=1, keepdims=True)
        return jnp.where(bad != 0, 0., key), jnp.where(bad != 0, 0., value), bad

    def visible(i, j, qt, kt):
        row = i*qt + jnp.arange(qt, dtype=jnp.int32)[:, None]
        col = j*kt + jnp.arange(kt, dtype=jnp.int32)[None, :]
        return (row < t) & (col <= row) & (row - col < window)

    def scores(query, key, live):
        return jnp.where(live, dot(query, key.T) * score_scale, -jnp.inf)

    # Pack scalar stats across lanes for DMA. Only one copy of LSE survives
    # the forward call. The other seven rows are alignment padding.
    def pack_stat(x):
        return jnp.broadcast_to(x, (x.shape[0], 128)).T[:8, :]

    def stat(x):
        return jnp.broadcast_to(x[:1, :], (128, x.shape[1])).T[:, :1]

    def replay(query, key, value, do, live, lse, delta):
        safe = (lse > -jnp.inf) & (lse < jnp.inf)
        p = exponential(scores(query, key, live & safe) - jnp.where(safe, lse, 0.))
        ds = p * (dot(do, value.T) - delta) * scale
        return p, ds

    def stream(first, end, sources, buffers, sems, visit, initial):
        """Two independent slots per operand. The interpreter uses resident refs."""
        if interpret:
            def step(index, state):
                return visit(index, state, *(ref[idx] for ref, idx in sources(index)))
            return lax.fori_loop(first, end, step, initial)

        def copies(index):
            s = index & 1
            return [pltpu.make_async_copy(ref.at[idx], buf.at[s], sem.at[s])
                    for (ref, idx), buf, sem in zip(sources(index), buffers, sems)]

        @pl.when(first < end)
        def begin():
            for op in copies(first):
                op.start()

        def step(index, state):
            @pl.when(index + 1 < end)
            def prefetch():
                for op in copies(index+1):
                    op.start()

            for op in copies(index):
                op.wait()
            return visit(index, state, *(buf[index & 1] for buf in buffers))

        return lax.fori_loop(first, end, step, initial)

    def scratch(*shapes):
        if interpret:
            return ()
        return (tuple(pltpu.VMEM((2, *s), carrier if i < 2 else fp) for i, s in enumerate(shapes))
                + tuple(pltpu.SemaphoreType.DMA((2,)) for _ in shapes))

    def source(x):
        if interpret:
            return pl.BlockSpec(x.shape, lambda *_: (0,)*x.ndim)
        return pl.BlockSpec(memory_space=pl.ANY)

    limit = min(48 << 20, max(16 << 20, live_bytes + (4 << 20)))
    compiler = pltpu.CompilerParams(dimension_semantics=("parallel",)*3, vmem_limit_bytes=limit)

    def query_pass(x, key, value, *backward):
        grad = bool(backward)
        qt, kt = dq_tiles if grad else forward_tiles
        nq, nk = x.shape[2]//qt, key.shape[2]//kt
        qspec = pl.BlockSpec((None, None, qt, d), lambda i, a, r: (i, a, r, 0))
        statspec = pl.BlockSpec((None, None, 8, qt), lambda i, a, r: (i, a, 0, r))
        qout = jax.ShapeDtypeStruct(x.shape, io_dtype)
        forward_out = jax.ShapeDtypeStruct(x.shape, carrier)
        sout = jax.ShapeDtypeStruct((b, h, 8, nq*qt), fp)
        keys, values = (a.reshape(b, kv, nk, kt, d) for a in (key, value))

        def kernel(qr, kr, vr, *refs):
            batch, head, i = (pl.program_id(n) for n in range(3))
            owner = lax.div(head, jnp.int32(group))
            first = lax.div(jnp.maximum(i*qt-window+1, 0), jnp.int32(kt))
            end = jnp.minimum(nk, lax.div((i+1)*qt+kt-1, jnp.int32(kt)))
            query = qr[...]
            if grad:
                dr, lr, rr, out, *tmp = refs
                do, lse, delta = dr[...], stat(lr[...]), stat(rr[...])
            else:
                out, logsum, *tmp = refs

            def sources(j):
                return ((kr, (batch, owner, j)), (vr, (batch, owner, j)))

            def visit(j, state, key, value):
                if not (grad and preclean_bwd):
                    key, value, invalid = clean(key, value)
                live = visible(i, j, qt, kt)
                if grad:
                    _, ds = replay(query, key, value, do, live, lse, delta)
                    return state + dot(ds, key)
                acc, peak, mass, bad = state
                score = scores(query, key, live)
                maximum = jnp.maximum(peak, jnp.max(score, axis=1, keepdims=True))
                origin = jnp.where(maximum == -jnp.inf, 0., maximum)
                factor = exponential(peak-origin)
                p = exponential(score-origin)
                # Transpose full MXU tiles rather than a singleton lane.
                invalid = jnp.broadcast_to(invalid, (kt, 128)).T[:1, :]
                selected = jnp.max(jnp.where(live, invalid, 0), axis=1, keepdims=True)
                return (acc*factor + dot(p, value), maximum,
                        mass*factor + jnp.sum(p, axis=1, keepdims=True), jnp.maximum(bad, selected))

            init = jnp.zeros((qt, d), fp)
            if not grad:
                init = (init, jnp.full((qt, 1), -jnp.inf, fp), jnp.zeros((qt, 1), fp),
                        jnp.zeros((qt, 1), jnp.int32))
            result = stream(first, end, sources, tmp[:2], tmp[2:], visit, init)
            if grad:
                out[...] = jnp.where(lse != lse, jnp.nan, result).astype(io_dtype)
            else:
                acc, peak, mass, bad = result
                denom = jnp.where(mass == 0, 1., mass)
                out[...] = jnp.where(bad != 0, jnp.nan, acc / denom).astype(carrier)
                # The fast replay consumes base-2 LSE. dS still uses the
                # natural softmax derivative and the original scale.
                log_mass = jnp.log(denom)
                ls = peak + (log_mass*log2e if base2 else log_mass)
                logsum[...] = pack_stat(jnp.where(bad != 0, jnp.nan, ls))

        return pl.pallas_call(
            kernel, grid=(b, h, nq), name="flash_train_dq" if grad else "flash_train_fwd",
            in_specs=(qspec, source(keys), source(values)) + ((qspec, statspec, statspec) if grad else ()),
            out_specs=qspec if grad else (qspec, statspec), out_shape=qout if grad else (forward_out, sout),
            scratch_shapes=scratch((kt, d), (kt, d)), compiler_params=compiler, interpret=interpret,
        )(x, keys, values, *backward)

    def kv_pass(x, key, value, do, lse, delta):
        qt, kt = dkv_tiles
        nq, nk = x.shape[2]//qt, key.shape[2]//kt
        kspec = pl.BlockSpec((None, None, kt, d), lambda i, a, r: (i, a, r, 0))
        kout = jax.ShapeDtypeStruct(key.shape, io_dtype)
        qrows, drows = (a.reshape(b, h, nq, qt, d) for a in (x, do))
        stats = jnp.concatenate((lse, delta), axis=2).reshape(b, h, 16, nq, qt).swapaxes(2, 3)

        def kernel(kr, vr, qr, dr, sr, dk, dv, *tmp):
            batch, owner, j = (pl.program_id(n) for n in range(3))
            key, value = kr[...], vr[...]
            if not preclean_bwd:
                key, value, _ = clean(key, value)
            first = lax.div(j*kt, jnp.int32(qt))
            end = jnp.minimum(nq, lax.div((j+1)*kt+window-2+qt, jnp.int32(qt)))

            def sources(index):
                idx = (batch, owner*group + lax.rem(index, jnp.int32(group)),
                       lax.div(index, jnp.int32(group)))
                return ((qr, idx), (dr, idx), (sr, idx))

            def visit(index, state, query, dy, pair):
                ak, av, bad = state
                live = visible(lax.div(index, jnp.int32(group)), j, qt, kt)
                ls = stat(pair[:8])
                p, ds = replay(query, key, value, dy, live, ls, stat(pair[8:]))
                poison = jnp.max((live & (ls != ls)).astype(jnp.int32).T, axis=1, keepdims=True)
                return ak + dot(ds.T, query), av + dot(p.T, dy), jnp.maximum(bad, poison)

            zero = jnp.zeros((kt, d), fp)
            ak, av, bad = stream(first*group, end*group, sources, tmp[:3], tmp[3:], visit,
                                 (zero, zero, jnp.zeros((kt, 1), jnp.int32)))
            dk[...] = jnp.where(bad != 0, jnp.nan, ak).astype(io_dtype)
            dv[...] = jnp.where(bad != 0, jnp.nan, av).astype(io_dtype)

        return pl.pallas_call(
            kernel, grid=(b, kv, nk), name="flash_train_dkv",
            in_specs=(kspec, kspec, source(qrows), source(drows), source(stats)),
            out_specs=(kspec, kspec), out_shape=(kout, kout),
            scratch_shapes=scratch((qt, d), (qt, d), (16, qt)),
            compiler_params=compiler, interpret=interpret,
        )(key, value, qrows, drows, stats)

    def forward(x, key, value):
        x, key, value = (a.astype(carrier) for a in (x, key, value))
        out, ls = query_pass(x, key, value)
        return out.astype(io_dtype), (x, key, value, out, ls[:, :, 0])

    def backward(saved, dy):
        x, key, value, out, ls = saved
        if preclean_bwd:
            # Forward LSE already marks every query that saw a poisoned row.
            # Sanitize once for both owners instead of reducing each replay.
            valid = jnp.isfinite(key) & jnp.isfinite(value)
            key, value = jnp.where(valid, key, 0.), jnp.where(valid, value, 0.)
        # A poisoned row contributes only to keys in its own live band.
        dy = jnp.where(jnp.isnan(ls[..., None]), 0., dy).astype(carrier)
        clean_out = jnp.where(jnp.isnan(ls[..., None]), 0., out)
        delta = jnp.sum(dy.astype(fp)*clean_out.astype(fp), axis=-1, dtype=fp)
        def resize(a, length, fill=0.):
            if a.shape[2] >= length:
                return a[:, :, :length]
            pads = [(0, 0)] * a.ndim
            pads[2] = (0, length-a.shape[2])
            return jnp.pad(a, pads, constant_values=fill)

        def operands(tiles):
            qlen, klen = (t + (-t % n) for n in tiles)
            stats = (jnp.broadcast_to(a[:, :, None, :], (b, h, 8, qlen))
                     for a in (resize(ls, qlen, -jnp.inf), resize(delta, qlen)))
            return resize(x, qlen), resize(key, klen), resize(value, klen), resize(dy, qlen), *stats

        dq = query_pass(*operands(dq_tiles))
        dk, dv = kv_pass(*operands(dkv_tiles))
        return resize(dq, x.shape[2]), resize(dk, key.shape[2]), resize(dv, value.shape[2])

    @jax.custom_vjp
    def apply(x, key, value):
        return forward(x, key, value)[0]

    apply.defvjp(forward, backward)
    return apply(pad(q, qt), pad(k, kt), pad(v, kt))[:, :, :t, :dim]
