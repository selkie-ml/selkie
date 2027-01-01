"""Single-chip BF16 projection with independent activation and weight DMA rings."""
from ...contracts import require
from ...lower.tpu_schedule import dma_dense_vmem_bytes


def dma_ring(total, rings, consume, initial):
    """Each (depth, descriptor) owns its semaphores. The last waits drain the tail."""
    from jax import lax
    from jax.experimental import pallas as pl
    import jax.numpy as jnp

    for depth, copy in rings:
        def prime(i, _):
            copy(i, i).start()
        lax.fori_loop(0, jnp.minimum(total, depth), prime, None)

    def step(i, state):
        for depth, copy in rings:
            copy(i, i & (depth - 1)).wait()
        state = consume(i, state)
        for depth, copy in rings:
            @pl.when(i + depth < total)
            def refill():
                copy(i + depth, i & (depth - 1)).start()
        return state

    return lax.fori_loop(0, total, step, initial)


def build_dma_dense(*, dma_slots, tile_m=8, tile_n=256, tile_k=256, buffers=2,
                    vmem_limit_bytes=16 << 20, interpret=False, fp32_activations=False, dense_shape=None):
    """Bind static geometry without loading an SDK. Operands are [M,K] and [N,K]."""
    tm, tn, tk = tile_m, tile_n, tile_k
    require(all(type(v) is int for v in (tm, tn, tk, buffers, dma_slots, vmem_limit_bytes))
            and dma_slots in (2, 4) and buffers in (1, 2)
            and tm in (8, 128, 256) and tn == tk == 256, "unsupported DMA dense geometry")
    live = dma_dense_vmem_bytes(tm, tn, tk, buffers, dma_slots, fp32_activations=fp32_activations)
    require(live < vmem_limit_bytes <= 48 << 20,
            "DMA dense VMEM overflow")

    def dense(x, weights):
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        m, k = x.shape
        n, wk = weights.shape
        require(dense_shape is None or (m, n, k) == dense_shape, "DMA operands disagree with launch")
        dtype = jnp.float32 if fp32_activations else jnp.bfloat16
        require(min(m, k, n) > 0 and k == wk and not k % tk and not n % tn
                and x.dtype == dtype and weights.dtype == jnp.bfloat16, "unsupported DMA dense operands")
        mp = m + (-m % tm)

        def kernel(lhs, rhs, out, a, w, sa, sw):
            row, col = pl.program_id(0)*tm, pl.program_id(1)*tn

            def load_a(i, slot):
                src = lhs.at[pl.ds(row, tm), pl.ds(i*tk, tk)]
                return pltpu.make_async_copy(src, a.at[slot], sa.at[slot])

            def load_w(i, slot):
                src = rhs.at[pl.ds(col, tn), pl.ds(i*tk, tk)]
                return pltpu.make_async_copy(src, w.at[slot], sw.at[slot])

            def dot(i, acc):
                return acc + jax.lax.dot_general(
                    a[i & (buffers-1)], w[i & (dma_slots-1)].astype(dtype), (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32)

            acc = dma_ring(k//tk, ((buffers, load_a), (dma_slots, load_w)), dot,
                           jnp.zeros((tm, tn), jnp.float32))
            out[...] = acc.astype(dtype)

        hbm = pl.BlockSpec(memory_space=pl.ANY)
        call = pl.pallas_call(
            kernel, grid=(mp//tm, n//tn), in_specs=(hbm, hbm),
            out_specs=pl.BlockSpec((tm, tn), lambda i, j: (i, j)),
            out_shape=jax.ShapeDtypeStruct((mp, n), dtype),
            scratch_shapes=(pltpu.VMEM((buffers, tm, tk), dtype),
                            pltpu.VMEM((dma_slots, tn, tk), jnp.bfloat16),
                            pltpu.SemaphoreType.DMA((buffers,)), pltpu.SemaphoreType.DMA((dma_slots,))),
            compiler_params=pltpu.CompilerParams(vmem_limit_bytes=vmem_limit_bytes),
            interpret=interpret)
        return call(jnp.pad(x, ((0, mp-m), (0, 0))), weights)[:m]

    return dense
