"""Shared MXU rotation for offline source generation and Pallas execution."""


def rope_mxu128(x, cos, sin, width, lax, jnp):
    # Build the signed permutations in the kernel without captured arrays.
    r = lax.iota(jnp.int32, 128)[:, None]
    c = lax.iota(jnp.int32, 128)[None, :]
    swap = ((r ^ 1) == c).astype(jnp.bfloat16)
    # Lane numbers are nonnegative. A shift avoids signed floor division
    # and its device-specific sign lowering during offline export.
    half = c >> 1
    select = jnp.concatenate((r == half, r - 64 == half), axis=1)
    sign = jnp.where((c & 1) == 1, 1.0, -1.0)
    repeat = select.astype(jnp.bfloat16)
    signed = jnp.where(select, jnp.concatenate((sign, sign), axis=1), 0.).astype(jnp.bfloat16)

    def dm3(a, weights):
        # Each column selects one lane. Carry the two rounding residuals
        # through the same permutation and accumulate in float32.
        a = a.reshape(-1, 128)
        h0 = a.astype(jnp.bfloat16)
        residual = a - h0.astype(jnp.float32)
        h1 = residual.astype(jnp.bfloat16)
        h2 = (residual - h1.astype(jnp.float32)).astype(jnp.bfloat16)

        def dot(t):
            return lax.dot_general(t, weights, (((1,), (0,)), ((), ())),
                                   precision=lax.Precision.DEFAULT,
                                   preferred_element_type=jnp.float32)
        return (dot(h0) + dot(h1) + dot(h2)).reshape(x.shape[:-1] + (width,))

    swapped = dm3(x, swap)
    return x * dm3(cos, repeat) + swapped * dm3(sin, signed)
