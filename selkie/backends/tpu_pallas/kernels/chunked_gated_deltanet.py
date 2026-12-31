"""Gated DeltaNet with normalized pre-repeat queries/keys and [Dv,Dk] state."""
import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np

from .primitives import tile_size

_C, _D = 64, 128
_FP = jnp.float32


def _mm(a, b):
    return jnp.matmul(a, b, precision=lax.Precision.HIGHEST)


@jax.jit
def _prepare_wy(q, k, v, log_decay, beta):
    """Compile the independent triangular solves outside the resident scan."""
    prefix = jnp.cumsum(log_decay, axis=-2)
    gain = jnp.exp(prefix)
    i, j = jnp.arange(_C)[:, None], jnp.arange(_C)[None, :]
    # Sum each valid interval directly. A reset of -inf must not induce
    # (-inf)-(-inf) in later rows, nor erase small decays after a large one.
    intervals = jnp.cumsum(jnp.where(i > j, log_decay, 0.), axis=-2)
    decay = jnp.exp(jnp.where(i >= j, intervals, -jnp.inf))
    lower = jnp.tril(beta * decay * _mm(k, k.mT), -1)
    rhs = beta * jnp.concatenate((v, gain*k), axis=-1)
    solved = lax.linalg.triangular_solve(lower, rhs, left_side=True, lower=True, unit_diagonal=True)
    u, w = jnp.split(solved, [v.shape[-1]], axis=-1)
    end_k = k * decay[..., -1:, :].mT
    if q is None:
        return u, w, end_k, gain[..., -1:, :]
    qk = jnp.where(i >= j, decay * _mm(q, k.mT), 0.)
    return u, w, gain*q, qk, end_k, gain[..., -1:, :]


def _inputs(state, q, k, v, log_decay, beta, arch):
    tile_size(arch)
    b, hv, dv, dk = state.shape
    _, m, hk, _ = q.shape
    if (min(b, hv, dv, dk, m, hk) < 1 or max(dv, dk) > _D or hv % hk
            or q.shape != (b, m, hk, dk) or q.shape != k.shape
            or v.shape != (b, m, hv, dv) or log_decay.shape != (b, m, hv)
            or beta.shape != log_decay.shape):
        raise ValueError("expected [B,M,H,D] vectors and [B,Hv,Dv,Dk] state with D <= 128")
    return tuple(jnp.asarray(x, _FP) for x in (state, q, k, v, log_decay, beta))


def _pad(x, rows, cols=_D):
    return jnp.pad(x, [(0, 0)]*(x.ndim-2) + [(0, rows-x.shape[-2]), (0, cols-x.shape[-1])])


def chunked_gated_deltanet(state, q, k, v, log_decay, beta, *, arch="v6e", interpret=False,
                           final_state_only: bool = False):
    """Return [B,M,Hv,Dv] output and final state for a causal prefill.

    With static final_state_only=True, only the query shape is checked and
    the result is (None, final).
    """
    if type(final_state_only) is not bool:
        raise ValueError("final_state_only must be a static boolean")
    if final_state_only:
        if q.shape != k.shape:
            raise ValueError("expected matching query and key shapes")
        # Reuse the key for input validation without reading or casting query data.
        q = k = jnp.asarray(k, _FP)
    state, q, k, v, log_decay, beta = _inputs(state, q, k, v, log_decay, beta, arch)
    b, hv, dv, dk = state.shape
    m, hk = q.shape[1:3]
    chunks = (m + _C-1) // _C
    group = 4 if arch == "v6e" else 2
    if hv % group:
        group = 1

    def split(x):
        x = x.transpose(0, 2, 1, 3)
        x = _pad(x, chunks*_C, x.shape[-1])
        return x.reshape(b, x.shape[1], chunks, _C, x.shape[-1])

    # A padded row has zero innovation and log decay zero, so it leaves S unchanged.
    inputs = (jnp.repeat(split(k), hv//hk, axis=1), split(v),
              split(log_decay[..., None]), split(beta[..., None]))
    queries = None if final_state_only else jnp.repeat(split(q), hv//hk, axis=1)
    *terms, gain = _prepare_wy(queries, *inputs)
    panels = tuple(_pad(x, _C) for x in terms)
    gain = jnp.broadcast_to(gain, (b, hv, chunks, 8, _D))

    def advance(initial, u, w, end_k, end_gain, final, working):
        p = pl.program_id(3)

        @pl.when(p == 0)
        def reset():
            working[...] = initial[...]

        s = working[...]
        innovation = u[...] - _mm(w[...], s.T)
        working[...] = end_gain[...][:1, :1]*s + _mm(innovation.T, end_k[...])

        @pl.when(p == chunks-1)
        def publish():
            final[...] = working[...]

        return s, innovation

    def state_kernel(initial, u, w, end_k, end_gain, final, working):
        advance(initial, u, w, end_k, end_gain, final, working)

    def kernel(initial, u, w, q0, qk, end_k, end_gain, y, final, working):
        s, innovation = advance(initial, u, w, end_k, end_gain, final, working)
        # A zero upper triangle cannot mask a NaN in the right operand of
        # a dense dot. Propagate nonfinite innovations only along causal edges.
        finite = jnp.isfinite(innovation)
        rows = jnp.arange(_C)
        causal = rows[:, None] >= rows[None, :]
        # Every integer 0.._C (64) is exact in bfloat16, so 1-pass BF16 MXU dot
        # is bit-exact for causal nonfinite propagation without 3-pass FP32 HIGHEST.
        invalid = lax.dot_general(
            causal.astype(jnp.bfloat16), (~finite).astype(jnp.bfloat16),
            (((1,), (0,)), ((), ())),
            precision=lax.Precision.DEFAULT, preferred_element_type=_FP,
        ) > 0.
        update = _mm(qk[...][:, :_C], jnp.where(finite, innovation, 0.))
        y[...] = jnp.where(invalid, jnp.nan, _mm(q0[...], s.T) + update)

    def index(i, block, h, p):
        return i, block*group+h, p, 0, 0

    # Each (batch, block, head) owns a distinct state tile. Only chunks share working state.
    s_spec = pl.BlockSpec((None, None, _D, _D), lambda i, block, h, p: (i, block*group+h, 0, 0))
    panel = pl.BlockSpec((None, None, None, _C, _D), index)
    g_spec = pl.BlockSpec((None, None, None, 8, _D), index)
    state_shape = jax.ShapeDtypeStruct((b, hv, _D, _D), _FP)
    launch = dict(
        grid=(b, hv//group, group, chunks),
        in_specs=(s_spec, *(panel,)*len(panels), g_spec),
        scratch_shapes=(pltpu.VMEM((_D, _D), _FP),), interpret=interpret,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
    )
    args = (_pad(state, _D), *panels, gain)
    if final_state_only:
        final = pl.pallas_call(
            state_kernel, name="chunked_gated_deltanet_state", out_specs=s_spec,
            out_shape=state_shape, **launch,
        )(*args)
        return None, final[:, :, :dv, :dk]

    y, final = pl.pallas_call(
        kernel, name="chunked_gated_deltanet", out_specs=(panel, s_spec),
        out_shape=(jax.ShapeDtypeStruct((b, hv, chunks, _C, _D), _FP), state_shape), **launch,
    )(*args)
    y = y.reshape(b, hv, chunks*_C, _D)[:, :, :m, :dv]
    return y.transpose(0, 2, 1, 3), final[:, :, :dv, :dk]


def _short_panel(x):
    if x.ndim == 3:
        x = jnp.broadcast_to(x[..., None], (*x.shape, _D))
    return _pad(x.transpose(0, 2, 1, 3), 8)


def _short_specs(repeat):
    state = pl.BlockSpec((None, None, _D, _D), lambda i, h, *_: (i, h, 0, 0))
    panel = pl.BlockSpec((None, None, 8, _D), lambda i, h, *_: (i, h, 0, 0))
    key = pl.BlockSpec((None, None, 8, _D), lambda i, h, *_: (i, lax.div(h, jnp.int32(repeat)), 0, 0))
    return state, panel, key


def _ancestry(m, parents):
    # The tree topology is a compile-time property of the verification graph.
    if parents is None:
        parents = tuple(range(-1, m-1))
    if len(parents) != m or parents[0] != -1 or any(
            not 0 <= parents[i] < i for i in range(1, m)):
        raise ValueError("expected a rooted tree in chronological order")
    paths = []
    for i, p in enumerate(parents):
        paths.append((paths[p] if i else ()) + (i,))
    return paths


def _rank_one(s, gamma, key, u):
    return gamma*s + u.T*key


def verify_delta(state, q, k, v, log_decay, beta, *, parents=None, active_m=None,
                 arch="v6e", interpret=False):
    """Read committed state once and return y plus pre-repeat (k, u, gamma).

    For a static tree, only replay the saved innovations of ancestors when
    moving to another branch. No speculative state ring or inverse is needed.
    """
    state, q, k, v, log_decay, beta = _inputs(state, q, k, v, log_decay, beta, arch)
    b, hv, dv, _ = state.shape
    m, hk = q.shape[1:3]
    if m > 4:
        raise ValueError("verification accepts one to four candidates")
    paths = _ancestry(m, parents)
    if active_m is not None:
        counts = jnp.broadcast_to(jnp.asarray(active_m).ravel(), (b,))
        active = jnp.arange(m)[None, :, None] < counts[:, None, None]
        q, k, v = (jnp.where(active[..., None], x, 0.) for x in (q, k, v))
        log_decay, beta = (jnp.where(active, x, 0.) for x in (log_decay, beta))
    gamma = jnp.exp(log_decay)
    s_spec, panel, key = _short_specs(hv//hk)

    def kernel(initial, query, keys, values, decay, strength, output, updates, working):
        q_all, k_all, v_all = query[...], keys[...], values[...]
        gamma_all, beta_all = decay[...], strength[...]
        out_val = jnp.zeros((8, _D), _FP)
        upd_val = jnp.zeros((8, _D), _FP)
        working[...] = initial[...]
        for i in range(m):
            # Resolve branch changes at trace time, replaying ancestors only.
            if i and paths[i][-2] != i-1:
                working[...] = initial[...]
                for j in paths[i][:-1]:
                    working[...] = _rank_one(working[...], gamma_all[j:j+1, :1],
                                             k_all[j:j+1, :], upd_val[j:j+1, :])
            prior = gamma_all[i:i+1, :1] * working[...]
            ki = k_all[i:i+1, :]
            pred = jnp.sum(prior * ki, axis=-1, keepdims=True).T
            u = beta_all[i:i+1, :1] * (v_all[i:i+1, :] - pred)
            # Mosaic cannot lower scatter. Select the static row in registers.
            row = jnp.arange(8, dtype=jnp.int32)[:, None] == i
            upd_val = jnp.where(row, u, upd_val)
            working[...] = prior + u.T*ki
            y = jnp.sum(working[...] * q_all[i:i+1, :], axis=-1, keepdims=True).T
            out_val = jnp.where(row, y, out_val)
        output[...] = out_val
        updates[...] = upd_val

    shape = jax.ShapeDtypeStruct((b, hv, 8, _D), _FP)
    y, u = pl.pallas_call(
        kernel, grid=(b, hv), name="verify_delta",
        in_specs=(s_spec, key, key, panel, panel, panel), out_specs=(panel, panel),
        out_shape=(shape, shape), scratch_shapes=(pltpu.VMEM((_D, _D), _FP),),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
        interpret=interpret,
    )(_pad(state, _D), *map(_short_panel, (q, k, v, gamma, beta)))

    def unpack(x):
        return x[:, :, :m, :dv].transpose(0, 2, 1, 3)

    return unpack(y), (k, unpack(u), gamma)


def commit_delta(state, journal, path, *, parents=None, arch="v6e", interpret=False):
    """Commit only a chronological prefix or a path of the static verify tree.

    The path may be a runtime [B,M] array padded with -1. Malformed paths
    fail closed, retaining the corresponding committed state. Validate wide
    host indices before passing them as dynamic arguments to an enclosing
    jit with x64 disabled. JAX can narrow those to int32 before entry.
    """
    tile_size(arch)
    k, u, gamma = journal
    b, hv, dv, dk = state.shape
    m, hk = k.shape[1:3]
    if (not 1 <= m <= 4 or not hk or hv % hk or max(dv, dk) > _D or
            k.shape != (b, m, hk, dk) or u.shape != (b, m, hv, dv) or gamma.shape != (b, m, hv)):
        raise ValueError("invalid rank-one journal")
    paths = _ancestry(m, parents)
    # Preserve the original width through validation, including NumPy constants
    # captured during tracing. Unsigned paths cannot represent the -1 padding.
    xp = jnp if isinstance(path, jax.Array) else np
    raw = path if xp is jnp else np.asarray(path)
    if (raw.ndim not in (1, 2) or raw.shape[-1] > m or
            raw.size and not xp.issubdtype(raw.dtype, xp.integer)):
        raise ValueError("invalid acceptance path")
    in_range = raw < m
    if not xp.issubdtype(raw.dtype, xp.unsignedinteger):
        in_range = in_range & (raw >= -1)
    safe = xp.where(in_range, raw, 0).astype(np.int32)
    path_i32 = xp.where(in_range, safe, np.int32(-2))
    path = jnp.broadcast_to(path_i32, (b, path_i32.shape[-1]))
    path = jnp.pad(path, ((0, 0), (0, m-path.shape[-1])), constant_values=-1)
    allowed = jnp.array([p + (-1,)*(m-len(p)) for p in [(), *paths]], jnp.int32)
    valid = jnp.any(jnp.all(path[:, None, :] == allowed, axis=-1), axis=-1)
    use = jnp.any(path[..., None] == jnp.arange(m, dtype=jnp.int32), axis=1) & valid[:, None]
    spec, panel, key = _short_specs(hv//hk)

    def kernel(mask, initial, keys, updates, decay, final, working):
        batch = pl.program_id(0)
        k_all, u_all, gamma_all = keys[...], updates[...], decay[...]
        working[...] = initial[...]
        for i in range(m):
            # Rejected NaNs never enter the scan. Empty paths preserve every bit.
            @pl.when(mask[batch, i] != 0)
            def apply_rank_one():
                working[...] = _rank_one(working[...], gamma_all[i:i+1, :1],
                                         k_all[i:i+1, :], u_all[i:i+1, :])
        final[...] = working[...]

    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(b, hv), in_specs=(spec, key, panel, panel),
        out_specs=spec, scratch_shapes=(pltpu.VMEM((_D, _D), _FP),))
    result = pl.pallas_call(
        kernel, name="commit_delta", grid_spec=grid, interpret=interpret,
        out_shape=jax.ShapeDtypeStruct((b, hv, _D, _D), _FP),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel")),
    )(use.astype(jnp.int32), _pad(jnp.asarray(state, _FP), _D), *map(_short_panel, (k, u, gamma)))
    return result[:, :, :dv, :dk]
