"""Qwen4 decode primitives for numpy and mlx.core. All state updates are functional."""
from math import isfinite, prod
from operator import index
import struct

import numpy as np

from ...numeric import bf16_fence_np
from ..metal_common.headers import _HEADER
from ..metal_common.runtime import _definition


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _bits(x):
    _check(isfinite(x), "expected a finite shader parameter")
    return struct.unpack("i", struct.pack("f", x))[0]


def _launch(mx, name, body, inputs, outputs, rows, **params):
    """One SIMD group per row. Only static definitions enter the cache."""
    _check(0 < rows < 2**27 and all(0 < v.size < 2**32 for v in inputs.values()),
           "invalid Metal launch extent")
    source = """
    uint lane = thread_position_in_threadgroup.x;
    uint row = threadgroup_position_in_grid.x;
    """ + body
    fun = _definition(mx, "selkie_qwen4_" + name, _HEADER, source, inputs, outputs)
    shapes, dtypes = zip(*outputs.values())
    return fun(inputs=list(inputs.values()), template=list(params.items()),
               grid=(rows * 32, 1, 1), threadgroup=(32, 1, 1),
               output_shapes=list(shapes), output_dtypes=list(dtypes))


def _sigmoid(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


def _fp(x):
    return x.astype(np.float64 if x.dtype == np.float64 else np.float32, copy=False)


_NORM = """
    float sumsq = 0;
    for (uint j = lane; j < Group; j += 32) {
        float a = float(x[row * Group + j]);
        sumsq += a * a;
    }
    float scale = rsqrt(simd_sum(sumsq) / float(Group) + as_type<float>(int(Eps)));
    for (uint j = lane; j < Group; j += 32) {
        uint i = row * Group + j;
        float a = float(x[i]) * scale;
        if (RoundFirst) a = bf16_fence(a);
        a *= float(w[i % Width]) + as_type<float>(int(Offset));
        if (RoundFirst) a = bf16_fence(a);
        if (Gated) a *= 1.f / (1.f + exp(-float(z[i])));
        out[i] = T(RoundFirst && Gated ? bf16_fence(a) : a);
    }
"""


def run_qwen4_rmsnorm(xp, x, w, *, eps=1e-6, group_size=0, scale_offset=1.0,
                      z=None, bf16_before_scale=False):
    """Normalize the last axis in groups, with a separate scale per channel."""
    width = x.shape[-1]
    group = index(group_size) or width
    _check(0 < group <= width and width % group == 0 and w.shape in ((width,), (group,))
           and eps > 0 and (z is None or z.shape == x.shape), "invalid RMSNorm layout")
    if xp is np:
        g = _fp(x).reshape(-1, group)
        y = (g / np.sqrt(np.mean(g * g, axis=-1, keepdims=True) + eps)).reshape(x.shape)
        if bf16_before_scale:
            y = bf16_fence_np(y)
        y = (y.reshape(-1, w.size) * (_fp(w) + scale_offset)).reshape(x.shape)
        if bf16_before_scale:
            y = bf16_fence_np(y)
        if z is not None:
            y *= _sigmoid(_fp(z))
            if bf16_before_scale:
                y = bf16_fence_np(y)
        return y.astype(x.dtype)
    return _launch(xp, "rmsnorm", _NORM, dict(x=x, w=w, z=x if z is None else z),
                   dict(out=(x.shape, x.dtype)), x.size // group, Group=group, Width=w.size,
                   Eps=_bits(eps), Offset=_bits(scale_offset), Gated=z is not None,
                   RoundFirst=bf16_before_scale, T=x.dtype)[0]


_HC_DOWN = """
    uint r = row / (Rank + Extra), n = row % (Rank + Extra);
    float acc = 0;
    for (uint j = lane; j < Width; j += 32) {
        float w = n < Rank ? float(down[n * Width + j])
                           : float(inject[(n - Rank) * Width + j]);
        acc += float(h[r * Width + j]) * w;
    }
    float v = simd_sum(acc) / float(Streams);
    if (lane == 0) mid[row] = (n < Rank ? v : 2.f) / (1.f + exp(-v));
"""

_HC_UP = """
    uint r = row / Dim, d = row % Dim;
    float total = 0;
    for (uint c = 0; c < Streams; ++c) {
        uint n = c * Dim + d;
        float acc = 0;
        for (uint j = lane; j < Rank; j += 32)
            acc += mid[r * (Rank + Extra) + j] * float(up[n * Rank + j]);
        total += float(h[r * Streams * Dim + n]) / (1.f + exp(-simd_sum(acc)));
    }
    if (lane == 0) out[row] = T(total / float(Streams));
"""


def run_qwen4_hyper_connection_read(xp, h, norm_w, w_down, w_up, w_inject=None,
                                     *, eps=1e-6, C=4):
    """Return the sublayer input and injection coefficients (None for final mixer)."""
    rank, width = w_down.shape
    _check(C > 0 and width % C == 0 and w_up.shape == (width, rank)
           and (w_inject is None or w_inject.shape == (C, width)), "invalid mixer weights")
    d = width // C
    if h.shape[-1] != width:
        _check(h.shape[-2:] == (C, d), "invalid residual stream shape")
        h = h.reshape((*h.shape[:-2], width))
    shape = h.shape[:-1]
    x = run_qwen4_rmsnorm(xp, h, norm_w, group_size=d, eps=eps)
    if xp is np:
        x = _fp(x)
        a = (x @ _fp(w_down).T) / C
        gated = x * _sigmoid((a * _sigmoid(a)) @ _fp(w_up).T)
        y = gated.reshape((*shape, C, d)).mean(axis=-2)
        alpha = None if w_inject is None else 2 * _sigmoid((x @ _fp(w_inject).T) / C)
        return y.astype(h.dtype), alpha
    extra = 0 if w_inject is None else C
    rows = prod(shape)
    mid, = _launch(xp, "hc_down", _HC_DOWN,
                   dict(h=x, down=w_down, inject=w_down if not extra else w_inject),
                   dict(mid=((*shape, rank + extra), xp.float32)), rows * (rank + extra),
                   Rank=rank, Extra=extra, Streams=C, Width=width)
    y, = _launch(xp, "hc_up", _HC_UP, dict(h=x, up=w_up, mid=mid),
                 dict(out=((*shape, d), h.dtype)), rows * d,
                 Rank=rank, Extra=extra, Streams=C, Dim=d, T=h.dtype)
    return y, mid[..., rank:] if extra else None


def run_qwen4_hyper_connection_inject(xp, h, alpha, sublayer_out):
    """Add the scaled sublayer output to each of the residual streams."""
    shape, d = sublayer_out.shape[:-1], sublayer_out.shape[-1]
    c = alpha.shape[-1]
    _check(alpha.shape[:-1] == shape and h.shape in ((*shape, c * d), (*shape, c, d)),
           "invalid residual stream or coefficient shape")
    if xp is np:
        update = _fp(alpha)[..., None] * _fp(sublayer_out)[..., None, :]
        return (_fp(h) + update.reshape(h.shape)).astype(h.dtype)
    return _launch(xp, "hc_inject", """
        for (uint i = lane; i < Dim; i += 32) {
            uint pos = row * Dim + i;
            out[pos] = T(float(h[pos]) + float(alpha[row]) * float(x[row / Streams * Dim + i]));
        }
    """, dict(h=h, alpha=alpha, x=sublayer_out), dict(out=(h.shape, h.dtype)),
        alpha.size, Dim=d, Streams=c, T=h.dtype)[0]


# A SIMD group owns a value row and stripes its key dimension over the lanes.
# Only private registers hold intermediate candidate states during verification.
_DELTA = """
    constexpr uint Stripe = (Dk + 31) / 32;
    uint batch = row / (Hv * Dv), vh = row / Dv % Hv, dv = row % Dv;
    uint kh = vh / (Hv / Hk);
    float eps = as_type<float>(int(Eps));
    float states[Steps][Stripe];
    for (uint t = 0; t < Steps; ++t) {
        uint token = batch * Steps + t;
        uint qi = (token * Hk + kh) * Dk;
        uint head = token * Hv + vh, vi = head * Dv + dv;
        int parent = -1;
        // TOPOLOGY
        float qq = 0, kk = 0;
        for (uint j = lane; j < Dk; j += 32) {
            float qj = float(q[qi + j]), kj = float(k[qi + j]);
            qq += qj * qj;
            kk += kj * kj;
        }
        float qs = rsqrt(simd_sum(qq) + eps) * rsqrt(float(Dk));
        float ks = rsqrt(simd_sum(kk) + eps);
        float dt = float(a[head]) + float(bias[vh]);
        float tail = exp(-abs(dt));
        float sp = max(dt, 0.f) + (tail < .001f ? tail * (1.f - .5f * tail) : log(1.f + tail));
        float decay = exp(-exp(float(alog[vh])) * sp);
        float beta = 1.f / (1.f + exp(-float(b[head])));
        float pred = 0;
        for (uint j = lane; j < Dk; j += 32) {
            float prev = parent < 0 ? state[row * Dk + j] : states[parent][j / 32];
            float prior = decay * prev;
            states[t][j / 32] = prior;
            pred += prior * (float(k[qi + j]) * ks);
        }
        float u = beta * (float(v[vi]) - simd_sum(pred));
        float dotq = 0;
        for (uint j = lane; j < Dk; j += 32) {
            float key = float(k[qi + j]) * ks;
            float next = fma(u, key, states[t][j / 32]);
            states[t][j / 32] = next;
            dotq += next * (float(q[qi + j]) * qs);
            // WRITE_ROW
        }
        float value = simd_sum(dotq);
        if (lane == 0) y[vi] = value;
        // WRITE_FACTORS
    }
"""

_STEP = _DELTA.replace("// WRITE_ROW", "updated[row * Dk + j] = next;")
_VERIFY = _DELTA.replace("// TOPOLOGY", """
        parent = parents[token];
        if (int(t) >= active[batch] || parent >= int(t) || parent < -1) {
            if (!lane) y[vi] = updates[vi] = 0;
            if (!lane && !dv) gamma[head] = 0;
            if (!dv && vh % (Hv / Hk) == 0)
                for (uint j = lane; j < Dk; j += 32) keys[qi + j] = 0;
            continue;
        }
""").replace("// WRITE_ROW", """
            if (!dv && vh % (Hv / Hk) == 0) keys[qi + j] = key;
""").replace("// WRITE_FACTORS", """
        if (!lane) updates[vi] = u;
        if (!lane && !dv) gamma[head] = decay;
""")

_COMMIT = """
    uint batch = row / (Hv * Dv), vh = row / Dv % Hv, dv = row % Dv;
    uint kh = vh / (Hv / Hk);
    for (uint j = lane; j < Dk; j += 32) {
        float value = state[row * Dk + j];
        for (uint i = 0; i < Steps; ++i) {
            int t = path[batch * Steps + i];
            if (t < 0 || t >= Steps) break;
            uint token = batch * Steps + t, head = token * Hv + vh;
            float prior = gamma[head] * value;
            value = fma(updates[head * Dv + dv], keys[(token * Hk + kh) * Dk + j], prior);
        }
        updated[row * Dk + j] = value;
    }
"""


def _delta_params(xp, state, q, k, v, a, b, a_log, dt_bias, eps, *, verify):
    batch, hv, dv, dk = state.shape
    hk = q.shape[-2]
    steps = q.shape[1] if verify else 1
    prefix = (batch, steps) if verify else (batch,)
    _check(state.dtype == xp.float32 and 1 <= steps <= 8 and hk > 0 and hv % hk == 0
           and q.shape == k.shape == (*prefix, hk, dk) and v.shape == (*prefix, hv, dv)
           and a.shape == b.shape == (*prefix, hv) and a_log.shape == dt_bias.shape == (hv,)
           and eps > 0, "expected FP32 [B,Hv,Dv,Dk] state and matching grouped heads")
    return dict(Steps=steps, Hk=hk, Hv=hv, Dk=dk, Dv=dv, Eps=_bits(eps))


def _delta_np(state, q, k, v, a, b, a_log, dt_bias, eps):
    q, k, v, a, b, a_log, dt_bias = (
        np.asarray(t, np.float32) for t in (q, k, v, a, b, a_log, dt_bias))
    ratio = state.shape[1] // q.shape[1]
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + eps) / np.sqrt(np.float32(q.shape[-1]))
    keys = k / np.sqrt((k * k).sum(-1, keepdims=True) + eps)
    gamma = np.exp(-np.exp(a_log) * np.logaddexp(np.float32(0), a + dt_bias))
    prior = state * gamma[..., None, None]
    key = keys.repeat(ratio, axis=1)
    u = _sigmoid(b)[:, :, None] * (v - np.einsum("bhvk,bhk->bhv", prior, key))
    new = prior + u[..., None] * key[:, :, None, :]
    return np.einsum("bhvk,bhk->bhv", new, q.repeat(ratio, axis=1)), new, (keys, u, gamma)


def run_qwen4_gated_deltanet_step(xp, state, q_raw, k_raw, v, a, b, a_log, dt_bias, *, eps=1e-6):
    """Return FP32 (y, state) with y [B,Hv,Dv] and state [B,Hv,Dv,Dk]."""
    args = state, q_raw, k_raw, v, a, b, a_log, dt_bias
    params = _delta_params(xp, *args, eps, verify=False)
    if xp is np:
        return _delta_np(*args, eps)[:2]
    return tuple(_launch(xp, "delta_step", _STEP,
                         dict(state=state, q=q_raw, k=k_raw, v=v, a=a, b=b, alog=a_log, bias=dt_bias),
                         dict(y=(v.shape, xp.float32), updated=(state.shape, xp.float32)),
                         v.size, **params))


def _topology(batch, steps, parents, active_m, accepted_paths):
    """Validate host-side tree metadata before any journal indexing."""
    parents = np.arange(steps) - 1 if parents is None else np.asarray(parents)
    active = np.asarray(steps if active_m is None else active_m)
    _check(parents.dtype.kind == "i" and active.dtype.kind in "iu", "expected integer tree metadata")
    parents = np.broadcast_to(parents, (batch, steps))
    active = np.broadcast_to(active, (batch,))
    _check(np.all((active >= 0) & (active <= steps)), "active_m outside candidate range")
    live = np.arange(steps) < active[:, None]
    _check(np.all(~live | ((parents >= -1) & (parents < np.arange(steps)))), "invalid parent")
    path = np.full((batch, steps), -1, dtype=np.int32)
    if accepted_paths is not None:
        if batch == 1 and (not len(accepted_paths) or np.isscalar(accepted_paths[0])):
            accepted_paths = [accepted_paths]
        _check(len(accepted_paths) == batch, "expected one accepted path per batch")
        for i, seq in enumerate(accepted_paths):
            prev = -1
            _check(len(seq) <= steps, "accepted path too long")
            for j, node in enumerate(seq):
                node = index(node)
                if node == -1:
                    _check(all(p == -1 for p in seq[j:]), "invalid path padding")
                    break
                _check(0 <= node < active[i] and parents[i, node] == prev, "invalid accepted path")
                path[i, j] = prev = node
    return parents.astype(np.int32), active.astype(np.int32), path


def run_qwen4_gated_deltanet_verify_and_commit(
        xp, state, q_raw, k_raw, v, a, b, a_log, dt_bias, *,
        parents=None, active_m=None, accepted_paths=None, eps=1e-6):
    """Verify [B,M,...] candidates and return (y, committed, (keys, u, gamma)).

    Parents are earlier row indices or -1 for a root. Omit accepted_paths to
    verify without committing. Rejected branches never enter the replay.
    """
    params = _delta_params(xp, state, q_raw, k_raw, v, a, b, a_log, dt_bias, eps, verify=True)
    batch, steps = q_raw.shape[:2]
    parents, active, path = _topology(batch, steps, parents, active_m, accepted_paths)
    if xp is np:
        y, keys, updates, gamma = (np.zeros(t.shape, np.float32) for t in (v, k_raw, v, a))
        states = [state]
        for t in range(steps):
            live = np.flatnonzero(t < active)
            if not live.size:
                break
            prev = np.stack([states[parents[i, t] + 1][i] for i in live])
            row = (x[live, t] for x in (q_raw, k_raw, v, a, b))
            value, new, journal = _delta_np(prev, *row, a_log, dt_bias, eps)
            y[live, t] = value
            keys[live, t], updates[live, t], gamma[live, t] = journal
            candidate = np.zeros_like(state)
            candidate[live] = new
            states.append(candidate)
        committed = state.copy()
        for j in range(steps):
            live = np.flatnonzero(path[:, j] >= 0)
            if not live.size:
                break
            rows = live, path[live, j]
            key = keys[rows].repeat(params["Hv"] // params["Hk"], axis=1)
            committed[live] = (gamma[rows][..., None, None] * committed[live]
                               + updates[rows][..., None] * key[:, :, None, :])
    else:
        y, keys, updates, gamma = _launch(
            xp, "delta_verify", _VERIFY,
            dict(state=state, q=q_raw, k=k_raw, v=v, a=a, b=b, alog=a_log, bias=dt_bias,
                 parents=xp.array(parents), active=xp.array(active)),
            dict(y=(v.shape, xp.float32), keys=(k_raw.shape, xp.float32),
                 updates=(v.shape, xp.float32), gamma=(a.shape, xp.float32)),
            v.size // steps, **params)
        committed, = _launch(
            xp, "delta_commit", _COMMIT,
            dict(state=state, keys=keys, updates=updates, gamma=gamma, path=xp.array(path)),
            dict(updated=(state.shape, xp.float32)), v.size // steps, **params)
    return y, committed, (keys, updates, gamma)


_SCORE = """
    uint batch = row / Blocks;
    float total = 0;
    for (uint h = 0; h < Heads; ++h) {
        float dotp = 0;
        for (uint j = lane; j < Dim; j += 32)
            dotp += float(q[(batch * Heads + h) * Dim + j]) * float(k[row * Dim + j]);
        total += max(0.f, simd_sum(dotp));
    }
    if (!lane) scores[row] = total * rsqrt(float(Dim));
"""

# Scores are nonnegative. Find the Kth largest score by its IEEE bits, then
# admit ties from low to high block index and compact in chronological order.
_SELECT = """
    uint threshold = 0;
    for (int bit = 30; bit >= 0; --bit) {
        uint trial = threshold | (1u << bit), votes = 0;
        for (uint m = lane; m < Blocks; m += 32)
            votes += uint(as_type<uint>(scores[row * Blocks + m]) >= trial);
        if (simd_sum(votes) >= Keep) threshold = trial;
    }
    uint above = 0;
    for (uint m = lane; m < Blocks; m += 32)
        above += uint(as_type<uint>(scores[row * Blocks + m]) > threshold);
    uint quota = Keep - simd_sum(above), tied = 0, written = 0;
    for (uint start = 0; start < Blocks; start += 32) {
        uint m = start + lane;
        uint bits = m < Blocks ? as_type<uint>(scores[row * Blocks + m]) : 0;
        uint tie = uint(m < Blocks && bits == threshold);
        uint rank = tied + simd_prefix_exclusive_sum(tie);
        uint keep = uint(bits > threshold || (tie && rank < quota));
        uint pos = written + simd_prefix_exclusive_sum(keep);
        if (keep) chosen[row * Keep + pos] = int(m);
        tied += simd_sum(tie);
        written += simd_sum(keep);
    }
"""

_GATHER = """
    uint batch = row / Heads, kvh = (row % Heads) / (Heads / KVHeads);
    constexpr uint Plane = Capacity * KVHeads * Dim;
    float acc[(Dim + 31) / 32] = {};
    float peak = -INFINITY, mass = 0;
    for (uint i = 0; i < Visible; ++i) {
        uint t = uint(positions[batch * Visible + i]);
        uint base = batch * 2 * Plane + (t * KVHeads + kvh) * Dim;
        float dotp = 0;
        for (uint j = lane; j < Dim; j += 32)
            dotp += float(q[row * Dim + j]) * float(kv[base + j]);
        float s = simd_sum(dotp) * rsqrt(float(Dim));
        float next = max(peak, s), alpha = exp(peak - next), p = exp(s - next);
        mass = alpha * mass + p;
        for (uint j = lane; j < Dim; j += 32)
            acc[j / 32] = alpha * acc[j / 32] + p * float(kv[base + Plane + j]);
        peak = next;
    }
    for (uint j = lane; j < Dim; j += 32) {
        uint offset = row * Dim + j;
        float y = acc[j / 32] / mass;
        if (Gated) y /= 1.f + exp(-float(gate[offset]));
        out[offset] = T(y);
    }
"""


def _positions(xp, q, blocks, length, block_size, budget):
    batch, heads, dim = q.shape
    count, keep = length // block_size, budget // block_size
    if count <= keep:
        return xp.broadcast_to(xp.arange(length, dtype=xp.int32), (batch, length))
    keys = blocks[:, :count]
    if xp is np:
        dots = np.einsum("bhd,bmd->bhm", _fp(q), _fp(keys))
        scores = np.maximum(dots, 0).sum(axis=1) / np.sqrt(np.float32(dim))
        best = np.argsort(-scores, axis=-1, kind="stable")[:, :keep]
        chosen = np.sort(best, axis=-1).astype(np.int32)
    else:
        scores, = _launch(xp, "index_score", _SCORE, dict(q=q, k=keys),
                          dict(scores=((batch, count), xp.float32)), batch * count,
                          Heads=heads, Dim=dim, Blocks=count)
        chosen, = _launch(xp, "index_topk", _SELECT, dict(scores=scores),
                          dict(chosen=((batch, keep), xp.int32)), batch, Blocks=count, Keep=keep)
    pos = chosen[..., None] * block_size + xp.arange(block_size, dtype=xp.int32)
    tail = xp.arange(count * block_size, length, dtype=xp.int32)
    return xp.concatenate([pos.reshape((batch, budget)), xp.broadcast_to(tail, (batch, tail.size))], axis=1)


def run_qwen4_sparse_indexer_attention(
        xp, q_and_gate, k_proj, v_proj, q_idx, k_raw, q_norm_w, k_norm_w, idx_q_w, idx_k_w,
        kv_cache, index_blocks, index_raw_tail, position, *, H=16, KV=2, HD=256,
        index_heads=4, index_dim=128, block_size=4, budget=2048, rope_dim=64, theta=1e7,
        eps=1e-6, o_gate=True):
    """Decode one token. Return (output, KV, block keys, left-aligned raw tail, positions).

    KV is [B,2,L,KV,HD], index blocks are [B,block_capacity,index_dim].
    The shared zero-based position counts tokens already present in the cache.
    """
    t = index(position)
    batch, _, capacity, _, _ = kv_cache.shape
    _check(min(H, KV, HD, index_heads, index_dim, block_size, budget) > 0 and H % KV == 0
           and budget % block_size == 0 and 0 <= t < capacity and theta > 0
           and 0 <= rope_dim <= min(index_dim, HD) and rope_dim % 2 == 0,
           "invalid sparse attention dimensions or position")
    _check(kv_cache.shape == (batch, 2, capacity, KV, HD)
           and index_blocks.ndim == 3 and index_blocks.shape[0] == batch
           and index_blocks.shape[1] >= (t + 1) // block_size and index_blocks.shape[2] == index_dim
           and index_raw_tail.shape == (batch, block_size - 1, index_dim),
           "invalid sparse indexer cache layout")
    rotary = rope_dim // 2

    def bf(x):
        return bf16_fence_np(x) if xp is np else x.astype(xp.bfloat16).astype(x.dtype)

    def prepare(x, w, pos):
        x = bf(run_qwen4_rmsnorm(xp, x, w, eps=eps))
        if not rotary:
            return x
        dtype = np.float64 if xp is np and x.dtype == np.float64 else xp.float32
        angle = pos * theta ** (-xp.arange(rotary, dtype=dtype) / rotary)
        c, s = xp.cos(angle), xp.sin(angle)
        a, b = x[..., :rotary].astype(dtype), x[..., rotary:rope_dim].astype(dtype)
        return bf(xp.concatenate([a * c - b * s, b * c + a * s, x[..., rope_dim:]], axis=-1)).astype(x.dtype)

    packed = q_and_gate.reshape((batch, H, -1))
    _check(packed.shape[-1] == 2 * HD or (not o_gate and packed.shape[-1] == HD),
           "expected interleaved per-head queries and gates")
    q = prepare(packed[..., :HD], q_norm_w, t)
    gate = packed[..., HD:] if o_gate else q
    k = prepare(k_proj.reshape((batch, KV, HD)), k_norm_w, t)
    pair = xp.stack([k, bf(v_proj.reshape(k.shape))], axis=1).astype(kv_cache.dtype)
    kv = xp.concatenate([kv_cache[:, :, :t], pair[:, :, None], kv_cache[:, :, t+1:]], axis=2)
    start = t - t % block_size
    raw = xp.concatenate([index_raw_tail[:, :t-start], bf(k_raw.reshape((batch, 1, index_dim)))], axis=1)
    if raw.shape[1] == block_size:
        pooled = raw.astype(xp.float32).mean(axis=1)
        pooled = bf(pooled)
        key = prepare(pooled, idx_k_w, start).astype(index_blocks.dtype)
        m = start // block_size
        blocks = xp.concatenate([index_blocks[:, :m], key[:, None], index_blocks[:, m+1:]], axis=1)
        tail = xp.zeros_like(index_raw_tail)
    else:
        blocks = index_blocks.copy() if xp is np else index_blocks
        tail = xp.concatenate([raw.astype(index_raw_tail.dtype),
                               xp.zeros_like(index_raw_tail[:, raw.shape[1]:])], axis=1)
    iq = prepare(q_idx.reshape((batch, index_heads, index_dim)), idx_q_w, t)
    pos = _positions(xp, iq, blocks, t + 1, block_size, budget)
    if xp is np:
        group = H // KV
        keys, vals = (_fp(kv[np.arange(batch)[:, None], i, pos]) for i in (0, 1))
        query = _fp(q).reshape(batch, KV, group, HD)
        scores = np.einsum("bkgd,btkd->bkgt", query, keys) / np.sqrt(np.float32(HD))
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        y = np.einsum("bkgt,btkd->bkgd", probs, vals).reshape(q.shape)
        if o_gate:
            y *= _sigmoid(_fp(gate))
        y = y.astype(q.dtype)
    else:
        y, = _launch(xp, "sparse_gqa", _GATHER, dict(q=q, gate=gate, kv=kv, positions=pos),
                     dict(out=(q.shape, q.dtype)), batch * H, Heads=H, KVHeads=KV,
                     Dim=HD, Capacity=capacity, Visible=pos.shape[1], Gated=o_gate, T=q.dtype)
    return y, kv, blocks, tail, pos


# Unsigned SplitMix64, seed 1234, table 0. The first draw advances twice.
_CONV = """
    uint batch = row / Steps, t = row % Steps;
    constexpr uint Past = 3 * Dilation;
    for (uint d = lane; d < Dim; d += 32) {
        float y = 0;
        for (uint tap = 0; tap < 4; ++tap) {
            uint i = t + tap * Dilation;
            float v = i < Past ? float(hist[(batch * Past + i) * Dim + d])
                               : float(x[(batch * Steps + i - Past) * Dim + d]);
            y += v * float(weight[4 * d + tap]);
        }
        out[row * Dim + d] = T(Silu ? y / (1.f + exp(-y)) : y);
        for (uint j = t; j < Past; j += Steps) {
            uint src = j + Steps;
            history[(batch * Past + j) * Dim + d] = HistoryT(src < Past
                ? float(hist[(batch * Past + src) * Dim + d])
                : float(x[(batch * Steps + src - Past) * Dim + d]));
        }
    }
"""


def run_qwen4_dilated_conv(xp, x, hist, weight, *, dilation=3, act="silu"):
    """Four chronological depthwise taps. Return (output, last 3*dilation inputs)."""
    batch, d = x.shape[0], x.shape[-1]
    if weight.shape == (4, d) and d != 4:
        weight = weight.T
    _check(x.ndim in (2, 3) and index(dilation) > 0 and act in ("none", "silu")
           and hist.shape == (batch, 3 * dilation, d)
           and weight.shape in ((d, 4), (d, 1, 4)), "invalid depthwise convolution")
    steps = 1 if x.ndim == 2 else x.shape[1]
    if xp is np:
        seq = np.concatenate([hist, x.reshape(batch, steps, d)], axis=1)
        taps = np.arange(steps)[:, None] + np.arange(4) * dilation
        y = np.einsum("btkd,dk->btd", _fp(seq[:, taps]), _fp(weight).reshape(d, 4))
        if act == "silu":
            y *= _sigmoid(y)
        return y.reshape(x.shape).astype(x.dtype), seq[:, steps:].astype(hist.dtype)
    return tuple(_launch(xp, "conv", _CONV, dict(x=x, hist=hist, weight=weight),
                         dict(out=(x.shape, x.dtype), history=(hist.shape, hist.dtype)),
                         batch * steps, Dim=d, Steps=steps, Dilation=dilation, Silu=act == "silu",
                         T=x.dtype, HistoryT=hist.dtype))


_Q4 = """
    uint n = row % N, r = row / N;
    float acc = 0;
    for (uint j = lane; j < K / 8; j += 32) {
        uint word = words[n * (K / 8) + j];
        uint group = n * (K / 64) + j / 8;
        float s = float(scales[group]), bias = float(biases[group]);
        for (uint i = 0; i < 8; ++i) {
            float w = s * float((word >> (i * 4)) & 15u) + bias;
            acc += w * float(x[r * K + 8 * j + i]);
        }
    }
    float sum = simd_sum(acc);
    if (!lane) out[row] = sum;
"""


def run_qwen4_q4_g64_linear(xp, x, words, scales, biases):
    """Linear [...,K] x [N,K] with eight low-first unsigned nibbles per word."""
    n, packed = words.shape
    k = x.shape[-1]
    _check(k > 0 and k % 64 == 0 and packed * 8 == k and words.dtype == xp.uint32
           and scales.shape == biases.shape == (n, k // 64)
           and scales.dtype == biases.dtype == xp.float16, "expected uint32 Q4 and FP16 affine groups")
    shape = (*x.shape[:-1], n)
    if xp is np:
        out = np.empty(shape, np.float32)
        shift = np.arange(8, dtype=np.uint32) * 4
        for start in range(0, n, 256):
            sl = slice(start, start + 256)
            q = ((words[sl, :, None] >> shift) & 15).reshape(-1, k // 64, 64)
            w = q.astype(np.float32) * scales[sl, :, None] + biases[sl, :, None]
            out[..., sl] = x.astype(np.float32, copy=False) @ w.reshape(-1, k).T
        return out
    return _launch(xp, "q4_g64", _Q4, dict(x=x, words=words, scales=scales, biases=biases),
                   dict(out=(shape, xp.float32)), prod(shape), K=k, N=n)[0]
