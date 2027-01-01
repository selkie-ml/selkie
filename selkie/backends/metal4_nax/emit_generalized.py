"""Shape-specialized Metal kernel bodies. All leading axes flatten into token rows."""
import math

import numpy as np

from selkie.numeric import bf16_fence_np, swar_e4m3fn_pack
from ..metal_common.headers import _HEADER
from ..metal_common.runtime import _definition, metal_available
from .emit import _constants, _float


def _dims(*dims):
    if any(type(d) is not int or not 0 < d < 2**32 for d in dims):
        raise ValueError("Expected positive static uint dimensions")


def _launch(mx, name, source, inputs, outputs, threads, *, header=_HEADER, width=32):
    kernel = _definition(mx, "selkie_" + name, header, source, tuple(inputs), tuple(outputs))
    shapes, dtypes = zip(*outputs.values())
    return kernel(inputs=list(inputs.values()), output_shapes=list(shapes), output_dtypes=list(dtypes),
                  grid=threads if isinstance(threads, tuple) else (threads, 1, 1),
                  threadgroup=(width, 1, 1))


def _backend(xp):
    return np if xp is np or not metal_available() else xp


def _linear(m, n, k, weight):
    _dims(m, n, k)
    return _constants(M=m, N=n, K=k) + """
    uint lane = thread_position_in_threadgroup.x;
    ulong row = threadgroup_position_in_grid.z, col = threadgroup_position_in_grid.y;
    float acc = 0.f;
    for (ulong i = lane; i < K; i += 32) {
        """ + weight + """
        acc = fma(float(x[row*K+i]), w, acc);
    }
    float total = simd_sum(acc);
    if (!lane) out[row*N+col] = total;
    """


def emit_bf16_linear(m, n, k):
    """X[M,K] times W[N,K] transpose with BF16 inputs and FP32 accumulation."""
    return _linear(m, n, k, "float w = float(bfloat(weights[col*K+i]));")


def emit_q4_g64_linear(m, n, k, *, scale_dtype="fp16"):
    """Low nibble first, 32 packed bytes and two half coefficients per group."""
    if scale_dtype not in ("fp16", "float16") or k % 64:
        raise ValueError("Expected FP16 affine groups of 64")
    return _linear(m, n, k, """
        uint word = words[col*(K/8) + i/8];
        float q = float((word >> ((i & 7u)*4)) & 15u);
        ulong group = col*(K/64) + i/64;
        half scale = scales[group], bias = biases[group];
        float w = q * float(scale) + float(bias);
    """)


def run_bf16_linear(xp, x, weights):
    xp = _backend(xp)
    n, k = weights.shape
    if x.shape[-1] != k:
        raise ValueError("Linear K mismatch")
    m = math.prod(x.shape[:-1])
    src = emit_bf16_linear(m, n, k)
    if xp is np:
        return bf16_fence_np(x) @ bf16_fence_np(weights).T
    inputs = dict(x=x.astype(xp.bfloat16), weights=weights.astype(xp.bfloat16))
    return _launch(xp, "bf16_linear", src, inputs, dict(out=((*x.shape[:-1], n), xp.float32)),
                   (32, n, m))[0]


def run_q4_g64_linear(xp, x, words, scales, biases):
    xp = _backend(xp)
    m, n, k = math.prod(x.shape[:-1]), words.shape[0], x.shape[-1]
    src = emit_q4_g64_linear(m, n, k)
    if words.shape != (n, k//8) or scales.shape != (n, k//64) or biases.shape != scales.shape:
        raise ValueError("Inconsistent affine weight geometry")
    if xp is np:
        shifts = np.arange(8, dtype=np.uint32) * 4
        out = np.empty((*x.shape[:-1], n), np.float32)
        rows = np.asarray(x, np.float32)
        for start in range(0, n, 256):
            sl = slice(start, start+256)
            q = ((np.asarray(words[sl], np.uint32)[..., None] >> shifts) & 15).reshape(-1, k//64, 64)
            s, b = (np.asarray(a[sl], np.float16).astype(np.float32)[..., None] for a in (scales, biases))
            w = q.astype(np.float32)*s + b
            out[..., sl] = rows @ w.reshape(-1, k).T
        return out
    inputs = dict(x=x.astype(xp.float32), words=words.astype(xp.uint32),
                  scales=scales.astype(xp.float16), biases=biases.astype(xp.float16))
    return _launch(xp, "q4_linear", src, inputs, dict(out=((*x.shape[:-1], n), xp.float32)),
                   (32, n, m))[0]


def emit_rope_qk_norm(h, kv, head_dim, rotary_dim, theta, *, llama3_scaling=None,
                      qk_norm=False, scale_offset=0.0, eps=1e-6):
    """One SIMD group per head. NeoX rotates two contiguous half-prefixes."""
    _dims(h, kv, head_dim, rotary_dim)
    if (h % kv or rotary_dim > head_dim or rotary_dim % 2 or eps <= 0 or theta <= 0
            or not all(map(math.isfinite, (theta, eps, scale_offset)))):
        raise ValueError("Invalid GQA, rotary dimensions or normalization")
    adjust = ""
    if llama3_scaling is not None:
        factor, low, high, context = llama3_scaling
        if not (factor > 0 and 0 < low < high and context > 0 and all(map(math.isfinite, llama3_scaling))):
            raise ValueError("Invalid wavelength scaling")
        adjust = f"""
            float mix_f = clamp((freq * {_float(context/(2*math.pi))} - {_float(low)})
                                / {_float(high-low)}, 0.f, 1.f);
            freq *= mix_f + (1.f - mix_f) / {_float(factor)};
        """
    norm = ""
    if qk_norm:
        norm = f"""
        float ss = 0.f;
        for (uint j = lane; j < D; j += 32) {{
            float a = query ? q[base+j] : k[base+j];
            ss += a*a;
        }}
        float inv = rsqrt(simd_sum(ss) / float(D) + {_float(eps)});
        """
    weight = f"* inv * (float(gain[j]) + {_float(scale_offset)})" if qk_norm else ""
    return _constants(H=h, KV=kv, D=head_dim, R=rotary_dim) + f"""
        uint group = threadgroup_position_in_grid.x, lane = thread_position_in_threadgroup.x;
        uint row = group / (H+KV), head = group % (H+KV);
        bool query = head < H;
        ulong base = (ulong(row)*(query ? H : KV) + (query ? head : head-H))*D;
        auto dst = query ? qo : ko;
        { "auto gain = query ? qw : kw;" if qk_norm else "" }
        {norm}
        for (uint i = lane; i < D; i += 32) {{
            uint j = i;
            float value = (query ? q[base+j] : k[base+j]) {weight};
            if (i < R) {{
                uint p = i % (R/2);
                float freq = pow({_float(theta)}, -2.f * float(p) / float(R));
                {adjust}
                float phase = freq * float(pos[row]);
                j = i < R/2 ? i+R/2 : p;
                float other = (query ? q[base+j] : k[base+j]) {weight};
                value = value*cos(phase) + (i < R/2 ? -other : other)*sin(phase);
            }}
            dst[base+i] = value;
        }}
    """


def run_rope_qk_norm(xp, q, k, positions, q_norm_w=None, k_norm_w=None, *,
                     rotary_dim=None, theta=10000., llama3_scaling=None, qk_norm=None,
                     scale_offset=0., eps=1e-6):
    """Q/K [...,heads,D], position scalar or broadcastable to the token axes."""
    xp = _backend(xp)
    h, d = q.shape[-2:]
    kv, r = k.shape[-2], d if rotary_dim is None else rotary_dim
    norm = q_norm_w is not None if qk_norm is None else qk_norm
    if k.shape != (*q.shape[:-2], kv, d) or (norm and any(
            w is None or w.shape != (d,) for w in (q_norm_w, k_norm_w))):
        raise ValueError("Expected matching Q/K rows and per-channel gains")
    src = emit_rope_qk_norm(h, kv, d, r, theta, llama3_scaling=llama3_scaling, qk_norm=norm,
                            scale_offset=scale_offset, eps=eps)
    pos = xp.broadcast_to(xp.array(positions, dtype=xp.float32), q.shape[:-2])
    if xp is np:
        freq = theta ** (-np.arange(0, r, 2, dtype=np.float32)/r)
        if llama3_scaling is not None:
            factor, low, high, context = llama3_scaling
            smooth = np.clip((context*freq/(2*math.pi)-low)/(high-low), 0., 1.)
            freq *= smooth + (1-smooth)/factor
        phase = pos[..., None, None]*freq
        c, s = np.cos(phase), np.sin(phase)

        def transform(x, w):
            x = np.asarray(x, np.float32)
            if norm:
                x = x / np.sqrt(np.mean(x*x, -1, keepdims=True)+eps) * (w+scale_offset)
            a, b = np.split(x[..., :r], 2, -1)
            return np.concatenate((a*c-b*s, a*s+b*c, x[..., r:]), -1)
        return transform(q, q_norm_w), transform(k, k_norm_w)
    inputs = dict(q=q.astype(xp.float32), k=k.astype(xp.float32), pos=pos)
    if norm:
        inputs.update(qw=q_norm_w.astype(xp.float32), kw=k_norm_w.astype(xp.float32))
    outputs = dict(qo=(q.shape, xp.float32), ko=(k.shape, xp.float32))
    return tuple(_launch(xp, "rope_qk", src, inputs, outputs, 32*pos.size*(h+kv)))


def _route(e, k, norm):
    _dims(e, k)
    if k > e or norm not in ("softmax", "softmax_topk", "sigmoid_bias"):
        raise ValueError("Invalid router geometry or normalization")
    # Stable insertion keeps only K entries live. Never exponentiate before
    # ranking in the raw-logit variant, even when unselected scores underflow.
    score = {
        "softmax_topk": "logit",
        "softmax": "exp(logit - peak) / mass",
        "sigmoid_bias": "1.f / (1.f + exp(-logit))",
    }[norm]
    init = ""
    if norm == "softmax":
        init = """
        float peak = -INFINITY, mass = 0.f;
        for (uint i=0; i<E; ++i) peak = max(peak, logits[row*E+i]);
        for (uint i=0; i<E; ++i) mass += exp(logits[row*E+i]-peak);
        """
    return _constants(E=e, K=k) + f"""
        ulong row = thread_position_in_grid.x;
        float rank[K], raw[K];
        uint order[K];
        {init}
        bool bad = false;
        for (uint i=0; i<E; ++i) {{
            float logit = logits[row*E+i];
            float value = {score};
            float key = value {"+ bias[i]" if norm == "sigmoid_bias" else ""};
            bad |= !finite_bits(logit) || !finite_bits(key);
            uint j = min(i, K);
            // Stable descending argsort places all NaNs after even -infinity.
            bool nan_key = (as_type<uint>(key) & 0x7fffffffu) > 0x7f800000u;
            while (j && !nan_key && (key > rank[j-1] ||
                    (as_type<uint>(rank[j-1]) & 0x7fffffffu) > 0x7f800000u)) {{
                if (j<K) {{
                    rank[j] = rank[j-1];
                    raw[j] = raw[j-1];
                    order[j] = order[j-1];
                }}
                --j;
            }}
            if (j<K) {{ rank[j] = key; raw[j] = value; order[j] = i; }}
        }}
        float sum = 0.f;
        for (uint j=0; j<K; ++j) {{
            {"raw[j] = exp(raw[j] - rank[0]);" if norm == "softmax_topk" else ""}
            sum += raw[j];
        }}
        for (uint j=0; j<K; ++j) {{
            ids[row*K+j] = int(order[j]);
            probs[row*K+j] = bad ? NAN : raw[j] / (sum + 1e-20f);
        }}
    """


def emit_router_and_swiglu(e, k, d, *, norm="softmax", gate_cap=0.0, up_cap=0.0):
    """Emit per-row routing and a SwiGLU for supplied [rows,K,D] gate/up tiles."""
    _dims(d)
    if any(not math.isfinite(c) or c < 0 for c in (gate_cap, up_cap)):
        raise ValueError("Expected finite nonnegative caps")

    def cap(var, limit):
        return f"tanh({var}/{_float(limit)})*{_float(limit)}" if limit else var

    return _route(e, k, norm) + _constants(D=d) + f"""
        for (uint j=0; j<K*D; ++j) {{
            ulong t = ulong(row)*K*D+j;
            float g = gates[t], u = ups[t];
            active[t] = finite_bits(g) && finite_bits(u) ?
                ({cap('g', gate_cap)}) * ({cap('u', up_cap)}) / (1.f + exp(-g)) : NAN;
        }}
    """


def run_softmax_topk_router(xp, logits, k, *, norm="softmax_topk", bias=None,
                            gates=None, ups=None, gate_cap=0., up_cap=0.):
    """Return stable expert IDs and normalized weights, optionally also SwiGLU."""
    xp = _backend(xp)
    e, rows = logits.shape[-1], math.prod(logits.shape[:-1])
    shape = (*logits.shape[:-1], k)
    src = _route(e, k, norm)
    if (bias is not None and (norm != "sigmoid_bias" or bias.shape != (e,))
            or (gates is None) != (ups is None)):
        raise ValueError("Expected sigmoid selection bias or matching gate/up tensors")
    if gates is not None:
        if gates.shape[:-1] != shape or gates.shape != ups.shape:
            raise ValueError("Expected [rows,K,D] gate/up tiles")
        src = emit_router_and_swiglu(e, k, gates.shape[-1], norm=norm,
                                     gate_cap=gate_cap, up_cap=up_cap)
    logits = logits.astype(xp.float32)
    if xp is np:
        with np.errstate(over="ignore", invalid="ignore"):
            scores = logits
            if norm == "softmax":
                scores = np.exp(logits - logits.max(-1, keepdims=True))
                scores /= scores.sum(-1, keepdims=True)
            elif norm == "sigmoid_bias":
                scores = 1/(1+np.exp(-logits))
            rank = scores if bias is None else scores+bias
            ids = np.argsort(-rank, axis=-1, kind="stable")[..., :k].astype(np.int32)
            vals = np.take_along_axis(scores, ids, axis=-1)
            if norm == "softmax_topk":
                vals = np.exp(vals - vals[..., :1])
            prob = vals/(vals.sum(-1, keepdims=True)+1e-20)
            prob[~(np.isfinite(logits) & np.isfinite(rank)).all(-1)] = np.nan
            if gates is None:
                return ids, prob
            g_f32 = np.asarray(gates, np.float32)
            u_f32 = np.asarray(ups, np.float32)
            g = gate_cap*np.tanh(g_f32/gate_cap) if gate_cap else g_f32
            u = up_cap*np.tanh(u_f32/up_cap) if up_cap else u_f32
            y = g*u/(1+np.exp(-g_f32))
            return ids, prob, np.where(np.isfinite(g_f32) & np.isfinite(u_f32), y, np.nan)
    inputs = dict(logits=logits)
    outputs = dict(ids=(shape, xp.int32), probs=(shape, xp.float32))
    if norm == "sigmoid_bias":
        inputs["bias"] = xp.zeros((e,), xp.float32) if bias is None else bias.astype(xp.float32)
    if gates is not None:
        inputs.update(gates=gates.astype(xp.float32), ups=ups.astype(xp.float32))
        outputs["active"] = (gates.shape, xp.float32)
    return tuple(_launch(xp, "route", src, inputs, outputs, rows, width=min(rows, 32)))


def emit_kv_ring_or_bf16_commit(kv_heads, head_dim, *, codec="bf16", ring_cap=0):
    """Functional append to [2,capacity,heads,D] storage. One writer per slot."""
    _dims(kv_heads, head_dim)
    if codec not in ("bf16", "fp8") or type(ring_cap) is not int or not 0 <= ring_cap < 2**32:
        raise ValueError("Invalid cache codec or ring size")
    convert = "dst[i] = bfloat(value);"
    if codec == "fp8":
        # Round scalar tails directly, including widths not divisible by four.
        convert = """
            uint bits = as_type<uint>(value * (plane ? 32.f : 16.f));
            uint sign = (bits >> 24) & 128u, mag = bits & 0x7fffffffu;
            uint rounded = (mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20;
            uint code = mag > 0x7f800000u ? 127u : mag >= 0x43e00000u ? 126u :
                        mag < 0x3c800000u ? uint(rint(as_type<float>(mag)*512.f)) : rounded-960u;
            dst[i] = uchar(code | sign);
        """
    return _constants(Width=kv_heads*head_dim, Ring=ring_cap) + f"""
        ulong i = thread_position_in_grid.x;
        uint capacity = meta[0], start = meta[1], count = meta[2];
        uint plane = i / (ulong(capacity)*Width), slot = (i/Width)%capacity;
        uint offset = Ring ? (slot + capacity - start%capacity)%capacity : slot - start;
        if (offset < count) {{
            float value = incoming[(ulong(plane)*count + offset)*Width + i%Width];
            {convert}
        }} else dst[i] = cache[i];
    """


def run_kv_commit(xp, cache, incoming, position, *, codec="bf16", ring_cap=0):
    xp = _backend(xp)
    planes, capacity, heads, d = cache.shape
    count = incoming.shape[1]
    src = emit_kv_ring_or_bf16_commit(heads, d, codec=codec, ring_cap=ring_cap)
    if (planes != 2 or incoming.shape != (2, count, heads, d) or not 0 < count <= capacity
            or type(position) is not int or not 0 <= position < 2**32
            or (ring_cap != capacity if ring_cap else position+count > capacity)):
        raise ValueError("Invalid cache geometry or write interval")
    if xp is np:
        new = cache.copy()
        data = (swar_e4m3fn_pack(incoming*np.array([16, 32], np.float32)[:, None, None, None])
                if codec == "fp8" else bf16_fence_np(incoming))
        new[:, (position + np.arange(count)) % capacity] = data
        return new
    dtype = xp.uint8 if codec == "fp8" else xp.bfloat16
    inputs = dict(cache=cache.astype(dtype), incoming=incoming.astype(xp.float32),
                  meta=xp.array([capacity, position, count], dtype=xp.uint32))
    return _launch(xp, "kv_commit", src, inputs, dict(dst=(cache.shape, dtype)), cache.size)[0]
