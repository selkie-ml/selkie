"""NumPy oracle for logical operations and lossless NVFP4 storage layouts.

Weights use output-major order. Quantized weights may be given as tuples
of (codes, scales[, offset_or_gain]). State is explicit, per episode, and
only the verified path can update committed history.
"""
from collections.abc import Mapping

import numpy as np

from .rope import apply_rope_reference, rope_spec_from_op, rope_spec_from_scaling
from .carriers import fold_peaks
from .numeric import (
    bf16_fence_np as _bf,
    fwht128_sign,
    swar_e4m3fn_pack,
    swar_e4m3fn_unpack,
)
from .ops import OpKind, V1_OP_ATTR_SCHEMAS, normalize_op_attrs
from .verifier_core import nonoverlapping_strides, verify_feature_axes, verify_model_spec, verify_row_shapes


def _packed_shape(w, scales, gate):
    if (w.ndim != 3 or min(w.shape) < 1 or w.dtype != np.dtype("<u4")
            or scales.dtype != np.uint8 or w.shape[-1] % 16
            or scales.shape != (*w.shape[:2], w.shape[-1] // 2)
            or (gate and w.shape[1] % 2)):
        raise ValueError("Expected NVFP4 uint32 weights and one uint8 scale per 16 inputs")
    e, rows, words = w.shape
    blocks, tail = divmod(words, 32)
    pairs = 2 if gate else 1
    return e, rows // pairs, pairs * (blocks * 144 + (80 if tail else 0))


def _transfer_nvfp4(packed, w, scales, gate, *, unpack=False):
    """Copy between strided views without a layer-sized concatenate or transpose."""
    e, n, width = packed.shape
    blocks, tail = divmod(width, 288 if gate else 144)

    def transfer(dst, src):
        if unpack:
            np.copyto(src, dst)
        else:
            np.copyto(dst, src)

    # A full gate/up block has two 144-byte records at the same K offset.
    pairs = 2 if gate else 1
    full = packed[..., :blocks * pairs * 144].reshape(e, n, blocks, pairs, 144)
    for i in range(pairs):
        rows = slice(i * n, (i + 1) * n)
        transfer(full[..., i, :128].view("<u4"), w[:, rows, :32*blocks].reshape(e, n, blocks, 32))
        transfer(full[..., i, 128:], scales[:, rows, :16*blocks].reshape(e, n, blocks, 16))
        if tail:
            record = packed[..., width - tail + i * 80:width - tail + (i + 1) * 80]
            transfer(record[..., :64].view("<u4"), w[:, rows, -16:])
            transfer(record[..., 64:72], scales[:, rows, -8:])
            if not unpack:
                record[..., 72:] = 0


def _pack_nvfp4(w, scales, gate):
    packed = np.empty(_packed_shape(w, scales, gate), np.uint8)
    _transfer_nvfp4(packed, w, scales, gate)
    return packed


def _unpack_nvfp4(packed, gate):
    if (packed.ndim != 3 or min(packed.shape) < 1 or packed.dtype != np.uint8
            or packed.strides[-1] != 1):
        raise ValueError("Expected NVFP4 byte rows with unit byte stride")
    e, n, width = packed.shape
    blocks, tail = divmod(width, 288 if gate else 144)
    if tail and tail != (160 if gate else 80):
        raise ValueError("Invalid NVFP4 record or tail length")
    rows = 2 * n if gate else n
    words = blocks * 32 + (16 if tail else 0)
    w = np.empty((e, rows, words), "<u4")
    scales = np.empty((e, rows, words // 2), np.uint8)
    _transfer_nvfp4(packed, w, scales, gate, unpack=True)
    return w, scales


def pack_nvfp4_interleaved_gu(w, scales):
    """Pack paired 144-byte records with paired 80-byte tails for a final 128 inputs."""
    return _pack_nvfp4(w, scales, True)


def unpack_nvfp4_interleaved_gu(packed):
    """Return the original gate-then-up words and scale codes."""
    return _unpack_nvfp4(packed, True)


def pack_nvfp4_down_aligned(w, scales):
    """Pack 256 inputs per 144 bytes, padding a final 128 inputs to 80 bytes."""
    return _pack_nvfp4(w, scales, False)


def unpack_nvfp4_down_aligned(packed):
    """Return the original down words and scale codes, ignoring row padding."""
    return _unpack_nvfp4(packed, False)


def iter_packed_nvfp4_layers(layers, *, resident_bytes=0):
    """Consume lazy (gate_w, gate_s, down_w, down_s) shards and yield packed pairs.

    Budget all retained outputs plus the live input and other resident arrays.
    The loader must relinquish each source. Allocator caches and unrelated
    storage must be included in resident_bytes by the caller.
    """
    if type(resident_bytes) is not int or resident_bytes < 0:
        raise ValueError("Expected a nonnegative resident byte count")
    for gw, gs, dw, ds in layers:
        gate_shape = _packed_shape(gw, gs, True)
        down_shape = _packed_shape(dw, ds, False)
        resident_bytes += int(np.prod(gate_shape)) + int(np.prod(down_shape))
        if resident_bytes + gw.nbytes + gs.nbytes + dw.nbytes + ds.nbytes > int(22.5 * 2**30):
            raise MemoryError("NVFP4 layer packing exceeds the 22.5 GiB array budget")
        gate = pack_nvfp4_interleaved_gu(gw, gs)
        del gw, gs
        down = pack_nvfp4_down_aligned(dw, ds)
        del dw, ds
        yield gate, down
        del gate, down


def _fma_accumulate(product, acc):
    """Round exact FP32 product + accumulator once, even at a midpoint."""
    # TwoSum recovers the low part of a binary64 addition. For an inexact
    # sum, round to odd before narrowing so an exact FP32 midpoint cannot
    # be manufactured by the intermediate binary64 rounding.
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        total = np.asarray(np.add(product, acc, dtype=np.float64))
        high = total - product
        low = (product - (total - high)) + (acc - high)
        adjust = (low != 0) & np.isfinite(total) & ((total.view(np.uint64) & 1) == 0)
        np.nextafter(total, np.copysign(np.inf, low), where=adjust, out=total)
        acc[...] = total


def blocked_matmul(a, b, tile_k=256):
    """Multiply [..., M, K] by [..., K, N] in ordered K tiles without BLAS.

    Signed byte products drain to int32. Floating products are formed exactly
    in float64 and added to a widened FP32 accumulator before rounding back
    to FP32. Tiles start from zero and are combined in increasing K order.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim < 2 or b.ndim < 2 or a.shape[-1] != b.shape[-2] or tile_k <= 0:
        raise ValueError("Expected compatible matrix dimensions and positive tile_k")
    k = a.shape[-1]
    integer = a.dtype == b.dtype == np.int8
    if integer and k * 128**2 >= 2**31:
        raise ValueError("Possible int32 accumulator overflow")
    shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2]) + (a.shape[-2], b.shape[-1])
    out = np.zeros(shape, np.int32 if integer else np.float32)
    if not integer:
        a, b = a.astype(np.float32, copy=False), b.astype(np.float32, copy=False)
    for first in range(0, k, tile_k):
        stop = min(first + tile_k, k)
        if integer:
            out += np.einsum("...ik,...kj->...ij", a[..., first:stop], b[..., first:stop, :],
                             dtype=np.int32, optimize=False)
        else:
            acc = np.zeros_like(out)
            for i in range(first, stop):
                product = np.multiply(a[..., i, None], b[..., None, i, :], dtype=np.float64)
                _fma_accumulate(product, acc)
            out += acc
    return out


def max_abs_bits(x):
    """Unsigned IEEE magnitude peak. All nonfinite values outrank finite ones."""
    bits = np.asarray(x, np.float32).view(np.uint32) & np.uint32(0x7fffffff)
    return bits.max(-1, initial=0)


def quantize_int8(x):
    """Return symmetric row codes and scales, poisoning the whole affected row."""
    x = np.asarray(x, np.float32)
    rows = x.reshape(-1, x.shape[-1])
    q, scales = fold_peaks(rows, max_abs_bits(rows)[:, None])
    return q.reshape(x.shape), scales.reshape(x.shape[:-1])


def merge_softmax(left, right):
    """Merge (maximum, mass, weighted sum) summaries, ignoring empty splits."""
    m1, l1, o1 = map(np.asarray, left)
    m2, l2, o2 = map(np.asarray, right)
    m = np.maximum(np.where(l1 == 0, -np.inf, m1), np.where(l2 == 0, -np.inf, m2))

    def rescale(peak, mass, numerator):
        live = mass != 0
        delta = np.full_like(m, -np.inf)
        np.subtract(peak, m, where=live, out=delta)
        scale = np.exp(delta)
        return mass * scale, np.where(live[..., None], numerator, 0) * scale[..., None]

    a, x = rescale(m1, l1, o1)
    b, y = rescale(m2, l2, o2)
    return m, a + b, x + y


def _weight(w, codec):
    if not isinstance(w, tuple):
        if codec == "bf16":
            if w.dtype == np.uint16:
                return (w.astype(np.uint32) << 16).view(np.float32)
            return _bf(w)
        if codec == "fp16":
            return np.asarray(w, np.float16).astype(np.float32)
        if codec == "fp8_e4m3fn" and w.dtype == np.uint8:
            return swar_e4m3fn_unpack(w)
        return np.asarray(w, np.float32)
    words, scales, *extra = w
    if codec == "mxfp8":
        exp = scales.astype(np.uint32)
        bits = np.where(exp == 0, np.uint32(0x00400000), exp << 23)
        scales = np.where(exp == 255, np.nan, bits.view(np.float32))
        values = swar_e4m3fn_unpack(np.ascontiguousarray(words).view(np.uint8))
    elif codec in ("q4_g64", "nvfp4"):
        shifts = np.arange(0, 8 * words.itemsize, 4, dtype=words.dtype)
        values = (words[..., None] >> shifts) & 15
        if codec == "q4_g64":
            # This reader is also extracted on its own for standalone builds.
            from .numeric import _q4_float
            scales = _q4_float(scales)
        else:
            levels = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.], np.float32)
            values = np.concatenate((levels, -levels))[values]
            scales = swar_e4m3fn_unpack(scales)
            # Only dense two-plane weights carry raw block scales.
            if extra or words.ndim > 2:
                gain = np.asarray(extra[0] if extra else 1., np.float32)
                while gain.ndim < scales.ndim:
                    gain = gain[..., None]
                scales *= gain / np.float32(2688)
    elif codec == "w8a8":
        return words * np.asarray(scales, np.float32)[..., None]
    else:
        raise ValueError(f"Unsupported packed codec {codec}")
    group = {"nvfp4": 16, "mxfp8": 32, "q4_g64": 64}[codec]
    result = values.reshape(*scales.shape, group).astype(np.float32) * np.asarray(scales, np.float32)[..., None]
    if codec == "q4_g64" and extra:
        result += _q4_float(extra[0])[..., None]
    return result.reshape(*scales.shape[:-1], -1)


def _linear(x, w, codec="f32"):
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    if codec == "w8a8" and isinstance(w, tuple):
        rows, sx = quantize_int8(flat)
        codes, sw = w
        y = blocked_matmul(rows, codes.T).astype(np.float32) * (sx[:, None] * sw)
    else:
        y = blocked_matmul(flat, _weight(w, codec).T)
    return y.astype(np.float32).reshape(*shape, -1)


def _sigmoid(x):
    return np.exp(-np.logaddexp(0., -x))


def ref_rmsnorm(x, w=None, *, eps=1e-6, group_size=0, scale_offset=0.0, gate=None,
                bf16_before_scale=False):
    """Normalize disjoint feature groups with a full-width or repeated scale."""
    x = np.asarray(x, np.float32)
    d = group_size or x.shape[-1]
    if d <= 0 or x.shape[-1] % d:
        raise ValueError("RMSNorm groups must divide a feature row")
    rows = x.reshape(*x.shape[:-1], -1, d)
    y = rows / np.sqrt(np.mean(rows * rows, -1, keepdims=True) + eps)
    if bf16_before_scale:
        y = _bf(y)
    if w is not None:
        scale = np.asarray(w, np.float32) + scale_offset
        if scale.size not in (d, x.shape[-1]):
            raise ValueError("Invalid RMSNorm scale width")
        y = y * scale.reshape(-1, d)
    if bf16_before_scale:
        y = _bf(y)
    y = y.reshape(x.shape)
    if gate is not None:
        if np.shape(gate) != x.shape:
            raise ValueError("RMSNorm gate must match input shape")
        y = y * _sigmoid(np.asarray(gate, np.float32))
        if bf16_before_scale:
            y = _bf(y)
    return y


def _hc_mix(normalized, w_down, w_up, w_inject, C):
    low = normalized @ w_down.T / C
    g = _sigmoid((low * _sigmoid(low)) @ w_up.T)
    x = (normalized * g).reshape(*normalized.shape[:-1], C, -1).mean(-2)
    alpha = None if w_inject is None else 2 * _sigmoid(normalized @ w_inject.T / C)
    return x, alpha


def ref_hyper_connection_read(h, norm_w, w_down, w_up, w_inject=None, *, eps=1e-6, C=4):
    """Read feature-dependent stream gates and optional per-stream injection scales."""
    h = np.asarray(h)
    width = w_down.shape[-1]
    if h.shape[-1] != width:
        if h.shape[-2:] != (C, width // C):
            raise ValueError("Invalid hidden stream shape")
        h = h.reshape(*h.shape[:-2], width)
    norm = ref_rmsnorm(h, norm_w, group_size=width // C, scale_offset=1., eps=eps)
    return _hc_mix(norm, w_down, w_up, w_inject, C)


def ref_hyper_connection_inject(h, alpha, sublayer_out):
    """Preserve the caller's flattened or explicit stream layout."""
    delta = alpha[..., :, None] * sublayer_out[..., None, :]
    return h + delta.reshape(h.shape)


def _cap(x, limit):
    if not limit:
        return x
    return np.where(np.isfinite(x), limit * np.tanh(x / limit), x)


def _act(inputs, attrs):
    x = inputs[0]
    match attrs["op"]:
        case "add":
            return x + inputs[1]
        case "mul":
            return x * inputs[1]
        case "sigmoid":
            return _sigmoid(x)
        case "signed_sqrt":
            return np.sign(x) * np.sqrt(np.maximum(np.abs(x), 1e-6))
        case "tanh":
            return np.where(np.isfinite(x), np.tanh(x), np.nan)
        case "silu":
            return x * _sigmoid(x)
        case "swiglu":
            g, u = inputs if len(inputs) == 2 else np.split(x, 2, axis=-1)
            y = _cap(g, attrs.get("gate_cap")) * _sigmoid(g) * _cap(u, attrs.get("up_cap"))
            return np.where(np.isfinite(g) & np.isfinite(u), y, np.nan)
        case _:
            raise ValueError("Unsupported activation")


def _softmax(x):
    peak = x.max(-1, keepdims=True)
    live = peak != -np.inf
    shifted = x - np.where(live, peak, 0)
    prob = np.exp(shifted)
    return prob / np.where(live, prob.sum(-1, keepdims=True), 1)


def _reduce(x, monoid):
    match monoid:
        case "max_abs_bits":
            return max_abs_bits(x)
        case "sum_sq":
            return np.sum(np.square(x), axis=-1)
        case "argmax_pair":
            good = np.isfinite(x)
            clean = np.where(good, x, -np.inf)
            ids = np.where(good.any(-1), clean.argmax(-1), -1).astype(np.int32)
            peak = clean.max(-1)
            # Preserve the first finite winner's index and canonicalize zero ties.
            return ids, np.where(peak == 0, 0., peak), ~good.all(-1)
        case "lse":
            return np.logaddexp.reduce(x, axis=-1)
        case "softmax":
            return _softmax(x)
        case _:
            raise ValueError("Unsupported reduction")


def _router(x, weights, p):
    bias = 0
    if weights and weights[0].ndim == 2:
        x = _linear(x, weights[0])
        weights = weights[1:]
    if weights:
        bias = weights[0]
    if p["norm"] == "softmax_topk":
        logits = np.asarray(x, np.float32)
        ids = np.argsort(-logits, axis=-1, kind="stable")[..., :p["K"]]
        prob = _softmax(np.take_along_axis(logits, ids, -1)) * p.get("scale", 1.)
        return ids.astype(np.int32), np.where(np.isfinite(logits).all(-1, keepdims=True), prob, np.nan)
    scores = _sigmoid(x) if p["norm"] == "sigmoid_bias" else _softmax(x)
    ids = np.argsort(-(scores + bias), axis=-1, kind="stable")[..., :p["K"]]
    chosen = np.take_along_axis(scores, ids, axis=-1)
    prob = chosen * (p.get("scale", 1.) / (chosen.sum(-1, keepdims=True) + 1e-20))
    bad = ~np.isfinite(x).all(-1) | ~np.isfinite(bias).all()
    return ids.astype(np.int32), np.where(bad[..., None], np.nan, prob)


def _moe(x, ids, probs, weights, p):
    """Decode only the expert currently serving routed rows."""
    rows = x.reshape(-1, x.shape[-1])
    routes = ids.reshape(len(rows), p["K"])
    result = np.zeros((*routes.shape, x.shape[-1]), np.float32)
    if np.any((routes < 0) | (routes >= p["E"])):
        raise ValueError("Invalid expert index")
    for expert in np.unique(routes):
        def select(w):
            if isinstance(w, tuple):
                # Expert planes use normalized scales even when gain is implicit.
                if p["codec"] == "nvfp4" and len(w) == 2:
                    w = (*w, np.float32(1))
                return tuple(a[expert] if np.ndim(a) else a for a in w)
            return w[expert]

        r, slot = np.nonzero(routes == expert)
        gu = _linear(_bf(rows[r]), select(weights[0]), p["codec"])
        active = _act((_bf(gu),), dict(p, op="swiglu"))
        result[r, slot] = _bf(_linear(_bf(active), select(weights[1]), p["codec"]))
    return _bf((result * probs.reshape(*routes.shape, 1)).sum(1)).reshape(x.shape)


def _paths(batch, m, parents=None, active=None):
    """Chronological pending rows visible to each live query."""
    parent = np.arange(m) - 1 if parents is None else np.asarray(parents)
    parent = np.broadcast_to(parent, (batch, m))
    counts = np.broadcast_to(np.asarray(m if active is None else active).ravel(), (batch,))
    if parent.dtype.kind != "i" or counts.dtype.kind not in "iu" or np.any((counts < 0) | (counts > m)):
        raise ValueError("Invalid parent indices or active_M")
    for b, count in enumerate(counts):
        paths = []
        for i in range(count):
            p = int(parent[b, i])
            if not (-1 <= p < i) or (i and p == -1):
                raise ValueError("A tree requires a single root and preceding parents")
            path = ([] if p < 0 else paths[p]) + [i]
            paths.append(path)
            yield b, i, path


def _positions(position, batch):
    pos = np.broadcast_to(np.asarray(position).ravel(), (batch,))
    if pos.dtype.kind not in "iu" or np.any(pos < 0) or np.any(pos > np.iinfo(np.int64).max):
        raise ValueError("Expected nonnegative committed lengths representable as int64")
    return pos.astype(np.int64)


def _position(inputs, weights, p):
    x, position, *tree = inputs
    batch, m = x.shape[:2]
    if p["mode"] == "rel_proj":
        w = weights[0]
        rel = _linear(x.reshape(batch, m, -1, w.shape[-1]), w)
        return rel.reshape(batch, m, -1) * p.get("q_scale", 1.)
    pos = _positions(position, batch)
    row = np.zeros((batch, m), np.float32)
    for b, i, path in _paths(batch, m, *tree):
        row[b, i] = pos[b] + len(path) - 1
    # Only schema v1 omits both dimensions. An explicit R=0 is not full rotation.
    if "head_dim" not in p and "rotary_dim" not in p:
        hd = x.shape[-1] if x.ndim == 4 else min(128, x.shape[-1])
        p = dict(p, head_dim=hd, rotary_dim=hd)
    spec = rope_spec_from_op(p, default_layout="neox")
    if x.ndim == 4:
        row = row[..., None]
    return apply_rope_reference(x, row, spec, q_scale=p.get("q_scale", 1.))


def _rope(x, position, d, theta, scale=1.):
    """Rotate the even prefix of each explicit head, preserving any unpaired tail."""
    if not d:
        return x
    if d > x.shape[-1]:
        raise ValueError("invalid rotary width")
    spec = rope_spec_from_scaling(scale, head_dim=d, rotary_dim=d, theta=theta, layout="neox")
    rotated = apply_rope_reference(x[..., :d], np.asarray(position)[..., None], spec)
    return rotated if d == x.shape[-1] else np.concatenate((rotated, x[..., d:]), axis=-1)


def _conv(inputs, weights, history, p):
    x, *args = inputs
    taps, *bias = weights
    dynamic = args.pop(0) if p.get("dynamic_taps") else None
    y = np.zeros_like(x)
    if taps.ndim == 3:
        taps = taps[:, 0, :].T
    k = p.get("taps", len(taps))
    if taps.shape == (x.shape[-1], k) and taps.shape != (k, x.shape[-1]):
        taps = taps.T
    dilation = p.get("dilation", 1)
    lags = dilation * np.arange(k) + 1
    if p.get("tap_order") == "chronological":
        lags = lags[::-1]
    for b, i, path in _paths(*x.shape[:2], *args):
        rows = np.concatenate((history[b], x[b, path]))[-lags]
        coeff = taps
        if dynamic is not None:
            per_head = dynamic[b, i].reshape(-1, k).T
            coeff = taps + per_head.repeat(taps.shape[-1] // per_head.shape[1], axis=-1)
        acc = (rows * coeff).sum(0) + (bias[0] if bias else 0)
        if p.get("res"):
            acc = (acc + x[b, i]) / np.sqrt(k * (2 if dynamic is not None else 1) + 1)
        y[b, i] = acc * _sigmoid(acc) if p.get("act") == "silu" else acc
    return y


def _attention(inputs, history, p):
    """Gather only the committed window and this row's ancestors before decoding."""
    q, k, v, position, *args = inputs
    batch, m = q.shape[:2]
    h, kv, d = p["H"], p["KV"], p["HD"]
    if h % kv:
        raise ValueError("Expected an integral number of query heads per KV head")
    tree = args[:2] if p.get("tree") else []
    extras = iter(args[len(tree):])
    rel = next(extras).reshape(batch, m, h, -1) if p.get("rel") else None
    sinks = next(extras) if p.get("sinks") else None
    gate = next(extras) if p.get("o_gate") else None
    if gate is not None and gate.shape != q.shape:
        raise ValueError("Attention output gate must match query shape")
    pos = _positions(position, batch)
    y = np.zeros_like(q, np.float32)
    window = p.get("window", 0)
    for b, i, path in _paths(batch, m, *tree):
        last = pos[b] + len(path)
        first = max(0, last - window) if window else 0
        committed = np.arange(first, pos[b])
        if history is not None:
            cap = history.shape[2]
            if len(committed) > cap or (not window and pos[b] > cap):
                raise ValueError("History exceeds available KV capacity")
            committed %= cap
        elif len(committed):
            raise ValueError("Missing committed KV history")

        def read(pending, stream, scale):
            rows = pending[b, path[-(last-first):]].reshape(-1, kv, d)
            if len(committed):
                rows = np.concatenate((history[b, stream, committed], rows))
            if p["kv_codec"] == "fp8":
                rows = swar_e4m3fn_unpack(rows) / scale
            return rows.transpose(1, 0, 2).repeat(h // kv, axis=0)

        keys, values = read(k, 0, 16.), read(v, 1, 32.)
        query = q[b, i].reshape(h, 1, d)
        logits = blocked_matmul(query, keys.swapaxes(1, 2))[:, 0] * np.float32(d**-.5)
        if rel is not None:
            width = min(rel.shape[-1], logits.shape[-1])
            logits[:, -width:] += rel[b, i, :, :width][:, ::-1]
        if sinks is not None:
            logits = np.concatenate((logits, sinks[b, i, :, None]), -1)
        prob = _softmax(logits)[:, None, :values.shape[1]]
        y[b, i] = blocked_matmul(prob, values).reshape(q.shape[2:])
    return y if gate is None else y * _sigmoid(gate)


def _recurrent(inputs, weights, initial, p):
    x, *tree = inputs
    wx, wh = weights
    inp = _linear(x, wx)
    y = np.zeros((*x.shape[:2], p["state_dim"]), np.float32)
    for b, i, path in _paths(*x.shape[:2], *tree):
        prev = initial[b] if len(path) == 1 else y[b, path[-2]]
        rec = _linear(prev, wh)
        if p["kind"] == "gru":
            r, z, n = np.split(inp[b, i], 3)
            rr, rz, rn = np.split(rec, 3)
            z = _sigmoid(z + rz)
            y[b, i] = (1 - z) * np.tanh(n + _sigmoid(r + rr) * rn) + z * prev
        else:
            y[b, i] = inp[b, i] + rec
    return y


def _shortlist(logits, static, fifo):
    static = np.broadcast_to(static.astype(np.int32), (len(logits), static.size))
    indices = np.concatenate((static, fifo - 1), axis=-1)
    ids = np.broadcast_to(indices[:, None], (*logits.shape[:-1], indices.shape[-1]))
    valid = (ids >= 0) & (ids < logits.shape[-1])
    rows = np.take_along_axis(logits, np.where(valid, ids, 0), -1)
    return np.where(valid, rows, -np.inf), np.where(valid, ids, -1)


def _select(logits, ids, u, p, active_m=None):
    """Sampling uses explicit uniform draws. No hidden process RNG state."""
    if ids is None:
        ids = np.broadcast_to(np.arange(logits.shape[-1]), logits.shape)
    elif (ids.dtype.kind not in "iu" or np.any(ids < -1)
          or np.any(ids >= p.get("vocab", 1 << 31))):
        raise ValueError("Expected integer shortlist IDs within the vocabulary")
    valid = (ids >= 0) & np.isfinite(logits)
    score = np.where(valid, logits, -np.inf)
    mode = p["mode"]
    if mode != "greedy" and p.get("temperature", 0) > 0:
        if u is None or u.dtype.kind != "f":
            raise ValueError("Expected explicit uniform draws")
        if mode == "top_p":
            u = u.reshape(logits.shape[:-1])
        if active_m is not None and logits.ndim == 3:
            batch, m = logits.shape[:2]
            counts = np.broadcast_to(np.asarray(active_m).ravel(), (batch,))
            if counts.dtype.kind not in "iu" or np.any((counts < 0) | (counts > m)):
                raise ValueError("Invalid active_M")
            live = np.arange(m) < counts[:, None]
            u = np.where(live if mode == "top_p" else live[..., None], u, .5)
        if np.any(~((u > 0) & (u < 1))):
            raise ValueError("Expected explicit uniform draws strictly inside (0, 1)")
        if mode == "top_p":
            if not 0 < p["top_p"] <= 1:
                raise ValueError("Expected top_p in (0, 1]")
            order = np.lexsort((ids, -score), axis=-1)
            z = np.take_along_axis(score, order, -1).astype(np.float64)
            peak = np.where(valid.any(-1, keepdims=True), z[..., :1], 0.)
            # Use the same FP64 prefix for the cutoff and the retained mass.
            # A separately reduced sum can exceed the CDF at the last live token.
            cdf = np.cumsum(np.exp((z - peak) / p["temperature"]), axis=-1)
            cut = (cdf < p["top_p"] * cdf[..., -1:]).sum(-1, keepdims=True)
            mass = np.take_along_axis(cdf, cut, -1)
            slot = (cdf < u[..., None] * mass).sum(-1, keepdims=True)
            best = np.take_along_axis(order, slot, -1)
            return np.where(valid.any(-1), np.take_along_axis(ids, best, -1)[..., 0], -1)
        # Keep the noise at unit scale even for tied logits at tiny temperatures.
        score = score.astype(np.float64)
        peak = np.where(valid.any(-1, keepdims=True), score.max(-1, keepdims=True), 0.)
        with np.errstate(over="ignore"):
            score = (score - peak) / p["temperature"] - np.log(-np.log(u.astype(np.float64)))
    tied = valid & (score == score.max(-1, keepdims=True))
    winner = np.where(tied, ids, np.iinfo(ids.dtype).max).min(-1)
    return np.where(valid.any(-1), winner, -1).astype(np.int32)


def _delta_inputs(state, q_raw, k_raw, v, a, b, a_log, dt_bias, eps, dtype):
    state, q, k, v, a, b, a_log, dt_bias = (
        np.asarray(t, dtype) for t in (state, q_raw, k_raw, v, a, b, a_log, dt_bias))
    batch, hv, dv, dk = state.shape
    hk = k.shape[-2]
    if (hv % hk or q.shape != k.shape or q.shape[0] != batch or q.shape[-1] != dk
            or v.shape != (*q.shape[:-2], hv, dv) or a.shape != b.shape or a.shape != v.shape[:-1]):
        raise ValueError("Inconsistent DeltaNet head dimensions")
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + eps) * dtype(dk**-.5)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + eps)
    log_gamma = -np.exp(a_log) * np.logaddexp(dtype(0), a + dt_bias)
    return state, q.repeat(hv // hk, -2), k, v, _sigmoid(b), log_gamma


def _rank_one(prior, k, u):
    return prior + u[..., :, None] * k[..., None, :]


def _delta_update(state, q, k, v, beta, gamma):
    k = k.repeat(state.shape[-3] // k.shape[-2], -2)
    prior = gamma[..., None, None] * state
    u = beta[..., None] * (v - (prior @ k[..., None])[..., 0])
    updated = _rank_one(prior, k, u)
    return (updated @ q[..., None])[..., 0], updated, u


def ref_gated_deltanet_step(state, q_raw, k_raw, v, a, b, a_log, dt_bias, *, eps=1e-6):
    """One recurrent update, returning (output, new [B,Hv,Dv,Dk] state)."""
    dtype = np.float64 if state.dtype == np.float64 else np.float32
    s, q, k, v, beta, g = _delta_inputs(state, q_raw, k_raw, v, a, b, a_log, dt_bias, eps, dtype)
    y, updated, _ = _delta_update(s, q, k, v, beta, np.exp(g))
    return y, updated


def ref_gated_deltanet_chunked(state, q_raw, k_raw, v, a, b, a_log, dt_bias, *,
                                chunk_c=64, eps=1e-6, dtype=np.float32):
    """WY prefill, solving for all residual writes in a chunk at once.

    L[i,j] = beta[i] * decay(j -> i) * dot(k[i], k[j]) for j < i.
    The triangular system is well-defined even for saturated beta or zero decay.
    """
    dtype = np.dtype(dtype).type
    if dtype not in (np.float32, np.float64) or chunk_c < 1:
        raise ValueError("Expected FP32 or FP64 and a positive chunk size")
    s, q, k, v, beta, g = _delta_inputs(state, q_raw, k_raw, v, a, b, a_log, dt_bias, eps, dtype)
    k = k.repeat(s.shape[1] // k.shape[-2], -2)
    y = np.empty_like(v)
    for start in range(0, q.shape[1], chunk_c):
        interval = slice(start, start + chunk_c)
        Q, K, V, B, G = (x[:, interval].swapaxes(1, 2) for x in (q, k, v, beta, g))
        n = Q.shape[-2]
        prefix = np.cumsum(G, axis=-1)
        # Sum causal intervals directly so a -inf decay reset never produces -inf - (-inf) NaN.
        idx = np.arange(n)
        interval_mask = (idx[None, None, :] > idx[None, :, None]) & (idx[None, None, :] <= idx[:, None, None])
        gap = np.where(interval_mask, G[..., None, None, :], dtype(0)).sum(axis=-1)
        decay = np.exp(np.where(idx[:, None] >= idx[None, :], gap, -np.inf))
        incoming = np.exp(prefix)[..., None]
        kt, st = K.swapaxes(-1, -2), s.swapaxes(-1, -2)
        lower = B[..., None] * decay * np.tril(K @ kt, -1)
        scores = decay * np.tril(Q @ kt)
        writes = B[..., None] * (V - incoming * (K @ st))
        out = incoming * (Q @ st)
        # Forward substitution and readout use only live prefixes. A dense
        # solve or a zero-filled upper triangle would still evaluate 0 * NaN.
        for i in range(n):
            row = slice(i, i + 1)
            writes[..., row, :] -= lower[..., row, :i] @ writes[..., :i, :]
            out[..., row, :] += scores[..., row, :i+1] @ writes[..., :i+1, :]
        y[:, interval] = out.swapaxes(1, 2)
        s = incoming[..., -1:, :] * s + writes.swapaxes(-1, -2) @ (decay[..., -1, :, None] * K)
    return y, s


def _delta_replay(initial, k_hat, u, gamma, path):
    s = initial
    for i in path:
        key = k_hat[i].repeat(s.shape[0] // k_hat.shape[1], axis=0)
        s = _rank_one(gamma[i, :, None, None] * s, key, u[i])
    return s


def ref_gated_deltanet_verify_journal(state, q_raw, k_raw, v, a, b, a_log, dt_bias, *,
                                       parents=None, active_m=None, eps=1e-6):
    """Verify short trees against immutable state using pre-repeat keys."""
    dtype = np.float64 if state.dtype == np.float64 else np.float32
    s, q, key, v, beta, g = _delta_inputs(state, q_raw, k_raw, v, a, b, a_log, dt_bias, eps, dtype)
    batch, m = q.shape[:2]
    y, u = np.zeros_like(v), np.zeros_like(v)
    k_hat, gamma = np.zeros_like(key), np.zeros_like(g)
    parent = np.broadcast_to(np.arange(m) - 1 if parents is None else parents, (batch, m))
    active = np.broadcast_to(np.asarray(m if active_m is None else active_m).ravel(), (batch,))
    for row, i, path in _paths(batch, m, parent, active):
        previous = _delta_replay(s[row], k_hat[row], u[row], gamma[row], path[:-1])
        k_hat[row, i], gamma[row, i] = key[row, i], np.exp(g[row, i])
        y[row, i], _, u[row, i] = _delta_update(
            previous, q[row, i], key[row, i], v[row, i], beta[row, i], gamma[row, i])
    return y, dict(k_hat=k_hat, u=u, gamma=gamma, parents=parent.copy(), active_m=active.copy())


def ref_gated_deltanet_commit_journal(state, journal, accepted_paths):
    """Replay one validated root-to-node path per batch row, leaving state intact."""
    accepted_paths = tuple(tuple(path) for path in accepted_paths)
    if len(accepted_paths) != len(state):
        raise ValueError("Expected one path per batch row")
    out = state.copy()
    for row, path in enumerate(accepted_paths):
        parent = -1
        for i in path:
            if not 0 <= i < journal["active_m"][row] or journal["parents"][row, i] != parent:
                raise ValueError("Invalid accepted path")
            parent = i
        out[row] = _delta_replay(state[row], journal["k_hat"][row], journal["u"][row],
                                 journal["gamma"][row], path)
    return out


def ref_sparse_indexer_indices(scores, kv_len, *, block_size=4, budget=2048):
    """Return selected complete block IDs and causal token IDs, including the partial tail."""
    if block_size < 1 or budget < block_size or budget % block_size or kv_len < 0:
        raise ValueError("Invalid sparse index budget or length")
    complete = kv_len // block_size
    if kv_len <= budget:
        return np.arange(complete), np.arange(kv_len)
    if np.shape(scores) != (complete,):
        raise ValueError("Expected one score per complete block")
    ranked = np.where(np.isfinite(scores), scores, -np.inf)
    ids = np.argsort(-ranked, kind="stable")[:budget // block_size]
    full = ids[:, None] * block_size + np.arange(block_size)
    return ids, np.concatenate((full.ravel(), np.arange(complete * block_size, kv_len)))


def ref_sparse_indexer_attention(q_and_gate, k_proj, v_proj, q_idx, k_raw, q_norm_w, k_norm_w,
                                 idx_q_w, idx_k_w, kv_cache, index_blocks, index_raw_tail, position,
                                 *, parents=None, active_m=None, H=16, KV=2, HD=256,
                                 index_heads=4, index_dim=128, block_size=4, budget=2048,
                                 rope_dim=64, theta=1e7, eps=1e-6, o_gate=True, kv_codec="bf16"):
    """GQA with immutable committed caches and one pending index record per candidate.

    Output is flattened. The remaining four results are K, V, completed keys (zero
    except at block boundaries), and raw keys. No sibling contributes to pooling.
    """
    if H % KV or kv_codec not in ("bf16", "fp8"):
        raise ValueError("Unsupported grouped heads or KV codec")
    batch, m = q_and_gate.shape[:2]
    pos = _positions(position, batch)
    paths = list(_paths(batch, m, parents, active_m))
    time = np.zeros((batch, m), np.int64)
    live = np.zeros((batch, m), bool)
    for b, i, path in paths:
        time[b, i] = pos[b] + len(path) - 1
        live[b, i] = True

    def project(x, w, t):
        normalized = ref_rmsnorm(x, w, eps=eps, scale_offset=1.)
        return _bf(_rope(_bf(normalized), t, rope_dim, theta))

    paired = q_and_gate.reshape(batch, m, H, -1)
    q = project(paired[..., :HD], q_norm_w, time)
    k = project(k_proj.reshape(batch, m, KV, HD), k_norm_w, time)
    v = _bf(v_proj.reshape(batch, m, KV, HD))
    query = project(q_idx.reshape(batch, m, index_heads, index_dim), idx_q_w, time)
    raw = _bf(k_raw.reshape(batch, m, index_dim))
    raw = np.where(live[..., None], raw, 0.)
    k = np.where(live[..., None, None], k, 0.)
    v = np.where(live[..., None, None], v, 0.)
    blocks = np.zeros_like(raw)
    out = np.zeros_like(q)
    for b, i, path in paths:
        length = time[b, i] + 1
        prefix, remainder = divmod(pos[b], block_size)
        if length % block_size == 0:
            sample = raw[b, path[-block_size:]]
            if len(sample) < block_size:
                sample = np.concatenate((index_raw_tail[b, :remainder], sample))
            pooled = _bf(sample.mean(0, keepdims=True, dtype=np.float32))
            blocks[b, i] = project(pooled, idx_k_w, length - block_size)[0]

        scores = None
        if length > budget:
            completed = [j for j in path if (time[b, j] + 1) % block_size == 0]
            keys = blocks[b, completed]
            if prefix:
                keys = np.concatenate((index_blocks[b, :prefix], keys))
            scores = np.maximum(query[b, i] @ keys.T, 0).sum(0) * np.float32(index_dim**-.5)
        _, ids = ref_sparse_indexer_indices(scores, length, block_size=block_size, budget=budget)
        in_cache = ids < pos[b]
        pending = np.asarray(path)[ids[~in_cache] - pos[b]]

        def gather(rows, stream, scale):
            selected = np.empty((len(ids), KV, HD), np.float32)
            fresh = rows[b, pending]
            if kv_codec == "fp8":
                fresh = swar_e4m3fn_unpack(swar_e4m3fn_pack(fresh * scale)) / scale
            selected[~in_cache] = fresh
            if np.any(in_cache):
                old = kv_cache[b, stream, ids[in_cache]]
                selected[in_cache] = swar_e4m3fn_unpack(old) / scale if kv_codec == "fp8" else old
            return selected.transpose(1, 0, 2)

        keys, values = gather(k, 0, 16.), gather(v, 1, 32.)
        logits = (q[b, i].reshape(KV, -1, HD) @ keys.swapaxes(-1, -2)) * np.float32(HD**-.5)
        y = (_softmax(logits) @ values).reshape(H, HD)
        out[b, i] = y * _sigmoid(paired[b, i, :, HD:]) if o_gate else y
    return out.reshape(batch, m, H * HD), k, v, blocks, raw


def _slot_dtype(slot):
    # The oracle stores logical BF16 as rounded float32 throughout an episode.
    if slot.dtype in ("bf16", "bfloat16"):
        return np.dtype(np.float32)
    return np.dtype(_DTYPES.get(slot.dtype, slot.dtype))


def _check_state_layout(name, data):
    if not nonoverlapping_strides(data.shape, data.strides, data.itemsize):
        raise ValueError(f"Overlapping state layout for {name}")


def _commit(inputs, writes, state, slots, p, outputs_spec=None, block_sizes=None):
    """Follow matching parent→child proposals, then apply only accepted rows."""
    ids, tokens, parents, active, position, *pending = inputs
    batch, m = ids.shape
    vocab = p.get("vocab")
    if m > p["max_M"]:
        raise ValueError("Too many verification rows")
    pos = _positions(position, batch)
    accepted = [[] for _ in range(batch)]
    out = np.full_like(ids, -1)
    for b, i, path in _paths(batch, m, parents, active):
        if path[:-1] != accepted[b]:
            continue
        if i and tokens[b, i] != ids[b, path[-2]]:
            continue
        if ids.dtype.kind not in "iu" or ids[b, i] < 0 or (vocab is not None and ids[b, i] >= vocab):
            raise ValueError("Cannot commit an invalid token")
        out[b, len(path) - 1] = ids[b, i]
        accepted[b] = path

    if "max_len" in p and any(path and int(pos[b]) + len(path) > p["max_len"]
                              for b, path in enumerate(accepted)):
        raise ValueError("Accepted path exceeds model max_len")

    # Validate output arity, dtype and shape BEFORE mutating any committed state.
    if outputs_spec is not None:
        if len(outputs_spec) != 1:
            raise ValueError(f"TreeVerifyCommit expected 1 output, got {len(outputs_spec)}")
        tensor = outputs_spec[0]
        if tensor.dtype not in ("i32", "int32"):
            raise ValueError(f"TreeVerifyCommit expected integer output dtype, got {tensor.dtype}")
        checked = np.asarray(out, dtype=_DTYPES.get(tensor.dtype, tensor.dtype))
        if checked.shape != tensor.shape:
            raise ValueError(f"{tensor.name} expected {tensor.shape}, got {checked.shape}")
        out = checked

    # Validate destinations before touching the committed prefix. Stage only
    # changed rows, never a full copy of the KV cache.
    updates = []
    if writes and slots is None:
        raise ValueError("Expected state slot descriptors for a commit")
    cursor = next((state[s] for s in writes if slots[s].kind == "cursor"), None)
    for name in writes:
        slot, dst = slots[name], state[name]
        _check_state_layout(name, dst)
        if dst.shape != slot.shape or dst.dtype != _slot_dtype(slot) or not dst.flags.writeable:
            raise ValueError(f"Invalid commit destination {name}")
        n = 2 if slot.kind in ("kv_ring", "kv_linear") else int(slot.kind not in ("cursor", "sequence_length"))
        if len(pending) < n:
            raise ValueError("Missing pending tensors")
        arrays, pending = pending[:n], pending[n:]
        if any(x.shape[:2] != (batch, m) for x in arrays):
            raise ValueError("Pending tensor has incorrect batch or row count")
        if slot.kind == "sequence_length" and np.any(dst[:, 0] != pos):
            raise ValueError("Committed length and position disagree")
        for b, path in enumerate(accepted):
            if not path:
                continue
            end = int(pos[b]) + len(path)
            if end > np.iinfo(np.int64).max:
                raise ValueError("Committed position overflow")
            if vocab is not None and slot.kind in ("token_hist", "ring_fifo"):
                history = arrays[0][b, path]
                if history.dtype.kind not in "iu" or np.any((history < 0) | (history >= vocab)):
                    raise ValueError("Cannot commit an invalid history token")
            idx = np.arange(pos[b], end)
            match slot.kind:
                case "kv_ring" | "kv_linear":
                    if slot.kind == "kv_linear" and end > dst.shape[2]:
                        raise ValueError("Linear KV overflow")
                    for stream, x in enumerate(arrays):
                        data = x[b, path].reshape(len(path), *dst.shape[3:])
                        cap = dst.shape[2]
                        updates.append((dst[b, stream], idx[-cap:] % cap, data[-cap:]))
                case "conv_hist":
                    rows = np.concatenate((dst[b], arrays[0][b, path]))
                    updates.append((dst, b, rows[len(path):]))
                case "ring_fifo":
                    start = int(cursor[b, 0]) if cursor is not None else pos[b]
                    indices = (start + np.arange(len(path))) % dst.shape[1]
                    cap = dst.shape[1]
                    tokens_to_store = arrays[0][b, path[-cap:]]
                    if (tokens_to_store.dtype.kind not in "iu" or np.any(tokens_to_store < 0)
                            or np.any(tokens_to_store >= np.iinfo(dst.dtype).max)):
                        raise ValueError("FIFO token offset overflow")
                    updates.append((dst[b], indices[-cap:], tokens_to_store.astype(dst.dtype) + 1))
                case "cursor":
                    size = next(state[s].shape[1] for s in writes if slots[s].kind == "ring_fifo")
                    updates.append((dst, b, (dst[b] + len(path)) % size))
                case "token_hist":
                    if end > dst.shape[1]:
                        raise ValueError("Token history overflow")
                    updates.append((dst[b], idx, arrays[0][b, path]))
                case "recurrent":
                    updates.append((dst, b, arrays[0][b, path[-1]].reshape(dst.shape[1:])))
                case "delta_state":
                    hv, dv, dk = dst.shape[1:]
                    journal = arrays[0][b]
                    key_width = journal.shape[-1] - hv * (dv + 1)
                    if key_width < dk or key_width % dk or hv % (key_width // dk):
                        raise ValueError("Invalid DeltaNet journal")
                    key, u, gamma = np.split(journal, [key_width, key_width + hv * dv], -1)
                    updated = _delta_replay(dst[b], key.reshape(m, -1, dk),
                                            u.reshape(m, hv, dv), gamma, path)
                    updates.append((dst, b, updated))
                case "index_blocks":
                    size = (block_sizes or {}).get(name, 4)
                    complete = (idx + 1) % size == 0
                    block_ids = idx[complete] // size
                    if np.any(block_ids >= dst.shape[1]):
                        raise ValueError("Index block overflow")
                    updates.append((dst[b], block_ids, arrays[0][b, np.asarray(path)[complete]]))
                case "index_raw":
                    size = dst.shape[1] + 1
                    tail = np.zeros_like(dst[b])
                    remainder = end % size
                    if remainder:
                        rows = np.concatenate((dst[b, :pos[b] % size], arrays[0][b, path]))
                        tail[:remainder] = rows[-remainder:]
                    updates.append((dst, b, tail))
                case "sequence_length":
                    if end > np.iinfo(dst.dtype).max:
                        raise ValueError("Sequence length overflow")
                    updates.append((dst, b, np.asarray([end], dst.dtype)))
                case _:
                    raise ValueError(f"Unexpected commit slot {slot.kind}")
    if pending:
        raise ValueError("Unbound pending tensors")
    for i, (dst, idx, rows) in enumerate(updates):
        if dst[idx].shape != np.shape(rows) or not np.can_cast(rows.dtype, dst.dtype, casting="safe"):
            raise ValueError("Incorrect commit tensor shape or unsafe dtype conversion")
        updates[i] = dst, idx, rows.astype(dst.dtype, copy=False)
    for dst, idx, rows in updates:
        dst[idx] = rows
    return out


def _execute(node, args, weights, state, slots, p, block_sizes, active_m=None):
    reads = [state[k] for k in node.state_reads]
    x = args[0] if args else None
    count = len(node.outputs)
    match node.op:
        case OpKind.EmbeddingLookup:
            if np.any((x < 0) | (x >= p["vocab"])):
                raise ValueError("Invalid token")
            w = weights[0]
            if p["codec"] == "nvfp4" and isinstance(w, tuple) and len(w) == 2:
                # Batch and token axes must not turn a dense table into an expert bank.
                rows = tuple(a[x.ravel()] for a in w)
                return _weight(rows, p["codec"]).reshape(*x.shape, -1)
            rows = tuple(a[x] for a in w) if isinstance(w, tuple) else w[x]
            return _weight(rows, p["codec"])
        case OpKind.RMSNorm:
            dim = p.get("dim", x.shape[-1])
            if p.get("per_head"):
                if x.shape[-1] % dim != 0:
                    raise ValueError(f"RMSNorm per_head dim {dim} does not divide {x.shape[-1]}")
            else:
                if x.shape[-1] != dim:
                    raise ValueError(f"RMSNorm dim {dim} crosses row boundary for shape {x.shape}")
            gate = args[1] if p.get("gate") == "sigmoid" else None
            y = ref_rmsnorm(x, weights[0] if weights else None, eps=p.get("eps", 1e-6),
                            scale_offset=p.get("scale_offset", 0.), group_size=p.get("group_size") or dim,
                            gate=gate, bf16_before_scale=p.get("bf16_before_scale", False))
            if p.get("rot128"):
                y = fwht128_sign(_bf(y))
            return (y, max_abs_bits(y)) if count > 1 else y
        case OpKind.Linear:
            if p.get("rot128"):
                x = fwht128_sign(_bf(x))
            matrices = weights[:-1] if p.get("bias") else weights
            # A shared square projection may act independently on each hidden stream.
            first = matrices[0]
            if isinstance(first, tuple):
                per_byte = {"q4_g64": 2, "nvfp4": 2, "mxfp8": 1}.get(p["codec"], 1)
                width = first[0].shape[-1] * first[0].itemsize * per_byte
            else:
                width = first.shape[-1]
            rows = x if x.shape[-1] == width else x.reshape(*x.shape[:-1], -1, width)
            y = np.concatenate([_linear(rows, w, p["codec"]) for w in matrices], axis=-1)
            if p.get("bias"):
                bias = weights[-1]
                y += _weight(bias, "bf16") if isinstance(bias, np.ndarray) and bias.dtype == np.uint16 else bias
            if rows is not x:
                y = y.reshape(*x.shape[:-1], -1)
            y = _cap(y, p.get("softcap"))
            return tuple(np.split(y, np.cumsum(p["segments"])[:-1], -1)) if count > 1 else y
        case OpKind.PositionalEncode:
            return _position(args, weights, p)
        case OpKind.CausalConv:
            return _conv(args, weights, reads[0], p)
        case OpKind.KVQuantCommit:
            # Commit is deferred until path verification.
            if p["codec"] == "fp8":
                return tuple(swar_e4m3fn_pack(a * s) for a, s in zip(args[:2], (16., 32.)))
            return _bf(x), _bf(args[1])
        case OpKind.GQAAttention:
            return _attention(args, reads[0] if reads else None, p)
        case OpKind.HyperConnection:
            if p["mode"] == "init":
                return np.tile(x, p["C"])
            if p["mode"] == "inject":
                return ref_hyper_connection_inject(x, args[2], args[1])
            inject = weights[2] if p["mode"] == "read" else None
            mix, alpha = _hc_mix(x.reshape(*x.shape[:2], -1), weights[0], weights[1], inject, p["C"])
            return mix if alpha is None else (mix, alpha)
        case OpKind.GatedDeltaNet:
            batch, m = x.shape[:2]
            hk, hv, dk, dv = (p[name] for name in ("H_k", "H_v", "D_k", "D_v"))
            q, k, v = np.split(x, [hk * dk, 2 * hk * dk], -1)
            y, journal = ref_gated_deltanet_verify_journal(
                reads[0], q.reshape(batch, m, hk, dk), k.reshape(batch, m, hk, dk),
                v.reshape(batch, m, hv, dv), args[1], args[2], *weights, eps=p["eps"],
                parents=args[3], active_m=args[4])
            packed = np.concatenate([journal[key].reshape(batch, m, -1)
                                     for key in ("k_hat", "u", "gamma")], -1)
            return y.reshape(batch, m, -1), packed
        case OpKind.SparseIndexerAttention:
            options = {key: value for key, value in p.items() if key != "tree"}
            y, k, v, blocks, raw = ref_sparse_indexer_attention(
                *args[:5], *weights, *reads, args[5], parents=args[6], active_m=args[7], **options)
            return y, k.reshape(*x.shape[:2], -1), v.reshape(*x.shape[:2], -1), blocks, raw
        case OpKind.CrossBlockMix:
            sources = np.stack(args, -2)
            coeff = weights[0]
            if p["mode"] == "softmax_read":
                coeff = _softmax((sources * coeff).sum(-1))
            return (sources * coeff[..., None]).sum(-2)
        case OpKind.GatedLowRankMix:
            low = _linear(x, weights[0])
            gate = _act((_linear(_bf(low), weights[1]),), {"op": p["act"]})
            return x + gate * (args[1] - x) if p.get("residual_blend") else gate * args[1]
        case OpKind.TopKRouter:
            return _router(x, weights, p)
        case OpKind.GroupedMoE:
            y = _moe(*args[:3], weights, p)
            if p.get("fused_conv"):
                return _conv([y, *args[3:]], weights[2:], reads[0], {"res": True})
            return y
        case OpKind.ElementwiseAct:
            if p["op"] == "mul" and node.outputs[0].shape[-1] == x.shape[-1] * args[1].shape[-1]:
                return (x[..., :, None] * args[1][..., None, :]).reshape(node.outputs[0].shape)
            return _act(args, p)
        case OpKind.RowReduce:
            if p["monoid"] == "dot":
                if node.outputs[0].shape == x.shape[:-1]:
                    return (x * args[1]).sum(axis=-1)
                # Compute a scaled dot product for each feature group.
                prod = (x * args[1]).reshape(*node.outputs[0].shape, -1)
                return prod.sum(-1) * np.float32(prod.shape[-1]**-.5)
            result = _reduce(x, p["monoid"])
            return result[:count] if isinstance(result, tuple) else result
        case OpKind.RecurrentCell:
            return _recurrent(args, weights, reads[0], p)
        case OpKind.ShortlistGather:
            return _shortlist(x, weights[0], reads[0])
        case OpKind.StochasticSelect:
            rng = args[-1] if node.inputs[-1] == "rng" else None
            ids = args[1] if len(args) > 1 and node.inputs[1] != "rng" else None
            return _select(x, ids, rng, p, active_m)
        case OpKind.TreeVerifyCommit:
            return _commit(args, node.state_writes, state, slots, p, node.outputs, block_sizes)
        case OpKind.DeferredCarrier:
            if count == 1:
                return x
            panels = node.outputs[1].shape[-1]
            partials = _reduce(x.reshape(*x.shape[:-1], panels, -1), p["partial_monoid"])
            return x, partials
        case OpKind.JoinReduce:
            partials = np.stack(args) if len(args) > 1 else x
            fanin = p.get("fanin", 2)
            if fanin < 2 or not len(partials):
                raise ValueError("Expected nonempty reduction and fanin >= 2")
            while len(partials) > 1:
                partials = np.add.reduceat(partials, np.arange(0, len(partials), fanin),
                                           axis=0, dtype=partials.dtype)
            return partials[0]
        case OpKind.RegionEpoch:
            # Epochs constrain scheduling. The oracle visits siblings serially.
            return tuple(args[:count])
        case _:
            raise ValueError(f"Unknown operation {node.op}")


_DTYPES = {"i64": "int64", "u64": "uint64", "i32": "int32", "u32": "uint32",
           "i8": "int8", "i16": "int16", "u8": "uint8", "f32": "float32",
           "fp16": "float16", "fp8": "uint8", "fp8_e4m3fn": "uint8"}


def eval_op(node, inputs, weights=None, state=None, *, slots=None, schema_version=None,
            block_sizes=None, weight_codecs=None, spec=None, registry=None):
    """Evaluate one logical operation using named array bindings."""
    if schema_version is None:
        legacy = V1_OP_ATTR_SCHEMAS.get(node.op)
        schema_version = 1 if legacy is not None and dict(node.attrs).keys() <= legacy else 2
    raw = dict(node.attrs)
    # Standalone numerical fixtures may carry a pairing alongside the logical ABI.
    pairing = {}
    if spec is None and node.op is OpKind.PositionalEncode:
        pairing = {k: raw.pop(k) for k in ("rope_layout", "rope_pairing", "rope_traditional") if k in raw}
    attrs = normalize_op_attrs(node.op, raw, schema_version)
    if schema_version == 1 and node.op is OpKind.PositionalEncode:
        # Preserve omission for legacy dimension inference in _position.
        attrs = raw
    attrs.update(pairing)
    weights = {} if weights is None else weights
    state = {} if state is None else state
    args = [np.asarray(inputs[k]) for k in node.inputs]
    for name in node.state_reads + node.state_writes:
        _check_state_layout(name, state[name])
    if (spec is not None or "active_M" in inputs or node.op in
            (OpKind.Linear, OpKind.JoinReduce, OpKind.GatedLowRankMix, OpKind.RMSNorm, OpKind.GQAAttention,
             OpKind.HyperConnection, OpKind.GatedDeltaNet, OpKind.SparseIndexerAttention, OpKind.StochasticSelect)):
        verify_feature_axes(node, attrs, tuple(x.shape for x in args), spec)
    elif node.op is OpKind.ElementwiseAct or (node.op is OpKind.RowReduce and attrs["monoid"] == "dot"):
        if len(node.outputs) != 1:
            raise ValueError("Expected one output and a feature axis distinct from verification rows")
        verify_row_shapes(node.op, attrs, tuple(x.shape for x in args), node.outputs[0].shape)
    if node.op in (OpKind.TreeVerifyCommit, OpKind.StochasticSelect) and spec is not None:
        attrs["vocab"] = spec.vocab
        if node.op is OpKind.TreeVerifyCommit:
            attrs["max_len"] = spec.max_len
    if weight_codecs is None and spec is not None:
        weight_codecs = {w.name: w.codec for pack in spec.weight_packs for w in pack.weights}
    bound = [weights[k] for k in node.weights]
    # Tables, expert stacks and linear projections decode in their own
    # operators after selecting the required rows or experts.
    if node.op in (OpKind.RMSNorm, OpKind.TopKRouter, OpKind.HyperConnection, OpKind.CausalConv,
                   OpKind.SparseIndexerAttention, OpKind.GatedDeltaNet, OpKind.PositionalEncode,
                   OpKind.CrossBlockMix, OpKind.GatedLowRankMix, OpKind.RecurrentCell):
        for i, (name, w) in enumerate(zip(node.weights, bound)):
            if isinstance(w, tuple):
                bound[i] = _weight(w, (weight_codecs or {}).get(name, "q4_g64"))
            elif w.dtype == np.uint16:
                bound[i] = _weight(w, "bf16")
            elif w.dtype == np.uint8 and (weight_codecs or {}).get(name) == "fp8_e4m3fn":
                bound[i] = _weight(w, "fp8_e4m3fn")
    if node.op is OpKind.CustomOp:
        from .registry import custom_extension
        forward = custom_extension(attrs["op_type"], registry).require_hook("numpy_ref")
        result = forward(tuple(args), tuple(bound), attrs)
    else:
        result = _execute(node, args, bound, state, slots, attrs, block_sizes, inputs.get("active_M"))
    values = result if isinstance(result, tuple) else (result,)
    outputs = {}
    for tensor, value in zip(node.outputs, values, strict=True):
        if tensor.dtype in ("bf16", "bfloat16"):
            y = _bf(value)
        else:
            y = np.asarray(value, dtype=_DTYPES.get(tensor.dtype, tensor.dtype))
        if y.shape != tensor.shape:
            raise ValueError(f"{tensor.name} expected {tensor.shape}, got {y.shape}")
        outputs[tensor.name] = y
    return outputs


def eval_numpy(spec, weights, inputs, state, *, registry=None):
    """Evaluate a model in visit order and return its terminal outputs.

    Inputs and weights are name→array mappings. Episode slots are supplied by
    the caller and retain only committed updates. Scratch arrays are local to
    this round. Logical BF16 values are represented as rounded float32 arrays.
    """
    return eval_numpy_outputs(spec, weights, inputs, state, registry=registry)[0]


def _weight_arrays(value):
    """Visit every storage leaf, including per-shard mappings and packed tuples."""
    if isinstance(value, Mapping):
        value = value.values()
    elif not isinstance(value, (tuple, list)):
        yield value
        return
    for part in value:
        yield from _weight_arrays(part)


def eval_numpy_outputs(spec, weights, inputs, state, *, extra_outputs=(), registry=None):
    """Return terminal results and requested named SSA outputs from the same round."""
    verify_model_spec(spec, registry=registry)
    extra_outputs = tuple(extra_outputs)
    if set(extra_outputs) - {t.name for node in spec.ops for t in node.outputs}:
        raise ValueError("Requested output is not a graph result")
    block_sizes = {node.state_reads[1]: dict(node.attrs)["block_size"] for node in spec.ops
                   if node.op is OpKind.SparseIndexerAttention}
    slots = {s.name: s for s in spec.state_slots}
    local = dict(state)
    weights = dict(weights)
    weight_codecs = {w.name: w.codec for pack in spec.weight_packs for w in pack.weights}
    for pack in spec.weight_packs:
        for w in pack.weights:
            if w.tied_to:
                weights[w.name] = weights[w.tied_to]
    immutable = list(_weight_arrays(weights))
    immutable.extend(inputs.values())
    for name, s in slots.items():
        if s.lifetime == "round_temp":
            local[name] = np.zeros(s.shape, _slot_dtype(s))
        else:
            _check_state_layout(name, local[name])
            if any(np.may_share_memory(local[name], a) for a in immutable):
                raise ValueError(f"Aliased episode state {name}")
            immutable.append(local[name])
    env = dict(inputs)
    results = {}
    control_keys = frozenset(("ancestors", "path", "active_M", "position", "cursor", "rng"))
    mask = None
    if "active_M" in env:
        ref_arr = None
        for key in ("tokens", "x", "q", "k", "v", "features"):
            if key in env and np.asarray(env[key]).ndim >= 2:
                ref_arr = np.asarray(env[key])
                break
        if ref_arr is not None:
            batch, m = ref_arr.shape[:2]
            active = np.broadcast_to(np.asarray(env["active_M"]).ravel(), (batch,))
            if m > spec.max_verify_m or batch > spec.max_batch or np.any((active < 0) | (active > m)):
                raise ValueError("Invalid verification shape or active_M")
            mask = np.arange(m) < active[:, None]
            for key, value in list(env.items()):
                if key in control_keys:
                    continue
                arr = np.asarray(value)
                if arr.ndim >= 2 and arr.shape[:2] == mask.shape:
                    valid = mask.reshape(*mask.shape, *(1,) * (arr.ndim - 2))
                    env[key] = np.where(valid, arr, 0)
    for node in spec.ops:
        results = eval_op(node, env, weights, local, slots=slots,
                          schema_version=spec.schema_version, block_sizes=block_sizes,
                          weight_codecs=weight_codecs, spec=spec, registry=registry)
        if mask is not None and node.op != OpKind.TreeVerifyCommit:
            for name, value in results.items():
                if value.shape[:2] == mask.shape:
                    valid = mask.reshape(*mask.shape, *(1,) * (value.ndim - 2))
                    results[name] = np.where(valid, value, 0)
        env.update(results)
    return results, {name: env[name] for name in extra_outputs}
