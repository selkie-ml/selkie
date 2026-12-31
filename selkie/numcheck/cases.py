"""Small portable numerical cases, with independently evaluated references."""

from functools import partial

import numpy as np

from selkie.algebra.fidelity import gamma_rational
from selkie.autodiff import kernel_numpy, vjp_numpy
from selkie.numeric import swar_e4m3fn_pack, swar_e4m3fn_unpack
from selkie.numpy_ref import (
    _weight, merge_softmax, quantize_int8, ref_gated_deltanet_chunked, ref_gated_deltanet_step,
    ref_sparse_indexer_indices,
)
from selkie.pack import pack_q4_g64, unpack_q4_g64

from .adjoint import check_anchored_adjoint, check_surrogate_fd
from .bank import lane_values, project_interior, subnormal_fp16_values, subnormal_fp32_values
from .budget import TIER_BUDGETS
from .invariants import (
    check_backward_support, check_batch_independence, check_causality,
    check_delta_stability, check_episode_wipe, check_multistep_drift, check_replay,
    check_split_k,
)
from .oracle import check_atomic_policy, condition_bound, separate_codec_error
from .types import AtomicPolicy, CaseSpec, CheckRecord, Tier


def _probe(name, actual, expected, *, atol=1e-12, details=()):
    actual, expected = np.asarray(actual), np.asarray(expected)
    with np.errstate(invalid="ignore"):
        delta = np.abs(actual.astype(np.float64) - expected)
    error = float(np.max(delta, initial=0.0)) if np.isfinite(delta).all() else np.inf
    passed = bool(np.isfinite(error) and error <= atol)
    return CheckRecord(name, error, atol, passed, max_error=error, details=details), actual, expected


# Core cases

_FAULTS = {
    "quant_gemm": ("outlier_channel_quant_clip", "rounding_bias_rtz_vs_rne",
                   "split_k_drop_last_slice"),
    "causal_flash_attn": ("empty_partition_nan", "causal_future_leak_t_plus_1",
                          "vjp_missing_transpose", "vjp_wrong_scale_factor", "vjp_dropped_mask_term"),
    "gated_deltanet": ("batch_cross_contamination", "cross_episode_stale_state"),
    "topk_moe": ("topk_tie_break_flip", "nondeterministic_atomic_drift"),
    "norm_swiglu_rope_ce": ("catastrophic_cancellation_lse", "subnormal_ftz_cliff",
                            "rope_sign_flip_odd_pos"),
    "shortlist_dw_prefix": ("tail_mask_off_by_1", "oob_pad_poison_read", "int32_narrowing_shortlist"),
}
CORE_OPS = tuple(_FAULTS)
MUTATIONS = {fault: op for op, faults in _FAULTS.items() for fault in faults}


def _observation(record):
    return record, np.asarray(record.metric), np.asarray(record.threshold)


def _gemm_inputs(seed, shape, lanes):
    n, k = shape["n"], shape["k"]
    x = lane_values(seed, (k,), lanes)
    # Three basis witnesses isolate channel clipping, rounding and the final tile.
    basis = np.zeros((3, k))
    basis[0, 0], basis[1, :2], basis[2, -1] = 40, (1.5, 127), 1
    w = np.random.default_rng(seed).uniform(-1, 1, (n, k)).astype(np.float32)
    w[0, [0, -1]] = 1
    # The codec sees full groups. Its storage tail must not influence group scales.
    storage = np.pad(w, ((0, 0), (0, -k % 64)))
    inactive = np.arange(storage.shape[1]) >= k
    return dict(x=np.vstack((x, basis)), w=storage), dict(w=inactive)


_E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)


def _nvfp4(w):
    groups = w.reshape(len(w), -1, 16)
    gain = np.maximum(np.max(np.abs(w)), np.float32(1e-8))
    codes = swar_e4m3fn_pack(np.max(np.abs(groups), -1) * (np.float32(448) / gain))
    scales = swar_e4m3fn_unpack(codes) * (gain / np.float32(2688))
    values = groups / np.where(scales == 0, 1, scales)[..., None]
    # Resolve midpoints towards the even E2M1 magnitude code.
    distance = np.abs(np.abs(values)[..., None] - _E2M1)
    order = np.array([0, 2, 4, 6, 1, 3, 5, 7], np.uint32)
    nibble = order[np.argmin(distance[..., order], -1)] | (np.signbit(values).astype(np.uint32) << 3)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    return np.bitwise_or.reduce(nibble.reshape(len(w), -1, 8) << shifts, -1), codes, gain


def _gemm(inputs, *, fault=None, reference=False):
    x, storage = inputs["x"], inputs["w"]
    k = x.shape[1]
    w = storage[:, :k]
    packed_w = np.where(np.arange(storage.shape[1]) < k, storage, 0.)
    q4, nv = pack_q4_g64(packed_w), _nvfp4(packed_w)
    a, sa = quantize_int8(x)
    b, sb = quantize_int8(w)
    if reference:
        return dict(q4=x @ _weight(q4, "q4_g64")[:, :k].T,
                    nvfp4=x @ _weight(nv, "nvfp4")[:, :k].T,
                    w8a8=(a * sa[:, None].astype(float)) @ (b * sb[:, None].astype(float)).T)

    affine = unpack_q4_g64(*q4)[:, :k]
    words, codes, gain = nv
    bits = ((words[..., None] >> np.arange(0, 32, 4)) & 15).reshape(*codes.shape, 16)
    scales = swar_e4m3fn_unpack(codes) * (gain / np.float32(2688))
    deq = (np.where(bits < 8, 1., -1.) * _E2M1[bits & 7] * scales[..., None]).astype(np.float32)
    deq = deq.reshape(len(w), -1)[:, :k]
    if fault == "rounding_bias_rtz_vs_rne":
        a = np.trunc(x / sa[:, None]).clip(-127, 127).astype(np.int8)
    chunks = np.array_split(np.arange(k), inputs.get("split_k", 2))
    if fault == "split_k_drop_last_slice":
        chunks = chunks[:-1]
    nv_product = sum((x[:, part] @ deq[:, part].T for part in chunks), np.zeros((len(x), len(w))))
    qx = x.clip(-8, 8) if fault == "outlier_channel_quant_clip" else x
    return dict(q4=qx @ affine.T, nvfp4=nv_product,
                w8a8=(a.astype(np.int32) @ b.astype(np.int32).T) * sa[:, None].astype(float) * sb)


def _gemm_probes(op, inputs, got, ref, tier, checks):
    k = inputs["x"].shape[1]
    if "forward" in checks:
        math = inputs["x"] @ inputs["w"][:, :k].T
        for key in got:
            errors = separate_codec_error(got[key], ref[key], math)
            details = tuple((name, value["max_abs"]) for name, value in errors.items())
            lane_errors = abs(got[key][:-3] - ref[key][:-3]).max(axis=1)
            details += (("lane_max_abs", tuple(lane_errors)),)
            yield _probe(key + "_codec", got[key], ref[key], atol=1e-8, details=details)
        yield _probe("outlier_amplitude", got["q4"][-3], ref["q4"][-3])
        yield _probe("midpoint_rounding", got["w8a8"][-2], ref["w8a8"][-2])
        yield _probe("last_block_contribution", got["nvfp4"][-1], ref["nvfp4"][-1])
    if "invariants" in checks:
        def split(x, split_k):
            return op(dict(inputs, x=x, split_k=split_k))["nvfp4"]

        # Compare a full dot with four partial dots and their final reduction.
        # Bound each row independently, including rows with severe cancellation.
        deq = _weight(_nvfp4(inputs["w"]), "nvfp4")[:, :k]
        allowance = condition_bound(inputs["x"], deq, bits=53, split_k=4)
        yield _observation(check_split_k(split, inputs["x"], atol=allowance, rtol=0.))


def _attn_inputs(seed, shape, lanes):
    t, d = shape["t"], shape["d"]
    q, k, v, u = np.tanh(lane_values(seed, (4, t, d), lanes)).swapaxes(0, 1)
    # Keep a non-saturated row even for a single tiny lane.
    q[0, :, 0], k[0, :, 0] = .5, np.linspace(-1, 1, t)
    v[0, :, 0], u[0, :, 0] = np.arange(t), .75
    lag = np.arange(t)[:, None] - np.arange(t)
    # Keep the immediate successor finite as a positive control for a bad causal predicate.
    inactive = (lag < -1) | (lag >= shape["window"])
    return dict(q=q, k=k, v=v, u=u, mask=np.zeros((len(q), t, t)),
                p_len=np.asarray(t // 2), s_len=np.asarray(t - t // 2),
                window=np.asarray(shape["window"])), dict(mask=inactive)


def _partition(scores, v):
    peak = scores.max(-1, initial=-np.inf)
    weights = np.exp(scores - np.where(np.isfinite(peak), peak, 0)[..., None])
    return peak, weights.sum(-1), weights @ v


def _attention(inputs, *, fault=None, reference=False):
    q, k, v, u = (inputs[key] for key in ("q", "k", "v", "u"))
    p, s = int(inputs["p_len"]), int(inputs["s_len"])
    t = q.shape[1]
    if p < 0 or s < 0 or p + s != t:
        raise ValueError("expected a partition of the complete sequence")
    scale = q.shape[-1] ** -.5
    pos = np.arange(t)
    lag = pos[:, None] - pos
    visible = (lag >= (-1 if fault == "causal_future_leak_t_plus_1" else 0)) & (lag < inputs["window"])
    scores = np.where(visible, (q @ k.swapaxes(-1, -2)) * scale + inputs["mask"], -np.inf)
    if reference:
        exp = np.exp(scores - scores.max(-1, keepdims=True))
        prob = exp / exp.sum(-1, keepdims=True)
        out = prob @ v
    else:
        left = _partition(scores[..., :p], v[:, :p])
        right = _partition(scores[..., p:], v[:, p:])
        peak, mass, num = merge_softmax(left, right)
        if fault == "empty_partition_nan" and (not p or not s):
            # Normalizing an empty partial before merging destroys its identity.
            empty = left if not p else right
            with np.errstate(invalid="ignore"):
                num += empty[2] / empty[1][..., None]
        out = num / mass[..., None]
        prob = np.exp(scores - peak[..., None]) / mass[..., None]
    dp = u @ v.swapaxes(-1, -2)
    mean = (prob * dp).sum(-1, keepdims=True) if reference else (out * u).sum(-1, keepdims=True)
    ds = prob * (dp - mean)
    dq = (ds @ k) * (2 * scale if fault == "vjp_wrong_scale_factor" else scale)
    dk = ((ds if fault == "vjp_missing_transpose" else ds.swapaxes(-1, -2)) @ q) * scale
    return dict(y=out, dq=dq, dk=dk, dmask=np.zeros_like(ds) if fault == "vjp_dropped_mask_term" else ds)


def _attn_probes(op, inputs, got, ref, tier, checks):
    v = inputs["v"]
    t = v.shape[1]
    if "invariants" in checks:
        for p in (0, t):
            split = op(dict(inputs, p_len=p, s_len=t-p))
            yield _probe("partition_identity", split["y"], got["y"], details=(("p_len", p),))
        changed = v.copy()
        changed[:, 1:] += 1
        yield _probe("future_isolation", op(dict(inputs, v=changed))["y"][:, 0], got["y"][:, 0], atol=0)
        yield _observation(check_causality(lambda x: op(dict(inputs, v=x))["y"], v, 0, axis=1))
        yield _observation(check_backward_support(
            lambda x, u: op(dict(inputs, k=x, u=u))["dk"], inputs["k"], inputs["u"], 2, axis=1))
    if "adjoint" in checks:
        for name, key in (("key_pullback", "dk"), ("query_pullback", "dq"), ("masked_score_pullback", "dmask")):
            yield _probe(name, got[key], ref[key])
        # Independent softmax differential on the original, fixed visibility cell.
        x = inputs["mask"]
        prob = _attention(dict(inputs, v=np.broadcast_to(np.eye(t), x.shape),
                               u=np.zeros_like(x)), reference=True)["y"]

        scale = v.shape[-1] ** -.5
        for name in ("q", "k", "mask"):
            def jvp(point, direction):
                if name == "q":
                    direction = direction @ inputs["k"].swapaxes(-1, -2) * scale
                elif name == "k":
                    direction = inputs["q"] @ direction.swapaxes(-1, -2) * scale
                dp = prob * (direction - (prob * direction).sum(-1, keepdims=True))
                return dp @ v

            x = inputs[name]
            yield _observation(check_anchored_adjoint(
                jvp, lambda z, u: op({**inputs, name: z, "u": u})["d" + name],
                x, np.cos(np.arange(x.size)).reshape(x.shape), inputs["u"],
                ref_vjp=lambda z, u: ref["d" + name],
                surrogate=lambda z: op({**inputs, name: z})["y"], atol=1e-8))


def _delta_inputs(seed, shape, lanes):
    b, t, d = shape["batch"], shape["t"], shape["d"]
    q, k, v = np.tanh(lane_values(seed, (3, b, t, 1, d), lanes)).swapaxes(0, 1)
    q, k, v = (x.reshape(-1, t, 1, d) for x in (q, k, v))
    q[:, :, 0, 0] = k[:, :, 0, 0] = .75
    v[:, :, 0, 0] = np.linspace(.5, 1.5, len(v))[:, None]
    return dict(q=q, k=k, v=v, state=np.zeros((len(q), 1, d, d))), {}


class _Delta:
    def __init__(self, fault=None, reference=False):
        self.fault, self.reference = fault, reference
        self.previous = None

    def wipe(self):
        if self.previous is not None:
            self.previous.fill(0)
            self.previous = None

    def __call__(self, inputs):
        q, k, v, state = (inputs[key] for key in ("q", "k", "v", "state"))
        if "beta" in inputs:
            # One already-gated step with unit decay and an unnormalized key.
            # The usual key normalization would hide the eigenvalue sign change.
            write = inputs["beta"] * (v - state @ k)
            state = state + write[:, None] * k
            return dict(y=state @ q, state=state)
        if self.fault == "batch_cross_contamination":
            v = v + np.roll(v, 1, axis=0)
        if self.previous is not None:
            state = self.previous
        gate = np.zeros(v.shape[:-1])
        if self.reference:
            outputs = []
            for i in range(q.shape[1]):
                y, state = ref_gated_deltanet_step(state, q[:, i], k[:, i], v[:, i],
                                                   gate[:, i], gate[:, i], 0., 0.)
                outputs.append(y)
            y = np.stack(outputs, axis=1)
        else:
            y, state = ref_gated_deltanet_chunked(state, q, k, v, gate, gate, 0., 0.,
                                                   chunk_c=3, dtype=np.float64)
        if self.fault == "cross_episode_stale_state":
            self.previous = state.copy()
        return dict(y=y, state=state)


def _delta_probes(op, inputs, got, ref, tier, checks):
    if "invariants" not in checks:
        return
    v, state = inputs["v"], inputs["state"]
    initial = np.copy(got["y"])

    def run(values):
        return np.copy(op(dict(inputs, v=values))["y"])

    # Each call supplies a fresh initial state, including after dirty episodes.
    run(v + 2.)
    recovered = run(v)
    yield _probe("episode_reset", recovered, initial, atol=0)
    yield _observation(check_episode_wipe(run, getattr(op, "wipe", lambda: None), v + 2., v))
    changed = v.copy()
    changed[-1] += 3.
    yield _probe("batch_isolation", run(changed)[:-1], recovered[:-1], atol=0)
    yield _observation(check_batch_independence(run, v))
    recaptures = (lambda: op.graph_recaptures) if hasattr(op, "graph_recaptures") else None
    compiles = (lambda: op.compile_count) if hasattr(op, "compile_count") else None
    yield _observation(check_replay(run, v, v + 1., v - 1., v * 2.,
                                    recaptures=recaptures, compiles=compiles))
    yield _observation(check_multistep_drift(
        lambda s, g: np.copy(op(dict(inputs, v=g, state=s))["state"]),
        lambda s, g: _Delta(reference=True)(dict(inputs, v=g, state=s))["state"], state, v,
        steps={Tier.QUICK: 2, Tier.STANDARD: 4, Tier.EXHAUSTIVE: 16}[tier]))

    def residual(s, k, beta):
        raw = dict(q=k, k=k, v=np.zeros_like(k), state=s, beta=np.asarray(beta))
        return np.copy(op(raw)["state"])

    yield _observation(check_delta_stability(residual, np.eye(2), np.array([1., 1.5]), .5))


def _moe_inputs(seed, shape, lanes):
    scores = lane_values(seed, (shape["experts"],), lanes)
    scores[:, -1] = scores.min(-1) - 1
    scores[0, -1] = scores[0].max() + 1  # One singleton expert, even under heavy collisions.
    return dict(scores=np.vstack([scores, np.zeros(scores.shape[1])])), {}


class _Router:
    def __init__(self, fault=None, reference=False):
        self.fault, self.reference = fault, reference
        self.calls = 0

    def __call__(self, inputs):
        self.calls += 1
        scores = inputs["scores"]
        n, experts = scores.shape
        order = np.arange(experts)
        if self.fault == "topk_tie_break_flip":
            order = order[::-1]
        if self.reference:
            ids = np.lexsort((np.broadcast_to(order, scores.shape), -scores))[:, :2]
        else:
            ids = order[np.argsort(-scores[:, order], kind="stable")[:, :2]]
        chosen = np.take_along_axis(scores, ids, axis=1)
        p = np.exp(chosen - chosen.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        rows = np.column_stack((ids.ravel(), np.repeat(np.arange(n), 2), np.tile([0, 1], n)))
        if self.reference:
            mass = np.bincount(ids.ravel(), p.ravel(), minlength=experts)
        else:
            mass = np.zeros(experts)
            start = int(self.fault == "nondeterministic_atomic_drift" and self.calls % 2)
            schedule = inputs.get("schedule", np.arange(len(rows)))
            np.add.at(mass, ids.ravel()[schedule[start:]], p.ravel()[schedule[start:]])
            rows = rows[schedule]
        return dict(ids=ids, weights=p, mass=mass, dispatch=rows)


def _moe_atomic_inputs(inputs, ref):
    ids = ref["ids"].ravel()
    selected = ids == np.arange(len(ref["mass"]))[:, None]
    return dict(mass=dict(terms=selected * ref["weights"].ravel(), fan_in=selected.sum(-1)),
                dispatch=dict(scores=inputs["scores"]))


def _moe_probes(op, inputs, got, ref, tier, checks):
    budget = float(gamma_rational(ref["mass"].size, 24)) * abs(ref["mass"]).sum()
    if "invariants" in checks:
        yield _probe("stable_rank", got["ids"], ref["ids"], atol=0)
        yield _probe("routing_mass", got["mass"].sum(dtype=np.float64), len(got["ids"]),
                     atol=budget)
    if "atomic" in checks:
        count = TIER_BUDGETS[tier].atomic_repeats
        order = np.arange(len(got["dispatch"]))
        args = _moe_atomic_inputs(inputs, ref)
        masses, dispatches = [], []
        for i in range(count):
            output = got if i == 0 else op(dict(inputs, schedule=np.roll(order, i)))
            masses.append(np.copy(output["mass"]))
            dispatches.append(np.copy(output["dispatch"]))
        sums = np.stack(masses)
        record = check_atomic_policy(sums, AtomicPolicy.BOUNDED_ATOMIC_SUM,
                                     expected=ref["mass"], **args["mass"])
        yield record, sums, np.broadcast_to(ref["mass"], sums.shape)
        # Two independently admissible totals may differ by twice the budget.
        totals = sums.sum(-1, dtype=np.float64)
        yield _probe("repeated_sum", totals, np.full(count, totals[0]), atol=2 * budget)
        yield _observation(check_atomic_policy(
            dispatches, AtomicPolicy.PERMUTATION_EQUIVALENT,
            expected=ref["dispatch"], **args["dispatch"]))


def _norm_inputs(seed, shape, lanes):
    d = shape["d"]
    x = lane_values(seed, (2, d), lanes)
    x = np.concatenate((np.ones((1, 2, d)), x))
    logits = np.vstack((np.resize([80., -80.], d), np.full(d, 80.), np.zeros(d)))
    ignored = np.array([False, False, True])[:, None]
    return (dict(x=x, logits=logits, tiny32=subnormal_fp32_values(), tiny16=subnormal_fp16_values()),
            dict(logits=ignored))


def _subnormal_reference(values):
    """Decode signed subnormal significands without a native float conversion."""
    uint, fraction_bits, exponent = {
        np.dtype(np.float16): (np.uint16, 10, -24),
        np.dtype(np.float32): (np.uint32, 23, -149),
    }[values.dtype]
    raw = np.asarray(values).view(uint)
    sign = 1 << (np.iinfo(uint).bits - 1)
    magnitude = raw & (sign - 1)
    if np.any(magnitude >= 1 << fraction_bits):
        raise ValueError("expected subnormal storage or signed zero")
    return np.where(raw & sign, -1., 1.) * magnitude * (2. ** exponent)


def _norm(inputs, *, fault=None, reference=False):
    x = inputs["x"]
    if reference:
        rms = np.linalg.norm(x, axis=-1, keepdims=True) / np.sqrt(x.shape[-1])
        gate, value = (x / np.hypot(rms, 1e-3)).swapaxes(0, 1)
        z = gate * np.exp(-np.logaddexp(0, -gate)) * value
    else:
        gate, value = (x / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-6)).swapaxes(0, 1)
        z = gate * value / (1 + np.exp(-gate))
    pos = 513 + np.arange(len(x))
    theta = pos[:, None] * 10000. ** (-np.arange(0, z.shape[1], 2) / z.shape[1])
    if fault == "rope_sign_flip_odd_pos":
        theta[pos % 2 == 1] *= -1
    a, b = z[:, ::2], z[:, 1::2]
    if reference:
        rotation = (a + 1j*b) * np.exp(1j * theta)
        rope = np.stack((rotation.real, rotation.imag), -1).reshape(z.shape)
    else:
        c, s = np.cos(theta), np.sin(theta)
        rope = np.stack((a*c - b*s, a*s + b*c), -1).reshape(z.shape)
    logits = np.vstack((inputs["logits"][:-1], rope))
    shifted = logits - logits.max(-1, keepdims=True)
    normalizer = np.log(np.exp(shifted).sum(-1))
    loss = normalizer - shifted[:, 0]
    if reference:
        loss = np.logaddexp.reduce(logits - logits[:, :1], axis=1)
    if fault == "catastrophic_cancellation_lse":
        loss = (normalizer + logits.max(-1)).astype(np.float16) - logits[:, 0]
    out = dict(rope=rope, logits=logits, loss=loss)
    for key in ("tiny32", "tiny16"):
        values = inputs[key]
        if reference:
            values = _subnormal_reference(values)
        else:
            if fault == "subnormal_ftz_cliff":
                values = np.where(abs(values) < np.finfo(values.dtype).tiny, 0, values)
            values = values.astype(np.float64)
        out[key] = values / np.sqrt(np.mean(values**2) + 1e-6)
    return out


def _norm_probes(op, inputs, got, ref, tier, checks):
    if "invariants" in checks:
        yield _probe("odd_rotation", got["rope"][::2], ref["rope"][::2])
        target = np.logaddexp.reduce(got["logits"] - got["logits"][:, :1], axis=1)
        yield _probe("log_partition", got["loss"], target, atol=1e-10)
        for key in ("tiny32", "tiny16"):
            yield _probe("tiny_identity", got[key], ref[key], atol=0, details=(("input", key),))


def _lookup_inputs(seed, shape, lanes):
    n, tail, d = shape["n"], shape["tail"], shape["d"]
    ids = np.array([0, 3, 3, 2**31+7, 2**32+7, -3, n+1], np.int64)
    grad = np.ones((len(ids), d))
    prefix = lane_values(seed, (tail + 1, d), lanes)
    prefix[:, -2], prefix[:, -1] = 1, 0
    inactive = np.zeros_like(prefix, dtype=bool)
    inactive[:, -1] = True
    return (dict(ids=ids, grad=grad, prefix=prefix, n=np.asarray(n)),
            dict(prefix=inactive, grad=(ids == 0)[:, None], ids=ids == 0))


def _lookup(inputs, *, fault=None, reference=False):
    n, ids, grad, prefix = (inputs[key] for key in ("n", "ids", "grad", "prefix"))
    if fault == "int32_narrowing_shortlist":
        ids = ids.astype(np.int32)
    valid = (ids > 0) & (ids < n)
    dw = np.zeros((int(n), grad.shape[-1]))
    if reference:
        dw = (np.arange(n)[:, None] == ids[valid]).astype(float) @ grad[valid]
    else:
        np.add.at(dw, ids[valid], grad[valid])
    live = prefix[:, :-1].copy()
    if fault == "tail_mask_off_by_1":
        live[:, -1] = 0
    if fault == "oob_pad_poison_read":
        live[:, -1] += prefix[:, -1]
    return dict(dw=dw, prefix=live)


def _lookup_probes(op, inputs, got, ref, tier, checks):
    if "invariants" in checks:
        yield _probe("logical_tail", got["prefix"][:, -1], ref["prefix"][:, -1], atol=0)
        yield _probe("wide_index", got["dw"], ref["dw"], atol=0)
        yield _probe("sentinel", got["dw"][0], np.zeros_like(got["dw"][0]), atol=0)


_STATEFUL = dict(gated_deltanet=_Delta, topk_moe=_Router)
_PURE = dict(quant_gemm=_gemm, causal_flash_attn=_attention,
             norm_swiglu_rope_ce=_norm, shortlist_dw_prefix=_lookup)


def make_case_operator(name, mutation=None, *, reference=False):
    if name not in CORE_OPS or mutation is not None and MUTATIONS.get(mutation) != name:
        raise ValueError("unknown case or incompatible mutation")
    if name in _PURE:
        return partial(_PURE[name], fault=mutation, reference=reference)
    return _STATEFUL[name](fault=mutation, reference=reference)


def builtin_cases() -> tuple[CaseSpec, ...]:
    def case(name, family, dims, inputs, probes, extra=(), **options):
        policy = AtomicPolicy.BOUNDED_ATOMIC_SUM if name == "topk_moe" else AtomicPolicy.DETERMINISTIC
        defaults = tuple((k, default) for k, default, _ in dims)
        metadata = (("minimum", tuple((k, minval) for k, _, minval in dims)),)
        if name == "norm_swiglu_rope_ce":
            metadata += (("alignment", (("d", 2),)),)
        return CaseSpec(name, family, policy, ("forward", "poison", "invariants") + extra, defaults,
                        inputs, partial(make_case_operator, name), partial(make_case_operator, name, reference=True),
                        metadata=metadata, probes=probes, **options)

    return (
        case("quant_gemm", "codec", (("n", 5, 1), ("k", 65, 64)), _gemm_inputs, _gemm_probes),
        case("causal_flash_attn", "attention", (("t", 7, 3), ("d", 4, 1), ("window", 4, 2)),
             _attn_inputs, _attn_probes, ("adjoint",)),
        case("gated_deltanet", "recurrence", (("batch", 3, 2), ("t", 5, 2), ("d", 4, 1)),
             _delta_inputs, _delta_probes),
        case("topk_moe", "routing", (("experts", 5, 3),), _moe_inputs, _moe_probes, ("atomic",),
             output_policies=(("ids", AtomicPolicy.DETERMINISTIC),
                              ("weights", AtomicPolicy.DETERMINISTIC),
                              ("mass", AtomicPolicy.BOUNDED_ATOMIC_SUM),
                              ("dispatch", AtomicPolicy.PERMUTATION_EQUIVALENT)),
             atomic_inputs=_moe_atomic_inputs),
        case("norm_swiglu_rope_ce", "normalization", (("d", 8, 2),), _norm_inputs, _norm_probes),
        case("shortlist_dw_prefix", "lookup", (("n", 11, 8), ("tail", 7, 1), ("d", 4, 1)),
             _lookup_inputs, _lookup_probes),
    )


# Priority cases


def _kv_inputs(seed, shape, lanes):
    kv = lane_values(seed, (2, 3, shape["width"]), lanes)
    inactive = np.zeros_like(kv, dtype=bool)
    inactive[:, :, -1] = True
    return {"kv": kv}, {"kv": inactive}


def _kv_scaled(inputs):
    return inputs["kv"][:, :, :-1] * np.array([16., 32.])[:, None, None]


def _kv_candidate(inputs):
    if "vjp_cotangent" in inputs:
        def commit(k, value):
            return kernel_numpy("KVQuantCommit", (k, value), attrs={"codec": "fp8"})

        z, u = inputs["kv"][:, :, :-1], inputs["vjp_cotangent"]
        _, grads = vjp_numpy(commit, z[:, 0], z[:, 1], cotangent=(u[:, 0], u[:, 1]))
        return {"kv_vjp": np.stack(grads, axis=1)}
    return {"codes": swar_e4m3fn_pack(_kv_scaled(inputs))}


def _fp8_magnitudes():
    # Positive finite E4M3FN levels, including subnormals and saturation.
    exponent, fraction = np.divmod(np.arange(127), 8)
    return np.where(exponent == 0, fraction / 512., (1 + fraction / 8.) * 2.**(exponent - 7))


def _kv_reference(inputs):
    x = _kv_scaled(inputs).astype(np.float32)
    levels = _fp8_magnitudes()
    cuts = (levels[:-1] + levels[1:]) * .5
    lo = np.searchsorted(cuts, np.abs(x), side="left")
    hi = np.searchsorted(cuts, np.abs(x), side="right")
    code = np.where(lo % 2, hi, lo) + 128 * np.signbit(x)
    return {"codes": code.astype(np.uint8)}


def _kv_surrogate(x):
    """Identity straight-through primal, with no derivative through rounding."""
    return x


def _kv_probes(op, inputs, got, ref, tier, checks):
    if "adjoint" not in checks:
        return
    mag = _fp8_magnitudes()
    levels = np.r_[-mag[:0:-1], mag]
    scale = 1. / np.array([16., 32.])[:, None, None]
    x = project_interior(inputs["kv"][:, :, :-1], levels=levels, scale=scale)
    rng = np.random.default_rng(5)
    v, u = rng.choice([-1., 1.], (2, *x.shape))

    def vjp(z, cotangent):
        # Snapshot this call's evidence before another launch can reuse its storage.
        nonlocal observed
        kv = inputs["kv"].copy()
        kv[:, :, :-1] = z
        observed = np.copy(op(dict(kv=kv, vjp_cotangent=cotangent.copy()))["kv_vjp"])
        return observed

    def cell(z):
        # Both signs of zero represent the same decoded cell.
        return np.searchsorted((levels[:-1] + levels[1:]) / 2, z / scale)

    observed = None
    record = check_anchored_adjoint(lambda z, d: d, vjp, x, v, u, ref_vjp=lambda z, c: c)
    yield record, observed, u
    record = check_surrogate_fd(_kv_surrogate, vjp, x, v, u, cell=cell)
    yield record, observed, u


_SPARSE_ATTRS = dict(H=1, KV=1, HD=8, index_dim=8, block_size=2, budget=2,
                     eps=1e-6, rope_dim=2, theta=10000.)
_SPARSE_OUTPUTS = ("out", "key", "value", "blocks", "raw")


def _sparse_inputs(seed, shape, lanes):
    # Keep two whole future rows in the kernel to test pre-projection masking.
    x = np.tanh(lane_values(seed, (5, 8, 8), lanes))
    inactive = np.zeros_like(x, dtype=bool)
    inactive[:, :, 6:] = True
    return {"x": x}, {"x": inactive}


def _sparse_candidate(inputs):
    q, k, v, index, raw = np.moveaxis(inputs["x"], 1, 0)

    def attend(values, keys, norm):
        # Inactive raw blocks can legitimately sum +inf and -inf.
        with np.errstate(invalid="ignore"):
            weights = (np.zeros(8), norm, np.zeros(8), np.zeros(8))
            return kernel_numpy("SparseIndexerAttention", (q, keys, values, index, raw),
                                weights, _SPARSE_ATTRS)

    if "vjp_cotangent" in inputs:
        def read(keys, norm):
            return attend(v, keys, norm)[0][:, :6]

        _, (dk, dw) = vjp_numpy(read, k, np.zeros(8), cotangent=inputs["vjp_cotangent"])
        return dict(key_vjp=dk, norm_vjp=dw)

    outputs = attend(v, k, np.zeros(8))
    result = {key: y.data[:, :6].copy() for key, y in zip(_SPARSE_OUTPUTS, outputs, strict=True)}
    # The attention op does not expose its selection. Use basis values to
    # recover every selected token from positive softmax weights.
    weights = attend(np.broadcast_to(np.eye(8), v.shape), k, np.zeros(8))[0].data[:, :6]
    result["selected_ids"] = np.where(weights > 0, np.arange(8), -1)
    return result


def _sparse_reference(inputs):
    q, k, v, index, raw = np.moveaxis(inputs["x"][:, :, :6], 1, 0)

    def rotate(x, time):
        y = x.copy()
        a, b = x[..., 0], x[..., 1]
        y[..., 0] = a * np.cos(time) - b * np.sin(time)
        y[..., 1] = a * np.sin(time) + b * np.cos(time)
        return y

    def project(x, time):
        return rotate(x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-6), time)

    cotangent = inputs.get("vjp_cotangent")
    dk = np.zeros_like(k)
    q, k, index = (project(x, np.arange(6)) for x in (q, k, index))
    blocks = np.zeros_like(raw)
    blocks[:, 1::2] = project((raw[:, ::2] + raw[:, 1::2]) / 2, np.arange(0, 6, 2))
    out = np.empty_like(v)
    selected = np.full(v.shape, -1, dtype=np.int64)
    for b, t in np.ndindex(q.shape[:2]):
        scores = np.maximum(blocks[b, 1:t+1:2] @ index[b, t], 0.)
        _, ids = ref_sparse_indexer_indices(scores, t+1, block_size=2, budget=2)
        selected[b, t, ids] = ids
        logits = (k[b, ids] @ q[b, t]) / np.sqrt(8.)
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        out[b, t] = weights @ v[b, ids]
        if cotangent is not None:
            # Hold the discrete selection fixed. Differentiate each live
            # softmax over its gathered rows, then undo rotation and RMSNorm.
            dw = v[b, ids] @ cotangent[b, t]
            ds = weights * (dw - weights @ dw)
            dk[b, ids] += ds[:, None] * q[b, t] / np.sqrt(8.)
    if cotangent is not None:
        keys = inputs["x"][:, 1]
        live = keys[:, :6]
        rms = np.sqrt(np.mean(live**2, axis=-1, keepdims=True) + 1e-6)
        unit = live / rms
        dunit = rotate(dk, -np.arange(6))
        product = unit * dunit
        grad = np.zeros_like(keys)
        grad[:, :6] = (dunit - unit * product.mean(-1, keepdims=True)) / rms
        return dict(key_vjp=grad, norm_vjp=product.sum((0, 1)))
    return dict(out=out, key=k, value=v, blocks=blocks, raw=raw, selected_ids=selected)


def _sparse_probes(op, inputs, got, ref, tier, checks):
    if "poison" not in checks:
        return
    x = inputs["x"]
    u = np.ones_like(ref["out"])

    def pullback(data):
        outputs = op(dict(x=data, vjp_cotangent=u.copy()))
        return {name: np.copy(outputs[name]) for name in ("key_vjp", "norm_vjp")}

    # A mask applied after the RMS projection can pass forward tests but
    # contaminate the shared norm weight gradient via 0 * NaN.
    poisoned = x.copy()
    poisoned[:, 1, 6:] = np.nan
    expected = _sparse_reference(dict(x=x, vjp_cotangent=u))
    clean = pullback(x.copy())
    for name in clean:
        yield _probe("clean_" + name, clean[name], expected[name])
    dirty = pullback(poisoned)
    for name in clean:
        yield _probe("pre_mask_" + name, dirty[name], clean[name])


def priority_cases() -> tuple[CaseSpec, ...]:
    policy = AtomicPolicy.DETERMINISTIC
    basic = ("forward", "poison")
    return (
        CaseSpec("kv_quant_commit", "codec", policy, basic + ("adjoint",),
                 (("width", 8),), _kv_inputs, lambda: _kv_candidate, lambda: _kv_reference,
                 surrogate_primal=_kv_surrogate, probes=_kv_probes),
        CaseSpec("sparse_indexer_attention", "attention", policy, basic, (),
                 _sparse_inputs, lambda: _sparse_candidate, lambda: _sparse_reference,
                 probes=_sparse_probes),
    )
