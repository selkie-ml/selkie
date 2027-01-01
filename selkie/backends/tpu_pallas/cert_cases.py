"""Deterministic TPU fixtures with host oracles independent of the measured kernels."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from ml_dtypes import bfloat16, float8_e4m3fn

from ...autodiff import ShardingPlan, build_training_graph, eval_training_step_numpy
from ...contracts import OrderPolicy
from ...lower.tpu_ir import TpuKernelLaunch
from ...lower.tpu_schedule import TpuSchedule
from ...models.llama import llama3_8b
from ...numeric import bf16_fence_np as _bf
from ...numpy_ref import _weight, quantize_int8, ref_sparse_indexer_indices
from ...pack import pack_q4_g64, unpack_q4_g64
from . import train_emit
from .emit import emit
from .kernels.primitives import tile_size
from .kernels.ragged_gmm_moe import pack_moe_weights_tpu, ragged_dot_moe


@dataclass(frozen=True)
class Case:
    family: str
    variant: str
    fn: Callable
    args: tuple
    expected: object
    tol_abs: float
    vmem_bytes: int | None = None


def _normal(rng, shape, scale=.35):
    return rng.normal(0., scale, shape).astype(np.float32)


def _dense_cases(bind, arch, rng):
    family = "w8a8_dense"
    t = tile_size(arch)
    x = rng.integers(-128, 128, (7, 1031), np.int8)
    w = rng.integers(-128, 128, (256, x.shape[1]), np.int8)
    # An odd accumulator above 2**24 detects an accidental FP32 reduction.
    x[0] = w[0] = -128
    x[0, -1] = w[0, -1] = -127
    acc = x.astype(np.int32) @ w.astype(np.int32).T
    yield Case(family, "default", bind(family), (x, w), acc, 0.)
    yield Case(family, "split_k=2", bind(family, split_k=2), (x, w), acc, 0.)

    raw = _normal(rng, x.shape)
    raw[0] = 0.
    codes, sx = quantize_int8(raw)
    sw = rng.uniform(.0001, .001, len(w)).astype(np.float32)
    projection = (codes.astype(np.int32) @ w.astype(np.int32).T).astype(np.float32) * (sx[:, None] * sw)

    def fused(a, weight, scale):
        return bind(family)(a, weight, weight_scale=scale)

    yield Case(family, "fused_float_int8", fused, (raw, w, sw), projection, 1e-4)
    schedule = TpuSchedule(family, 8, t, t, 2, 1, 16 << 20, "int32", "ordered", ("tpu_pipeline",))
    grid = (1, len(w) // t, (x.shape[1] + t - 1) // t)
    vmem = 2 * (8*t + t*t + 4*8*t + 4*(8*t + 8*128)) + 4*8*t
    launch = TpuKernelLaunch(family, ("projection",), grid, ("parallel", "parallel", "arbitrary"),
                             schedule, vmem, (), OrderPolicy.ORDERED)
    yield Case(family, "emit", bind(launch), (codes, w, sx, sw), projection, 1e-4, vmem)

    inject = _normal(rng, (4, x.shape[1]))
    rank = projection * .25
    expected = rank / (1 + np.exp(-rank)), 2 / (1 + np.exp(-.25 * raw @ inject.T))
    name = "hyper_connection_down_and_inject"
    yield Case(name, "four_streams", bind(name), (raw, w, inject, sw), expected, 1e-4)

    # The generic finite-output certificate uses only valid logical lanes.
    ids = np.full(64, -1, np.int32)
    ids[:3] = [7, 3, 7]
    name = "shortlist_w8a8"
    yield Case(name, "ordered_duplicates", bind(name, count=3), (raw, w, sw, ids),
               (_bf(projection[:, ids[:3]]), ids[:3]), 1e-4)


def _attention(q, k, v, visible):
    repeat = q.shape[2] // k.shape[2]
    k, v = (np.repeat(a.astype(np.float64), repeat, axis=2) for a in (k, v))
    logits = np.einsum("bmhd,bshd->bmhs", q, k) / np.sqrt(q.shape[-1])
    logits = np.where(visible[:, :, None], logits, -np.inf)
    p = np.exp(logits - logits.max(axis=-1, keepdims=True, initial=0.))
    p /= np.where(p.sum(-1, keepdims=True) > 0., p.sum(-1, keepdims=True), 1.)
    return np.einsum("bmhs,bshd->bmhd", p, v).astype(np.float32)


def _attention_cases(bind, rng):
    family = "flash_attn_fp8_kv"
    q = _normal(rng, (1, 3, 4, 128))
    k, v = (_normal(rng, (1, 263, 2, 128)) for _ in range(2))
    mask = np.zeros((1, 3, 263), bool)
    mask[:, 1, 257:] = True
    mask[:, 2, ::2] = True
    codes = tuple((a * s).astype(float8_e4m3fn).view(np.uint8) for a, s in ((k, 16), (v, 32)))
    decoded = tuple(a.view(float8_e4m3fn).astype(np.float32) / s for a, s in zip(codes, (16, 32)))
    yield Case(family, "uint8_fp8", bind(family), (q, *codes, mask), _attention(q, *decoded, mask), 1e-4)
    cache = k.astype(bfloat16), v.astype(bfloat16)
    causal = np.tri(3, 263, 260, dtype=bool)[None]
    yield Case(family, "bfloat16", bind(family), (q, *cache), _attention(q, *cache, causal), 1e-4)

    iq = rng.integers(-2, 3, (1, 3, 4, 128)).astype(np.float32)
    ik = rng.integers(-2, 3, (1, 5, 128)).astype(bfloat16)
    iq[0, 1] = 0.  # Ties must retain earlier blocks.
    dots = np.einsum("bmhd,bsd->bmhs", iq, ik.astype(np.float32))
    scores = np.maximum(dots, 0.).sum(2) * np.float32(128 ** -.5)
    name = "sparse_indexer_scores"
    yield Case(name, "complete_blocks", bind(name), (iq, ik, np.full((1, 3), 20, np.int32)), scores, 1e-4)
    qg = _normal(rng, (1, 3, 2, 512))
    q, gate = np.split(qg, 2, axis=-1)
    k, v = (_normal(rng, (1, 23, 1, 256)).astype(bfloat16) for _ in range(2))
    name = "sparse_indexer_attn"
    lengths = np.array([[0, 16, 23]], np.int32)
    for budget, variant in ((24, "dense"), (8, "sparse_eviction")):
        ids = np.full((1, 3, budget + 4), -1, np.int32)
        for i, n in enumerate(lengths[0]):
            _, tokens = ref_sparse_indexer_indices(scores[0, i, :n//4], n, budget=budget)
            ids[0, i, :len(tokens)] = tokens
        visible = (ids[..., None] == np.arange(k.shape[1])).any(axis=-2)
        expected = _attention(q, k, v, visible) / (1 + np.exp(-gate)), ids
        yield Case(name, variant, bind(name, budget=budget), (qg, k, v, iq, ik, lengths), expected, 1e-4)


def _swiglu_reference(x, gate_up, output, ids, probs):
    routed = np.einsum("md,mrnd->mrn", x.astype(np.float32), gate_up[ids])
    g, u = np.split(routed, 2, axis=-1)
    hidden = _bf(g * u / (1 + np.exp(-g)))
    return np.einsum("mr,mrf,mrdf->md", probs, hidden, output[ids])


def moe_pair(arch: str, interpret: bool):
    """Same routes and decoded weights for packed Q4 and native BF16 ragged dot."""
    rng = np.random.default_rng(625)
    family = "ragged_gmm_moe"
    x = _normal(rng, (8, 256), .8).astype(bfloat16)
    ids = np.array([[0, 2], [3, 0], [2, 3], [0, 3], [2, 0], [3, 2], [0, 2], [2, 3]], np.int32)
    probs = rng.random(ids.shape, dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    gu = pack_q4_g64(_normal(rng, (4, 256, 256), .045))
    down = pack_q4_g64(_normal(rng, (4, 256, 128), .06))
    packed = pack_moe_weights_tpu(gu, down, arch=arch)
    gate_up, output = (_bf(unpack_q4_g64(*w)) for w in (gu, down))
    expected = _swiglu_reference(x, gate_up, output, ids, probs)
    fn = emit(family, arch=arch, interpret=interpret)
    candidate = Case(family, "packed_q4_swiglu", fn, (x, packed, ids, probs), expected, .01)

    def native(a, w, d, indices, mix):
        return ragged_dot_moe(a, w, indices, mix, down=d)

    args = x, gate_up.astype(bfloat16), output.astype(bfloat16), ids, probs
    return candidate, Case(family, "bf16_ragged_dot", native, args, _bf(expected), .01)


def _moe_cases(bind, arch, interpret, rng):
    packed, _ = moe_pair(arch, interpret)
    family = packed.family
    x, _, ids, probs = packed.args
    q4 = pack_q4_g64(_normal(rng, (4, 17, 256), .045))
    nv_rng = np.random.default_rng(626)

    def nvfp4(n, k):
        words = nv_rng.integers(0, 2**32, (4, n, k//8), np.uint32)
        scales = nv_rng.integers(36, 72, (4, n, k//16), np.uint8)
        return words, scales, nv_rng.uniform(20, 42, 4).astype(np.float32)

    # W4A8 applies the group metadata after integer dots. Its reference
    # therefore uses dequantized activations and unrounded FP32 weights.
    codes, sx = quantize_int8(x)
    for codec, bank, a16, a8 in (
        ("q4_g64", q4, "unpacked_q4", "unpacked_q4_w4a8"),
        ("nvfp4", nvfp4(17, 256), "unpacked_nvfp4_w4a16", "unpacked_nvfp4_w4a8"),
    ):
        decoded = _weight(bank, codec)
        for name, mode, a, w in (
            (a16, "w4a16", x.astype(np.float32), _bf(decoded)),
            (a8, "w4a8", codes * sx[:, None], decoded),
        ):
            expected = np.einsum("md,mrnd,mr->mn", a, w[ids], probs)
            yield Case(family, name, bind(family, codec=codec, mode=mode),
                       (x, bank, ids, probs), expected, 1e-4)
    yield packed
    gu, down = nvfp4(256, 256), nvfp4(256, 128)
    panels = pack_moe_weights_tpu(gu, down, codec="nvfp4", arch=arch)
    gate_up, output = (_bf(_weight(w, "nvfp4")) for w in (gu, down))
    expected = _swiglu_reference(x, gate_up, output, ids, probs)
    yield Case(family, "packed_nvfp4_swiglu", bind(family), (x, panels, ids, probs), expected, .01)


def _delta_cases(bind, rng):
    s = _normal(rng, (1, 2, 12, 16))
    q, k = (_normal(rng, (1, 67, 1, 16), .2) for _ in range(2))
    v = _normal(rng, (1, 67, 2, 12))
    decay = -np.abs(_normal(rng, (1, 67, 2), .1))
    beta = rng.uniform(.15, .8, decay.shape).astype(np.float32)
    args = s, q, k, v, decay, beta

    def recurrence(parents):
        states = {-1: s.astype(np.float64)}
        outputs, innovations = [], []
        for i, parent in enumerate(parents):
            prior = states[parent] * np.exp(decay[:, i, :, None, None].astype(np.float64))
            key = k[:, i, :, :, None]
            u = beta[:, i, :, None] * (v[:, i] - (prior @ key)[..., 0])
            states[i] = prior + u[..., None] * key.swapaxes(-1, -2)
            outputs.append((states[i] @ q[:, i, :, :, None])[..., 0])
            innovations.append(u)
        return np.stack(outputs, 1).astype(np.float32), np.stack(innovations, 1).astype(np.float32), states[i]

    y, _, final = recurrence(range(-1, q.shape[1] - 1))
    name = "chunked_gated_deltanet"
    yield Case(name, "chunk_tail", bind(name), args, (y, final.astype(np.float32)), 1e-4)
    parents = (-1, 0, 0, 2)
    y, u, final = recurrence(parents)
    journal = k[:, :4], u, np.exp(decay[:, :4])
    name = "verify_delta"
    short = (s, *(a[:, :4] for a in args[1:]))
    yield Case(name, "tree", bind(name, parents=parents), short, (y, journal), 1e-4)
    poisoned = tuple(a.copy() for a in journal)
    for a in poisoned:
        a[:, 1] = np.nan
    name = "commit_delta"
    path = np.array([[0, 2, 3, -1]], np.int32)
    yield Case(name, "rejected_nan", bind(name, parents=parents), (s, poisoned, path),
               final.astype(np.float32), 1e-4)


def kernel_cases(arch: str, interpret: bool):
    rng = np.random.default_rng(720)
    bind = partial(emit, arch=arch, interpret=interpret)
    yield from _dense_cases(bind, arch, rng)
    yield from _attention_cases(bind, rng)
    yield from _moe_cases(bind, arch, interpret, rng)
    yield from _delta_cases(bind, rng)

    name = "post_qkv_rope_kv_write"
    token = _normal(rng, (1, 8, 128))
    pos = np.int32(17)
    angle = pos * 1e6 ** (-np.arange(64) / 64)
    u, v = np.split(token[:, :6], 2, axis=-1)
    rotated = np.concatenate((u*np.cos(angle) - v*np.sin(angle), u*np.sin(angle) + v*np.cos(angle)), -1)
    pair = np.stack((rotated[:, 4:], token[:, 6:])).astype(bfloat16)
    yield Case(name, "neox", bind(name, n_heads=4, kv_heads=2), (token.reshape(1, -1), pos),
               (rotated[:, :4].reshape(1, 2, 2, 128), pair), 1e-4)


def _rms_reference(x, norm, proj):
    normalized = x / jnp.sqrt(jnp.mean(x**2, axis=-1, keepdims=True) + 1e-6)
    return jnp.einsum("nd,d,pd->np", normalized, norm, proj)


def _moe_reference(x, gu, down, router, *, top_k):
    logits = x @ router.T
    ranked = jnp.argsort(-logits, axis=1)[:, :top_k]
    selected = jnp.zeros_like(logits, dtype=bool).at[jnp.arange(len(x))[:, None], ranked].set(True)
    gates = jax.nn.softmax(jnp.where(selected, logits, -jnp.inf))
    # Dense evaluation includes all experts. Selection is applied at the end.
    g, u = jnp.split(jnp.einsum("md,efd->mef", x, gu), 2, axis=-1)
    return jnp.einsum("me,mef,edf->md", gates, jax.nn.silu(g) * u, down)


def _delta_reference(state, q, k, v, decay, beta):
    q, k = (jnp.repeat(a, v.shape[2] // q.shape[2], axis=2) for a in (q, k))

    def step(s, row):
        query, key, value, log_gain, strength = row
        prior = s * jnp.exp(log_gain)[..., None, None]
        error = value - jnp.einsum("bhk,bhkv->bhv", key, prior)
        updated = prior + key[..., None] * (strength[..., None] * error)[..., None, :]
        return updated, jnp.einsum("bhk,bhkv->bhv", query, updated)

    rows = tuple(x.swapaxes(0, 1) for x in (q, k, v, decay, beta))
    final, y = jax.lax.scan(step, state, rows)
    return y.swapaxes(0, 1), final


def _ce_reference(h, w, *, targets, softcap):
    raw = h @ w.T
    logp = jax.nn.log_softmax(softcap * jnp.tanh(raw / softcap))
    live = targets != -100
    gold = logp[jnp.arange(len(h)), jnp.maximum(targets, 0)]
    return -jnp.sum(jnp.where(live, gold, 0.)) / live.sum()


def _with_vjp(fn, cotangent, *args):
    value, pullback = jax.vjp(fn, *args)
    return value, pullback(cotangent)


def training_cases(arch: str, interpret: bool):
    """Exercise every input cotangent, including the final state and null sink."""
    rng = np.random.default_rng(128)

    def samples(*shapes):
        return tuple(_normal(rng, shape) for shape in shapes)

    def case(kernel, ref, args, **options):
        # Keep the reference off the accelerator, even in a live TPU process.
        with jax.default_device(jax.devices("cpu")[0]):
            dy = jax.tree.map(lambda a: _normal(rng, a.shape), jax.eval_shape(ref, *args))
            expected = jax.device_get(jax.jit(partial(_with_vjp, ref))(dy, *args))
        fn = partial(kernel, interpret=interpret, **options)
        return Case("train_emit", kernel.__name__, partial(_with_vjp, fn), (dy, *args), expected, 1e-4)

    args = samples((5, 8), (8,), (6, 8))
    yield case(train_emit.rms_projection_vjp, _rms_reference, args)
    args = samples((7, 8), (4, 10, 8), (4, 8, 5), (4, 8))
    yield case(train_emit.ragged_moe_ffn_vjp, partial(_moe_reference, top_k=2), args, top_k=2)
    state, q, k, v, decay, beta = samples((1, 2, 5, 3), (1, 7, 1, 5), (1, 7, 1, 5),
                                          (1, 7, 2, 3), (1, 7, 2), (1, 7, 2))
    args = state, q, k, v, -np.abs(decay), 1 / (1 + np.exp(-beta))
    yield case(train_emit.gated_deltanet_vjp, _delta_reference, args, chunk_c=3)
    targets = np.array([0, 12, 7, -100, -100, -100, 5], np.int32)
    ce = partial(_ce_reference, targets=targets, softcap=.7)
    yield case(train_emit.tiled_linear_ce_vjp, ce, samples((7, 8), (13, 8)),
               targets=targets, chunk_size=3, v_tile=5, softcap=.7)

    model = llama3_8b(layers=1, d_model=8, vocab=32, head_dim=4, n_heads=2, kv_heads=1, ffn_dim=16)
    graph = build_training_graph(model, seq_len=5)
    source = train_emit.emit_jax_training_module(graph, None, ShardingPlan(), arch=arch)
    module = {}
    exec(compile(source, "<emitted training module>", "exec"), module)
    fn = module["build_jax_training_step"](interpret=interpret)
    params = {w.name: _normal(rng, w.shape, .15) for w in graph.canonical_weights}
    tokens = np.array([[2, 3, 4, 3, 7]], np.int32)
    labels = np.array([[3, 4, 3, 7, -100]], np.int32)
    expected = eval_training_step_numpy(graph, params, tokens, labels)
    yield Case("train_emit", "emit_jax_training_module", fn, (params, tokens, labels), expected, 1e-4)
