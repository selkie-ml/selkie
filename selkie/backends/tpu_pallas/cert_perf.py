"""Paired, fenced microbenchmarks. Rates use logical work, not counter samples."""
from functools import partial
from statistics import median
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np

from .kernels.chunked_gated_deltanet import chunked_gated_deltanet
from .kernels.flash_attn_fp8_kv import flash_attn_fp8_kv
from .kernels.w8a8_dense import w8a8_dense


def _recurrent(state, q, k, v, log_decay, beta):
    def step(s, features):
        qi, ki, vi, decay, strength = features
        s = s * jnp.exp(decay)[..., None, None]
        innovation = strength[..., None] * (vi - jnp.sum(s * ki[..., None, :], -1))
        s = s + innovation[..., None] * ki[..., None, :]
        return s, jnp.sum(s * qi[..., None, :], -1)

    end, y = jax.lax.scan(step, state, tuple(x.swapaxes(0, 1) for x in (q, k, v, log_decay, beta)))
    return y.swapaxes(0, 1), end


def _pairs(arch, interpret, quick):
    from .cert_cases import moe_pair

    rng = np.random.default_rng(453)
    options = dict(arch=arch, interpret=interpret)
    m, k, n = (16, 512, 256) if quick else (128, 2048, 1024)
    dense = tuple(rng.integers(-128, 128, s, dtype=np.int8) for s in ((m, k), (n, k)))
    yield ("w8a8_dense", 2*m*k*n, 0.,
           ("single", partial(w8a8_dense, **options), dense),
           ("split_k_2", partial(w8a8_dense, split_k=2, **options), dense))

    rows, length = (8, 256) if quick else (32, 2048)
    q = rng.standard_normal((1, rows, 4, 128), dtype=np.float32)
    # Round-trip the same cache through both formats before timing.
    raw = rng.standard_normal((2, 1, length, 1, 128), dtype=np.float32)
    codes = raw.astype(jnp.float8_e4m3fn)
    bf = tuple((x.astype(np.float32) / scale).astype(jnp.bfloat16)
               for x, scale in zip(codes, (16, 32)))
    flash = partial(flash_attn_fp8_kv, **options)
    yield ("flash_attn_fp8_kv", 4*q.size*length, 1e-4,
           ("fp8", flash, (q, *codes.view(np.uint8))), ("bf16", flash, (q, *bf)))

    packed, baseline = moe_pair(arch, interpret)
    _, weights, ids, _ = packed.args
    _, twice_hidden, width = weights.gu_shape
    yield ("ragged_gmm_moe", 3*ids.size*width*twice_hidden, max(packed.tol_abs, baseline.tol_abs),
           (packed.variant, packed.fn, packed.args), (baseline.variant, baseline.fn, baseline.args))

    m, h, d = (64, 1, 128) if quick else (512, 4, 128)
    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32) / np.float32(d**.5)

    args = (normal(1, h, d, d), *(normal(1, m, h, d) for _ in range(3)),
            np.full((1, m, h), -.03, np.float32), np.full((1, m, h), .5, np.float32))
    # Count the prediction, rank-one update and read on both arms.
    yield ("chunked_gated_deltanet", 6*m*h*d*d, 1e-4,
           ("chunked", partial(chunked_gated_deltanet, **options), args),
           ("recurrent", _recurrent, args))


def _compile(variant, fn, args):
    args = jax.block_until_ready(jax.device_put(args))
    compiled = jax.jit(fn).lower(*args).compile()

    def run():
        return jax.block_until_ready(compiled(*args))

    result = run()
    nbytes = sum(x.nbytes for x in jax.tree.leaves((args, result)))
    return run, result, dict(variant=variant, io_bytes=nbytes)


def _measure(family, ops, tol, a, b, iters, warmup):
    runs, outputs, arms = zip(_compile(*a), _compile(*b))
    for x, y in zip(*map(jax.tree.leaves, outputs), strict=True):
        if tol:
            np.testing.assert_allclose(np.asarray(x, np.float32), np.asarray(y, np.float32),
                                       atol=tol, rtol=0., equal_nan=False)
        else:
            np.testing.assert_array_equal(x, y)
    for _ in range(warmup):
        for run in runs:
            run()

    def timed(run):
        start = perf_counter_ns()
        run()
        return (perf_counter_ns() - start) / 1e6

    blocks = np.array([[timed(runs[i]) for i in (0, 1, 1, 0)] for _ in range(iters)])
    pairs = np.stack((blocks[:, (0, 3)], blocks[:, (1, 2)]), axis=0)
    rate = "int8_tops" if family == "w8a8_dense" else "mxu_tflops"
    for arm, samples in zip(arms, pairs):
        ms = float(np.median(samples))
        arm.update(ms=ms, hbm_gbs=arm["io_bytes"] / ms / 1e6,
                   drift_pct=float(100 * (np.median(samples[:, 1]/samples[:, 0]) - 1)))
        arm[rate] = ops / ms / 1e9
    means = pairs.mean(axis=2)
    return dict(a=arms[0], b=arms[1], abba_ms=blocks.tolist(), useful_ops=ops,
                ratio_a_over_b=float(median(means[0]/means[1])),
                drift_pct=max(abs(arm["drift_pct"]) for arm in arms), verdict="✓")


def abba_perf(arch, interpret, quick, iters, warmup):
    pairs = {family: _measure(family, ops, tol, a, b, iters, warmup)
             for family, ops, tol, a, b in _pairs(arch, interpret, quick)}
    return dict(pairs=pairs, iters=iters, warmup=warmup, platform="cpu" if interpret else "tpu",
                rate_basis="logical input/output bytes and dense-equivalent operations per fenced second")


def _opt_abba_pairs(arch, interpret):
    from ...numeric import bf16_fence_np as _bf
    from ...pack import pack_q4_g64, unpack_q4_g64
    from .kernels.ragged_gmm_moe import pack_moe_weights_tpu, ragged_dot_moe, ragged_gmm_moe
    from ml_dtypes import bfloat16

    rng = np.random.default_rng(917)
    opts = dict(arch=arch, interpret=interpret)

    # 1. w8a8_dense 512x4096x4096: new VMEM-reusing (256,512,512) vs old baseline (64,128,128)
    m, k, n = 512, 4096, 4096
    dense = tuple(rng.integers(-128, 128, s, dtype=np.int8) for s in ((m, k), (n, k)))
    yield ("w8a8_dense_512x4096x4096", 2 * m * k * n, 0.,
           ("opt_256x512x512", partial(w8a8_dense, tile_m=256, tile_n=512, tile_k=512, **opts), dense),
           ("base_64x128x128", partial(w8a8_dense, tile_m=64, tile_n=128, tile_k=128, **opts), dense))

    # 2. w8a8_dense 128x4096x4096 split_k=2: new (128,256,512) vs old (64,128,128)
    m2 = 128
    dense2 = (dense[0][:m2], dense[1])
    yield ("w8a8_dense_128x4096x4096_sk2", 2 * m2 * k * n, 0.,
           ("opt_128x256x512_sk2", partial(w8a8_dense, split_k=2, tile_m=128, tile_n=256, tile_k=512, **opts), dense2),
           ("base_64x128x128_sk2", partial(w8a8_dense, split_k=2, tile_m=64, tile_n=128, tile_k=128, **opts), dense2))

    # 3. flash_attn_fp8_kv S=8192: new tile_kv=512 vs old tile_kv=128 (uint8 FP8 KV)
    rows, length = 64, 8192
    q = rng.standard_normal((1, rows, 8, 128), dtype=np.float32)
    raw = rng.standard_normal((2, 1, length, 2, 128), dtype=np.float32)
    codes = raw.astype(jnp.float8_e4m3fn)
    fp8_args = (q, *codes.view(np.uint8))
    yield ("flash_attn_fp8_s8192_tile512_vs_128", 4 * q.size * length, 1e-4,
           ("opt_tile_kv_512", partial(flash_attn_fp8_kv, tile_kv=512, **opts), fp8_args),
           ("base_tile_kv_128", partial(flash_attn_fp8_kv, tile_kv=128, **opts), fp8_args))

    # 4. flash_attn_fp8_kv S=8192: FP8 (uint8, tile_kv=512) vs BF16 (tile_kv=256)
    bf_kv = tuple((x.astype(np.float32) / scale).astype(jnp.bfloat16)
                  for x, scale in zip(codes, (16, 32)))
    yield ("flash_attn_fp8_vs_bf16_s8192", 4 * q.size * length, 1e-4,
           ("fp8_u8_t512", partial(flash_attn_fp8_kv, tile_kv=512, **opts), fp8_args),
           ("bf16_t256", partial(flash_attn_fp8_kv, tile_kv=256, **opts), (q, *bf_kv)))

    # 5. chunked_gated_deltanet M=2048 H=4 D=128: optimized chunked vs recurrent
    md, hd, dd = 2048, 4, 128
    def normal(*shape):
        return rng.standard_normal(shape, dtype=np.float32) / np.float32(dd ** .5)

    d_args = (normal(1, hd, dd, dd), *(normal(1, md, hd, dd) for _ in range(3)),
              np.full((1, md, hd), -.03, np.float32), np.full((1, md, hd), .5, np.float32))
    yield ("chunked_gated_deltanet_m2048", 6 * md * hd * dd * dd, 1e-4,
           ("chunked_opt", partial(chunked_gated_deltanet, **opts), d_args),
           ("recurrent", _recurrent, d_args))

    # 6. ragged_gmm_moe realistic scale: E=16, M=64, K=2048, F=512, top_k=2
    e, mm, kk, ff, topk = 16, 64, 2048, 512, 2
    xm = (rng.normal(0., .5, (mm, kk)).astype(np.float32)).astype(bfloat16)
    ids = np.stack([rng.choice(e, size=topk, replace=False) for _ in range(mm)]).astype(np.int32)
    probs = rng.random((mm, topk), dtype=np.float32)
    probs /= probs.sum(axis=1, keepdims=True)
    gu = pack_q4_g64(rng.normal(0., .03, (e, 2 * ff, kk)).astype(np.float32))
    dn = pack_q4_g64(rng.normal(0., .03, (e, kk, ff)).astype(np.float32))
    packed = pack_moe_weights_tpu(gu, dn, arch=arch)
    gu_bf = _bf(unpack_q4_g64(*gu)).astype(bfloat16)
    dn_bf = _bf(unpack_q4_g64(*dn)).astype(bfloat16)
    yield ("ragged_gmm_moe_e16_m64_k2048_f512", 3 * ids.size * kk * (2 * ff), 0.05,
           ("packed_q4_swiglu", partial(ragged_gmm_moe, **opts), (xm, packed, ids, probs)),
           ("bf16_ragged_dot", lambda a, w, d, i, p: ragged_dot_moe(a, w, i, p, down=d),
            (xm, gu_bf, dn_bf, ids, probs)))


def opt_abba_perf(arch, interpret, iters, warmup):
    """Run paired optimization ABBA benchmarks across realistic TPU shapes."""
    pairs = {}
    failures = []
    for family, ops, tol, a, b in _opt_abba_pairs(arch, interpret):
        try:
            res = _measure(family, ops, tol, a, b, iters, warmup)
            res["speedup_b_over_a"] = 1.0 / res["ratio_a_over_b"]
            pairs[family] = res
        except Exception as exc:
            pairs[family] = dict(verdict="✗", error=f"{type(exc).__name__}: {exc}")
            failures.append(family)
    return pairs, failures
