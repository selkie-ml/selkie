"""Wave 63A host contracts and numerical oracles."""
from dataclasses import FrozenInstanceError, replace
from hashlib import sha256
import json
import struct
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.numeric import bf16_fence_np
from selkie.quality_uplift import (
    EpilogueAttrs, TransformManifest, apply_dyadic_qk_scale, apply_smoothquant_then_lsq,
    build_transform_repack_manifest, compute_smoothquant_scales, epilogue_attrs_from_manifest,
    expand_paired_scales, fold_smoothquant, kv_fwht_b64, kv_k_smooth_paired_dyadic,
    lsq_sym_scale, repack_bundle_with_manifest, validate_quality_policy,
)
from selkie.repack_cache import RepackCache, build_manifest, cache_key
from selkie.rope import RoPESpec, apply_rope_reference
from selkie.weight_bundle import (QuantSchemeSpec, RepackRoute, TargetSlotSpec, WeightBundle,
                                  decode_bf16)


DIGESTS = ("a" * 64, "b" * 64, "c" * 64)


def test_manifest_identity_and_immutability():
    from copy import deepcopy

    tensors = dict(smooth_s=np.arange(1, 13, dtype="f4").reshape(2, 2, 3),
                   gamma_fp32=np.arange(12, dtype="f4").reshape(2, 2, 3),
                   kv_s_paired=np.ones((2, 1, 4), "f2"))
    m = TransformManifest(*DIGESTS, **tensors, kv_mode="paired_smooth")
    digest = m.content_sha256
    assert len(bytes.fromhex(digest)) == 32
    with pytest.raises(FrozenInstanceError):
        m.lsq_enabled = False
    summary = json.loads(json.dumps(m.to_metadata_dict()))
    assert summary["content_sha256"] == digest
    cloned = deepcopy(m)
    assert cloned.content_sha256 == digest
    for name, a in tensors.items():
        frozen = getattr(m, name)
        assert frozen.flags.c_contiguous and not frozen.flags.writeable
        assert not cloned.__getattribute__(name).flags.writeable
        assert not np.shares_memory(frozen, a)
        with pytest.raises(ValueError):
            frozen.flat[0] = 0
        # Mutating view metadata (shape/dtype) on a returned view must not alter manifest state.
        frozen.shape = (a.size,)
        assert getattr(m, name).shape == a.shape
        assert m.content_sha256 == digest
        assert summary["tensors"][name] == dict(
            shape=list(a.shape), dtype=a.dtype.name,
            sha256=sha256(a.astype(a.dtype.newbyteorder("<")).tobytes()).hexdigest())
        assert replace(m, **{name: np.asfortranarray(a)}).content_sha256 == digest
        for i in range(a.size):
            changed = a.copy()
            changed.flat[i] += 1
            assert replace(m, **{name: changed}).content_sha256 != digest
        a.fill(0)
        assert m.content_sha256 == digest

    for changes in (dict(bundle_sha256="d"*64), dict(cal_sha256="d"*64),
                    dict(spec_sha256="d"*64), dict(schema_version=2), dict(lsq_enabled=False),
                    dict(fp32_master_residual=False), dict(res_fp32_chunk=1),
                    dict(quant_regime="W4A8"), dict(smooth_s=None), dict(gamma_fp32=None),
                    dict(kv_s_paired=None, kv_mode="fwht_b64"),
                    dict(kv_s_paired=m.kv_s_paired.reshape(2, 2, 2))):
        assert replace(m, **changes).content_sha256 != digest


def test_manifest_validation():
    m = TransformManifest(*DIGESTS)
    for field in ("bundle_sha256", "cal_sha256", "spec_sha256"):
        for bad in ("A"*64, "f"*63, "g"*64, b"a"*64, None):
            with pytest.raises(ValueError):
                replace(m, **{field: bad})
    for changes in (dict(kv_mode="other"), dict(kv_mode="paired_smooth"),
                    dict(kv_s_paired=np.ones((2, 2, 4), "f2")), dict(lsq_enabled=1),
                    dict(fp32_master_residual=0), dict(res_fp32_chunk=True),
                    dict(res_fp32_chunk=0), dict(res_fp32_chunk=2049), dict(quant_regime=""),
                    dict(schema_version=0), dict(schema_version=True),
                    dict(smooth_s=np.zeros((2, 1, 3), "f4")),
                    dict(gamma_fp32=np.ones((2, 1, 3), "f4"))):
        with pytest.raises(ValueError):
            replace(m, **changes)
    for field in ("smooth_s", "gamma_fp32", "kv_s_paired"):
        dtype = "f2" if field == "kv_s_paired" else "f4"
        for bad in (np.ones((2, 2, 4)), np.ones((2, 4), dtype), np.ones((0, 2, 4), dtype),
                    np.full((2, 2, 4), np.nan, dtype)):
            with pytest.raises(ValueError):
                replace(m, **{field: bad}, kv_mode="paired_smooth" if dtype == "f2" else "fwht_b64")
    for bad in (0., -1., 1.5, 32., 1/32, np.inf):
        with pytest.raises(ValueError):
            replace(m, kv_s_paired=np.full((2, 1, 4), bad, "f2"), kv_mode="paired_smooth")
    for shape in ((1, 2, 3), (2, 2, 4)):
        with pytest.raises(ValueError):
            replace(m, smooth_s=np.ones((2, 3, 3), "f4"), gamma_fp32=np.ones(shape, "f4"))


def test_epilogue_contract():
    m = TransformManifest(*DIGESTS)
    attrs = epilogue_attrs_from_manifest(m)
    assert attrs == EpilogueAttrs(k_pack_op="fwht_b64")
    with pytest.raises(FrozenInstanceError):
        attrs.k_pack_op = "none"
    with pytest.raises(ValueError):
        epilogue_attrs_from_manifest(m, a8_all_rfwht128=True)
    paired = replace(m, kv_mode="paired_smooth", kv_s_paired=np.ones((2, 1, 4), "f2"),
                     res_fp32_chunk=128, quant_regime="A8_all")
    assert epilogue_attrs_from_manifest(paired, a8_all_rfwht128=True) == EpilogueAttrs(
        128, True, "paired_dyadic_div", True, "A8_all")
    for changes in (dict(res_fp32_chunk=1.), dict(res_fp32_chunk=2049), dict(q_rope_mul_s=0),
                    dict(q_rope_mul_s=True), dict(k_pack_op="paired_dyadic_div"),
                    dict(k_pack_op="fwht_b128"), dict(a8_all_rfwht128=1),
                    dict(quant_regime="W4A8", a8_all_rfwht128=True)):
        with pytest.raises(ValueError):
            EpilogueAttrs(**changes)


def test_quality_policy():
    for regime in ("W4A16", "W4A8", "W8A8", "A8_all"):
        for op in ("fwht_b64", "kv_fwht_b64"):
            validate_quality_policy(quant_regime=regime, transform_op=op)
        if regime != "A8_all":
            with pytest.raises(ValueError, match="rfwht_b128"):
                validate_quality_policy(quant_regime=regime, transform_op="rfwht_b128")
    validate_quality_policy(quant_regime="A8_all", transform_op="rfwht_b128")
    with pytest.raises(ValueError, match="fwht_b128"):
        validate_quality_policy(quant_regime="W4A16", transform_op="fwht_b128")
    for mode in ("int_zp", "fp16zp", "asym_int_u4", "affine_f16", "affine_f32",
                 "affine_bf16", "asym_u8_1_16"):
        with pytest.raises(ValueError, match=mode):
            validate_quality_policy(quant_regime="W4A16", zero_mode=mode)
        validate_quality_policy(quant_regime="W4A16", zero_mode=mode, tier=1)
    for regime in ("W4A8", "Q4_G64", "q4_g64"):
        for changes in (dict(q5_svd_residual=True), dict(transform_op="q5_svd"),
                        dict(transform_op="q5_sparse")):
            with pytest.raises(ValueError, match="Q5"):
                validate_quality_policy(quant_regime=regime, **changes)
    with pytest.raises(ValueError, match="unknown transform_op"):
        validate_quality_policy(quant_regime="W4A16", transform_op="mystery_op")


def test_bf16_zero_ulp():
    # Every mantissa and every normal exponent with four safe shifts in both directions.
    positive = np.arange(5 << 7, 251 << 7, dtype=np.uint16)
    bits = np.concatenate((positive, positive | 0x8000)).reshape(-1, 1, 128)
    spec = RoPESpec("neox", 128, 128)
    q, k = bits, bits[::-1]

    def dot(a, b):
        return (decode_bf16(a).astype("f8") * decode_bf16(b)).sum(-1)

    baseline = dot(q, k)
    for exponent in range(-4, 5):
        scales = np.full((1, 64), 2.**exponent, "f2")
        sq, sk = apply_dyadic_qk_scale(q, k, scales, spec)
        for x, y, delta in ((q, sq, exponent), (k, sk, -exponent)):
            assert y.dtype == np.uint16
            np.testing.assert_array_equal(y & 0x807f, x & 0x807f)
            np.testing.assert_array_equal((y >> 7).astype(int), (x >> 7).astype(int) + delta)
        np.testing.assert_array_equal(dot(sq, sk), baseline)
    # Overflowing BF16 max finite must raise instead of emitting Inf.
    max_bf16 = np.full((1, 1, 128), 0x7f7f, dtype=np.uint16)
    with pytest.raises(ValueError, match="nonfinite BF16"):
        apply_dyadic_qk_scale(max_bf16, max_bf16, np.full((1, 64), 2., "f2"), spec)


@pytest.mark.parametrize("layout", ["neox", "interleaved"])
def test_exact_rope_commutation(layout):
    spec = RoPESpec(layout, 128, 128, theta=1e6)
    rng = np.random.default_rng(63)
    q, k = (rng.normal(size=(5, h, 128)).astype("f4") for h in (8, 2))
    s = kv_k_smooth_paired_dyadic(16*k, q, spec)
    assert np.unique(s).size > 1
    positions = np.array([0, 512, 8192, 32768, 131072])
    rq, rk = (apply_rope_reference(x, positions, spec) for x in (q, k))
    sq, sk = apply_dyadic_qk_scale(rq, rk, s, spec)
    for x, y in zip(apply_dyadic_qk_scale(q, k, s, spec), (sq, sk)):
        np.testing.assert_array_equal(apply_rope_reference(x, positions, spec), y)
    np.testing.assert_array_equal((sq * sk.repeat(4, axis=1)).sum(-1),
                                  (rq * rk.repeat(4, axis=1)).sum(-1))


@pytest.mark.parametrize("j,t,expected", [(42, 13600, 4), (50, 76800, 8)])
def test_neox_spike_g64_phase_invariance(j, t, expected):
    spec = RoPESpec("neox", 128, 128, theta=1e6)
    k = np.zeros((513, 1, 128), "f4")
    q = np.zeros_like(k)
    k[..., j], q[..., j+64] = 256., 1.
    kc, qc = (apply_rope_reference(x, np.arange(513), spec) for x in (k, q))
    assert np.max(abs(kc[..., j+64])) < .06 * 256
    pair = kv_k_smooth_paired_dyadic(kc, qc, spec)
    assert pair[0, j] == 16
    # Baseline uses the same dyadic fit independently on each scalar channel.
    a, b = (np.max(abs(x), axis=0) for x in (kc, qc))
    ratio = np.divide(a, b, out=np.ones_like(a), where=(a > 0) & (b > 0))
    naive = np.exp2(np.clip(np.rint(np.log2(np.sqrt(ratio))), -4, 4))
    rotated = apply_rope_reference(k[0], t, spec)
    assert rotated[0, j+64] > .9999 * 256
    _, paired = apply_dyadic_qk_scale(q[0], rotated, pair, spec)
    reference = apply_rope_reference(k[0] / 16, t, spec)

    def g64(x):
        group = x[..., 64:]
        return max(-float(group.min()) / 8, float(group.max()) / 7)

    baseline = g64(reference)
    naive_ratio, paired_ratio = g64(rotated / naive) / baseline, g64(paired) / baseline
    print(f"t={t} j={j} G64 naive={naive_ratio:g}x paired={paired_ratio:g}x "
          f"paired inflation={(paired_ratio-1)*100:.3f}%")
    assert naive_ratio == expected
    assert paired_ratio == 1.


@pytest.mark.parametrize("layout", ["neox", "interleaved"])
def test_partial_rotary_envelope_and_gqa(layout):
    spec = RoPESpec(layout, 8, 4)
    k = np.zeros((2, 3, 2, 8))
    q = np.zeros((2, 3, 6, 8))
    partner = 2 if layout == "neox" else 1
    k[0, 2, 0, [0, partner]] = (3, 4)
    q[1, 0, 2, 0] = 2.25  # hypot(3, 4) / 2.25 exceeds the rounding threshold of 2
    q[1, 1, 5, 0], k[0, 1, 1, 0] = 1024, 1
    q[..., 4:], k[..., 4:] = 2, 3
    s = kv_k_smooth_paired_dyadic(k, q, spec)
    assert s.dtype == np.float16
    np.testing.assert_array_equal(s, [[2, 1], [1/16, 1]])
    np.testing.assert_array_equal(kv_k_smooth_paired_dyadic(k, q, spec, k_min=-2),
                                  [[2, 1], [1/4, 1]])
    full = expand_paired_scales(s, spec)
    assert full.dtype == np.float16
    np.testing.assert_array_equal(full[:, [0, partner]], [[2, 2], [1/16, 1/16]])
    np.testing.assert_array_equal(full[:, 4:], 1)
    sq, sk = apply_dyadic_qk_scale(q, k, s, spec)
    assert sq.dtype == sk.dtype == np.float64
    np.testing.assert_array_equal(sq, q * full.repeat(3, axis=0))
    np.testing.assert_array_equal(sk, k / full)
    for bad in (s.astype("f4"), s[:, :1], s * 3, s * 32, s * np.nan):
        with pytest.raises(ValueError):
            expand_paired_scales(bad, spec)
    for x, y in ((k[0, 0], q[0, 0]), (k, q[0]), (k, q[..., :5, :]), (k[..., :4], q),
                 (k, q * np.nan)):
        with pytest.raises(ValueError):
            kv_k_smooth_paired_dyadic(x, y, spec)
    for lo, hi in ((-5, 4), (0, 5), (1, -1), (False, 1)):
        with pytest.raises(ValueError):
            kv_k_smooth_paired_dyadic(k, q, spec, k_min=lo, k_max=hi)


def test_gamma_fp32_fold():
    rng = np.random.default_rng(63)
    gamma, s, x = rng.uniform(.2, 3, (3, 1024)).astype("f4")
    weights = [rng.normal(size=(n, 1024)).astype("f4") for n in (8, 4, 4)]
    folded, scaled = fold_smoothquant(gamma, weights, s)
    assert folded.dtype == np.float32
    np.testing.assert_array_equal(folded, (gamma.astype("f8") / s).astype("f4"))
    for w, actual in zip(weights, scaled):
        np.testing.assert_array_equal(actual, w * s)
    ref = gamma * x
    np.testing.assert_allclose(folded * (s*x), ref, rtol=2e-7, atol=0)
    assert np.max(abs(bf16_fence_np(folded) * (s*x) - ref) / ref) > 1e-3


def test_smoothquant_outlier_and_fanout_guard():
    rng = np.random.default_rng(63)
    weights = [rng.uniform(.09, .11, (n, 128)).astype("f4") for n in (12, 3, 3)]
    weights[1][0, 65] = 2.
    act = np.full(128, .02)
    act[16] = 1e6
    act[65] = 1.
    raw = compute_smoothquant_scales(act, weights, group_size=None)
    guarded = compute_smoothquant_scales(act, weights)
    assert guarded.dtype == np.float32
    assert raw[16] == 100 and raw[65] == np.float32(2.**-.7)
    for regime, alpha in (("W4A16", .3), ("W4A8", .5), ("W8A8", .5), ("A8_all", .5)):
        actual = compute_smoothquant_scales(act, weights, quant_regime=regime, group_size=None)
        expected = compute_smoothquant_scales(act, weights, alpha=alpha, group_size=None)
        np.testing.assert_array_equal(actual, expected)

    def maxima(w):
        return abs(w).reshape(len(w), -1, 64).max(-1)

    for w in weights:
        assert np.all(maxima(w * raw)[:, 0] > 75 * maxima(w)[:, 0])
        assert np.all(maxima(w.astype("f8") * guarded) <= maxima(w))
    tiny = np.array([[1e-9, 1e-10], [.01, 1.]])
    s = compute_smoothquant_scales([1e6, 1.], [tiny], group_size=2)
    assert np.all((tiny*s).max(-1) <= tiny.max(-1))
    s_c11 = compute_smoothquant_scales([1e6, 1.], [tiny], group_size=2, group_max_guard_c=1.1)
    assert np.all((tiny.astype("f8") * s_c11).max(-1) <= 1.1 * tiny.max(-1) + 1e-15)
    np.testing.assert_array_equal(compute_smoothquant_scales(
        [0, 2, 1e-7], [np.array([[2, 0, 1]])], group_size=None, alpha=1),
        np.array([1, 1, .01], "f4"))


def test_smoothquant_invalid():
    x, w = np.ones(64), np.ones((2, 64))
    for act, weights in ((-x, [w]), (x, []), (x, [w, w.T]), (x, [w * np.inf]),
                         (x * np.nan, [w]), (x[None], [w])):
        with pytest.raises(ValueError):
            compute_smoothquant_scales(act, weights)
    for options in (dict(group_size=0), dict(group_size=3), dict(group_max_guard_c=0),
                    dict(group_max_guard_c=np.inf), dict(alpha=-.1), dict(alpha=1.1)):
        with pytest.raises(ValueError):
            compute_smoothquant_scales(x, [w], **options)
    for gamma, weights, scales in ((x, [w], -x), (x, [w], x[:-1]), (x, [], x),
                                   (x * np.inf, [w], x), (x, [w.T], x)):
        with pytest.raises(ValueError):
            fold_smoothquant(gamma, weights, scales)


def test_fwht_b64():
    h = kv_fwht_b64(np.eye(64))
    assert h.dtype == np.float64
    np.testing.assert_array_equal(h.T, h)
    np.testing.assert_array_equal(h.T @ h, np.eye(64))
    x, y = np.random.default_rng(63).normal(size=(2, 3, 2, 128))
    x_orig = x.copy()
    hx, hy = kv_fwht_b64(x), kv_fwht_b64(y)
    np.testing.assert_array_equal(x, x_orig)
    np.testing.assert_allclose(kv_fwht_b64(hx), x, atol=2e-15, rtol=0)
    np.testing.assert_allclose((hx*hy).sum(-1), (x*y).sum(-1), atol=2e-14, rtol=0)
    np.testing.assert_allclose(hx[..., 64:], x[..., 64:] @ h, atol=2e-15)
    assert kv_fwht_b64(x.astype("f2")).dtype == np.float32
    huge = np.full(64, 1e37, dtype=np.float32)
    huge_out = kv_fwht_b64(huge)
    assert np.isfinite(huge_out).all() and np.isclose(huge_out[0], 8e37, rtol=1e-6)
    for bad in (np.ones(63), np.ones(0), np.array(1), np.full(64, np.inf),
                np.full(64, 0x3f80, dtype=np.uint16)):
        with pytest.raises(ValueError):
            kv_fwht_b64(bad)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_lsq_after_smoothquant(bits, group, dtype):
    rng = np.random.default_rng(63)
    shape = (12, 256)
    weights = (rng.normal(size=shape), rng.laplace(size=shape), rng.standard_t(2, size=shape))
    gamma, act = rng.uniform(.2, 2, (2, 256))
    regime = "W4A16" if bits == 4 else "W8A8"
    options = dict(bits=bits, group_size=group, scale_dtype=dtype)
    s, gp, results = apply_smoothquant_then_lsq(gamma, weights, act, quant_regime=regime, **options)
    np.testing.assert_array_equal(s, compute_smoothquant_scales(act, weights, quant_regime=regime,
                                                                group_size=group))
    expected, scaled = fold_smoothquant(gamma, weights, s)
    np.testing.assert_array_equal(gp, expected)
    bound = 1 << (bits-1)
    for a, result in zip(scaled, results, strict=True):
        q, scale, dequant = result
        assert q.dtype == np.int8 and scale.dtype == dtype and dequant.dtype == np.float32
        assert q.shape == dequant.shape == shape and scale.shape == (12, 256//group)
        assert q.min() >= -bound and q.max() < bound
        np.testing.assert_array_equal(dequant, q * scale.astype("f4").repeat(group, axis=-1))
        for actual, direct in zip(result, lsq_sym_scale(a, **options)):
            np.testing.assert_array_equal(actual, direct)
        g = a.reshape(12, -1, group)
        s0 = np.maximum(-g.min(-1)/bound, g.max(-1)/(bound-1)).astype(dtype)[..., None]
        rtn = np.clip(np.rint(g/s0), -bound, bound-1) * s0
        np.testing.assert_array_equal(lsq_sym_scale(a, steps=0, **options)[2], rtn.reshape(shape))
        baseline = np.mean((g.astype("f8") - rtn)**2, axis=-1)
        mse = np.mean((g.astype("f8") - dequant.reshape(g.shape))**2, axis=-1)
        assert np.all(mse <= baseline)
        assert mse.mean() < baseline.mean()
    q, scale, dequant = lsq_sym_scale(np.zeros((2, 3, 256)), **options)
    assert not q.any() and not dequant.any() and np.all(scale == 1)


def test_lsq_invalid():
    for options in (dict(bits=5), dict(steps=-1), dict(scale_dtype=np.float64),
                    dict(zero_mode="affine_f16"), dict(zero_mode="asym", tier=1),
                    dict(group_size=0), dict(group_size=128)):
        with pytest.raises(ValueError):
            lsq_sym_scale(np.ones(64), **options)
    with pytest.raises(ValueError):
        lsq_sym_scale(np.full(64, np.nan))
    with pytest.raises(ValueError, match="underflow"):
        lsq_sym_scale(np.full(64, 1e-7, dtype=np.float32), bits=4, scale_dtype=np.float16)
    with pytest.raises(ValueError, match="nonfinite"):
        lsq_sym_scale(np.full(64, np.finfo(np.float32).max, dtype=np.float32),
                      bits=8, scale_dtype=np.float32)
    # Regime-derived default bits and mismatch rejection.
    w = np.random.default_rng(7).normal(size=(4, 64)).astype("f4")
    g, a = np.ones(64, "f4"), np.ones(64, "f4")
    _, _, w8_res = apply_smoothquant_then_lsq(g, [w], a, quant_regime="W8A8", group_size=64)
    assert w8_res[0][0].max() > 7
    with pytest.raises(ValueError, match="incompatible"):
        apply_smoothquant_then_lsq(g, [w], a, quant_regime="W8A8", bits=4)
    with pytest.raises(ValueError, match="incompatible"):
        apply_smoothquant_then_lsq(g, [w], a, quant_regime="W4A16", bits=8)


def test_transform_cache_and_repack(tmp_path):
    path = tmp_path / "layer.safetensors"
    codes = np.arange(32, dtype="i4").reshape(2, 16)
    scales = np.full((2, 1), .25, "f2")
    header = json.dumps({
        "layer.weight_packed": dict(dtype="I32", shape=[2, 16], data_offsets=[0, 128]),
        "layer.weight_scale": dict(dtype="F16", shape=[2, 1], data_offsets=[128, 132]),
    }).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + codes.tobytes() + scales.tobytes())
    bundle = WeightBundle(path)
    opts = dict(arch_atom_id="cpu", codec="q4_g64", atom_digest="a"*64)
    base = build_manifest(path, **opts)
    assert "transform_manifest_sha256" not in base
    assert build_manifest(path, transform_manifest_sha256=None, **opts) == base
    for bad in ("x"*64, "A"*64, "f"*63, b"b"*64, 0):
        with pytest.raises(ValueError):
            build_manifest(path, transform_manifest_sha256=bad, **opts)
    m = TransformManifest(*DIGESTS)
    manifest = build_transform_repack_manifest(path, m, **opts)
    assert manifest == dict(base, transform_manifest_sha256=m.content_sha256)
    cache = RepackCache(tmp_path / "cache")
    key = cache_key(manifest)
    cache.put(key, manifest, b"packed")
    assert cache.get(key) == b"packed"
    disabled = replace(m, lsq_enabled=False)
    changed = build_transform_repack_manifest(path, disabled, **opts)
    assert cache_key(changed) != key and cache.get(cache_key(changed)) is None

    entry = bundle["layer.weight"]
    dst = TargetSlotSpec(entry.scheme)
    arena = Mock()
    for lossy in (m, replace(disabled, smooth_s=np.ones((1, 1, 128), "f4"))):
        with pytest.raises(ValueError, match="allow_requant=True"):
            repack_bundle_with_manifest(bundle, entry, dst, arena, lossy, tier=1)
    arena.reserve.assert_not_called()
    payload = {}

    def write_span(name, role, offset, data):
        plane = payload.setdefault(role, bytearray())
        assert offset == len(plane)
        plane.extend(data.tobytes())

    for transform, allow in ((None, False), (disabled, False), (m, True)):
        payload.clear()
        arena = Mock(write_span=write_span)
        route = repack_bundle_with_manifest(bundle, entry, dst, arena, transform,
                                            allow_requant=allow, chunk_rows=1, tier=1)
        assert route == RepackRoute.IDENTITY
        assert payload == dict(codes=codes.tobytes(), scales=scales.tobytes())
        arena.commit.assert_called_once_with(entry.name)
    fp16 = TargetSlotSpec(QuantSchemeSpec("fp16", 16))
    with pytest.raises(ValueError, match="allow_requant=True"):
        repack_bundle_with_manifest(bundle, entry, fp16, arena, disabled)
    affine_dst = TargetSlotSpec(QuantSchemeSpec("mlx_affine_g64", 4, 64, zero_mode="affine_f16"))
    with pytest.raises(ValueError, match="forbidden in Tier-0"):
        repack_bundle_with_manifest(bundle, entry, affine_dst, arena, None)
    bf16 = TargetSlotSpec(QuantSchemeSpec("bf16", 16))
    with pytest.raises(ValueError, match="allow_rounding_widen"):
        repack_bundle_with_manifest(bundle, entry, bf16, arena, disabled,
                                    allow_rounding_widen=False)
    payload.clear()
    assert repack_bundle_with_manifest(bundle, entry, fp16, arena, m,
                                       allow_requant=True) == RepackRoute.REQUANT
    assert len(payload["codes"]) == 2*128*2


def test_no_accelerator_imports():
    subprocess.run([sys.executable, "-c", "import sys, selkie.quality_uplift\n"
                    "assert 'torch' not in sys.modules and 'mlx' not in sys.modules"], check=True)
