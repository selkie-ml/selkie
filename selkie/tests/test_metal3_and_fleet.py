"""Standalone numerical oracles for the portable GPU and fleet overlays."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.metal3_simdgroup import codec, emit, probe, qwen4 as q4
from selkie.backends.metal4_nax import emit_generalized as gen
from selkie.backends.metal_common.runtime import metal_available
from selkie.contracts import VerificationError
from selkie.ir import KernelSpec, TensorSpec, kernel_recipe
from selkie.lower.check import _ownership, _sync_abi, verify_paired_qkv_owners, verify_typed_kernel
from selkie.lower.counters import BACKING_WORDS, STRIDE
from selkie.lower.signatures import kernel_signature, paired_qkv_owners, validate_projection_split
from selkie.lower.sku_planner import plan_sku_execution, select_backend_for_profile
from selkie.numeric import bf16_fence_np as bf
from selkie.probe import ProbeDriver
from selkie.schedule import Schedule, enumerate_schedules, load_v4
from selkie.target import HARDWARE_PROFILES


@pytest.fixture(params=["numpy", "metal"] if metal_available() else ["numpy"])
def xp(request):
    if request.param == "numpy":
        return np
    import mlx.core as mx
    return mx


@pytest.fixture
def rng():
    return np.random.default_rng(1234)


def _arrays(xp, *arrays):
    return tuple(xp.array(a) for a in arrays)


def _host(x):
    if not isinstance(x, np.ndarray) and "bfloat16" in str(x.dtype):
        import mlx.core as mx
        x = x.astype(mx.float32)
    return np.asarray(x)


def _close(x, expected, tol=2e-5):
    np.testing.assert_allclose(_host(x), expected, atol=tol, rtol=tol)


def test_portable_sources():
    root = Path(emit.__file__).parent
    shaders = probe._shaders()
    for forbidden in ("matmul2d", "MetalPerformancePrimitives", "metal_fp8_e4m3_format",
                      "metal_packed_numeric", "metal4_nax"):
        for path in root.glob("*.py"):
            assert forbidden not in path.read_text(), path
        assert forbidden not in shaders
    assert isinstance(probe.Metal3ProbeDriver(), ProbeDriver)
    assert "simdgroup_multiply_accumulate" in shaders
    for cores in (20, 40, 64, 80):
        assert f"constexpr int cores = {cores};" in probe._native(cores)
        assert probe._plan(cores)[1]
    assert 0 < emit.FLASH_SRAM_BYTES <= 15770
    assert "0x7f80u" in emit.emit_prefill_attention_metal3()
    assert "Rows = 32" in emit.emit_prefill_attention_metal3()
    for body in (emit.emit_w8a8_simdgroup_i32_drain(), emit.emit_flash_decoding_metal3(),
                 emit.emit_prefill_attention_metal3(), emit.emit_draft_q4_ring_metal3(),
                 emit.emit_draft_q4_ring_metal3(linear=True)):
        assert "simdgroup_multiply_accumulate" in body


def test_portable_probe(xp):
    if xp is np:
        assert "((3 << 16) + 2)" in probe._native(40)
        return
    driver = probe.Metal3ProbeDriver()
    profile, rows = driver.probe()
    assert profile.key.backend == "metal3_simdgroup" and profile.max_vgprs == 80
    assert all(r.valid and not r.synthetic and r.checksum for r in rows)
    assert {r.variant for r in rows if r.kind == "matrix"} == {"resident", "reload"}


def test_portable_register_budget():
    p = HARDWARE_PROFILES["m4_max_40c"]
    spec = KernelSpec("post_qkv_prep", None, (TensorSpec("x", "float32", (128,)),),
                      (TensorSpec("dst", "float32", (128,), space="device"),),
                      dict(m=1, h=2, kv=1))
    sched = Schedule(matmul_engine="simdgroup")

    def build(spec, sched):
        return kernel_recipe(spec, sched, grid=(4, 1, 1), sram={}, body=(), est_vgprs=80)

    kernel = build(spec, sched)
    verify_typed_kernel(kernel, build_typed_kernel=build, profile=p)
    with pytest.raises(VerificationError, match="VGPR"):
        verify_typed_kernel(replace(kernel, est_vgprs=81), build_typed_kernel=build, profile=p)


@pytest.mark.parametrize("sku,short,long", [
    ("m5_ultra_80c", 20, 32), ("m5_ultra_64c", 16, 32),
    ("m5_max_40c", 10, 20), ("m5_pro_20c", 8, 16), ("m4_max_40c", 10, 20),
    ("m4_pro_20c", 8, 16), ("m3_max_40c", 10, 20)])
@pytest.mark.parametrize("model", ["sparse_moe_decode", "draft", "llama3_8b",
                                   "qwen3_30b_a3b", "qwen4_35b_a3b"])
def test_fleet(sku, short, long, model):
    base = HARDWARE_PROFILES["m4_max_40c"]
    cores = int(sku.split("_")[-1][:-1])
    profile = HARDWARE_PROFILES.get(sku, replace(base, key=replace(base.key, sku=sku, cores=cores),
                                                 ram_bytes=(24 if cores == 20 else 64) << 30))
    table = load_v4(profile, model)
    assert table == load_v4(sku, model)
    assert table.version == 4 and table.model_name == model
    assert table.ram_gib << 30 == profile.ram_bytes
    assert (table.flash_splits, table.long_flash_splits) == (short, long)
    assert enumerate_schedules(profile, model) == table.choices
    portable = profile.key.arch == "apple9"
    if portable:
        assert table.max_vgprs == 80 and table.k_drain == 512
    for pair in table.choices:
        for schedule in (pair.proj6, pair.o_proj):
            assert schedule.matmul_engine == ("simdgroup" if portable else "nax")
            assert schedule.sync_mode == ("none" if schedule.split_k == 1 else "ltw_slab")
    args = dict(model_name=model, model_bytes=16 << 30, kv_bytes=1 << 30)
    plan = plan_sku_execution(profile, **args)
    assert plan.flash_splits == plan.global_splits == short
    assert plan.backend == ("metal3_simdgroup" if portable else "metal4_nax")
    assert plan.peak_ram_bytes == (17 << 30) + plan.scratch_bytes <= 9*profile.ram_bytes//10
    assert plan.ballot_moe == (model not in ("llama3_8b", "draft"))
    assert plan.greedy_head == (model != "draft")
    solo = plan_sku_execution(profile, m=1, ctx=4096, **args)
    assert solo.standalone_gemv and solo.proj6_split_k == solo.o_proj_split_k == 1
    assert solo.flash_splits == solo.global_splits == long


def test_admission_and_dispatch():
    p = HARDWARE_PROFILES["m5_pro_20c"]
    args = dict(model_name="qwen4_35b_a3b", kv_bytes=1 << 30)
    small = plan_sku_execution(p, model_bytes=0, **args)
    limit = 9*p.ram_bytes//10 - small.peak_ram_bytes
    assert plan_sku_execution(p, model_bytes=limit, **args).peak_ram_bytes == 9*p.ram_bytes//10
    with pytest.raises(VerificationError, match="OOM"):
        plan_sku_execution(p, model_bytes=limit+1, **args)
    for arch, backend in (("sm80", "cuda_cute"), ("v5e", "tpu_pallas"), ("v6e", "tpu_pallas")):
        assert select_backend_for_profile(replace(p, key=replace(p.key, arch=arch))) == backend


def _signature(kind, sched, params, arch=None):
    spec = kernel_signature(kind, arch, (), (), sched, params, lpt_families=(),
                            slab_words=BACKING_WORDS, stride=STRIDE)
    _sync_abi(spec, sched)
    return spec


@pytest.mark.parametrize("split", [1, 2, 3, 4, 6, 8, 12])
def test_local_quantization(split):
    kind = "o_proj_int32_splitk_conv_res"
    sched = Schedule(split_k=split, sync_mode="ltw_slab" if split > 1 else "none")
    params = dict(m=4, k=3072, n=2304, local_quant=True)
    spec = _signature(kind, sched, params)
    assert (spec.ltw is None) == (split == 1)
    kernel = SimpleNamespace(spec=spec, schedule=sched, grid=(36, 1, split))
    sram = dict(staged=4*(3072//split), sx=16, raw_tg=512)
    buffers = {t.name: t for t in spec.outputs}
    _ownership(kernel, buffers, sram)
    with pytest.raises(VerificationError):
        _ownership(kernel, buffers, dict(sram, staged=128))
    with pytest.raises(VerificationError):
        _signature(kind, replace(sched, sync_mode="none" if split > 1 else "ltw_slab"), params)
    with pytest.raises(VerificationError):
        _signature(kind, sched, dict(params, k=3071))
    with pytest.raises(VerificationError):
        validate_projection_split(kind, Schedule(), k=8192, m=8, local_quant=True)


def test_unsplit_qkv():
    sched = Schedule(matmul_engine="simdgroup")
    spec = _signature("proj6_post_qkv_n64", sched,
                      dict(m=4, k=2304, nq=6552, nk=1024, nv=1024, hd=128, h=24),
                      SimpleNamespace(bounds=(103, 119, 135)))
    assert spec.ltw is None and not spec.inputs and not spec.outputs
    owners = spec.params["panel_owners"]
    assert owners == paired_qkv_owners()
    assert sorted(i for group in owners for i in group) == list(range(135))
    assert sum(len(group) == 2 for group in owners) == 40 and len(owners) == 95
    _ownership(SimpleNamespace(spec=spec, schedule=sched, grid=(95, 1, 1)), {}, {"raw_tg": 1024})
    with pytest.raises(VerificationError):
        verify_paired_qkv_owners(owners[::-1])


def _e4(codes):
    mag = codes.astype(np.int32) & 127
    vals = np.where(mag < 8, mag/512, (1+(mag % 8)/8)*np.exp2(mag//8-7))
    return np.copysign(np.where(mag == 127, np.nan, vals),
                       np.where(codes >= 128, -1, 1)).astype(np.float32)


def test_e4m3_all_codes_and_rounding(xp):
    codes = np.arange(256, dtype=np.uint8)
    values = _e4(codes)
    for half in (True, False):
        actual = codec.run_swar_e4m3fn_metal3(xp, xp.array(codes), as_half=half)
        dtype, bits = (np.float16, np.uint16) if half else (np.float32, np.uint32)
        np.testing.assert_array_equal(_host(actual).view(bits), values.astype(dtype).view(bits))
    mid = (values[:126]+values[1:127])/2
    nearest = np.arange(126, dtype=np.uint8)
    even = nearest + (nearest & 1)
    near = np.concatenate((np.nextafter(mid, -np.inf), mid, np.nextafter(mid, np.inf)))
    targets = np.concatenate((nearest, even, nearest+1))
    x = np.concatenate((values, near, -near, np.array([449, -449, np.inf, -np.inf], np.float32)))
    expected = np.concatenate((codes, targets, targets | 128, [126, 254, 126, 254]))
    encoded = codec.run_swar_e4m3fn_metal3(xp, xp.array(x), encode=True)
    np.testing.assert_array_equal(_host(encoded), expected)


@pytest.mark.parametrize("m", [1, 4, 8])
@pytest.mark.parametrize("k", [256, 512, 2304, 3072])
def test_integer_drain(xp, m, k, rng):
    x = np.full((m, k), -128, np.int8)
    w = np.full((2, k, 64), -128, np.int8)
    # Include a one-unit perturbation above 2**24 and a partial last panel.
    if m > 1:
        x[-1, -1] = -127
        w[0, -1, 1] = -127
    w[1, :, :3] = rng.integers(-128, 128, (k, 3), dtype=np.int8)
    ref = x.astype(np.int64) @ np.concatenate(w, axis=1)[:, :67]
    for drain in (256, 512):
        actual = emit.run_w8a8_dense_metal3(*_arrays(xp, x, w), n=67, k_drain=drain, raw_i32=True)
        assert actual.dtype == xp.int32
        np.testing.assert_array_equal(_host(actual), ref)
    sx = np.arange(1, m+1, dtype=np.float32)/1024
    sw = np.arange(67, dtype=np.float32)/2048
    for dtype in ("float32", "bfloat16"):
        actual = emit.run_w8a8_dense_metal3(*_arrays(xp, x, w, sx, sw), out_dtype=dtype)
        expected = ref.astype(np.float32)*(sx[:, None]*sw)
        _close(actual, expected if dtype == "float32" else bf(expected), 1e-5)


def _rand(rng, *shape):
    return rng.normal(0, .3, shape).astype(np.float32)


def _suffix_attention(q, k, v, sinks=None):
    h, m, d = q.shape
    out = np.empty_like(q)
    for head in range(h):
        j = head * len(k) // h
        for row in range(m):
            end = k.shape[1] - m + row + 1
            scores = k[j, :end] @ q[head, row] / d**.5
            weights = np.exp(scores)
            sink = 0 if sinks is None else np.exp(sinks[head, row])
            out[head, row] = weights @ v[j, :end] / (weights.sum() + sink)
    return out


def test_flash_empty_splits(xp, rng):
    q, sinks = _rand(rng, 6, 4, 128), _rand(rng, 6, 4)
    k, v = (rng.integers(0, 90, (2, 21, 128), np.uint8) for _ in range(2))
    ref = _suffix_attention(q, _e4(k)/16, _e4(v)/32, sinks)
    args = _arrays(xp, q, k, v)
    for splits in (1, 16):
        y = emit.run_flash_decoding_metal3(*args, splits=splits, sinks=xp.array(sinks))
        _close(y, ref, 1e-3)
    _close(emit.run_flash_decoding_metal3(*args, length=0), np.zeros_like(q))


@pytest.mark.parametrize("gated", [False, True])
def test_packed_prefill_mask(xp, rng, gated):
    t, h, d = 37, 3, 128
    q, k, v, rel, proj, sink, gate = (bf(_rand(rng, *shape)) for shape in (
        (1, t, h, d), (1, t, 1, d), (1, t, 1, d), (1, t, h, 16),
        (16, 4), (1, t, h), (1, t, h*d)))
    runs = (np.arange(t)[None, :] >= 6).astype(np.int32)
    v[0, 5, 0, :2] = [np.nan, np.inf]
    dtype = np.float32 if xp is np else xp.bfloat16
    args = [xp.array(a, dtype=dtype) for a in (q, k, v, rel, proj, sink)]
    actual = emit.run_prefill_attention_metal3(*args, xp.array(runs), sliding=True, sliding_window=7,
                                               o_gate=xp.array(gate, dtype=dtype) if gated else None)
    actual = _host(actual).reshape(q.shape)
    for i in range(t):
        if i == 5:
            assert np.isnan(actual[0, i, :, 0]).all()
            continue
        idx = np.flatnonzero((runs[0] == runs[0, i]) & (np.arange(t) <= i) & (np.arange(t) > i-7))
        scores = q[0, i] @ k[0, idx, 0].T / d**.5
        for j, pos in enumerate(idx):
            if i-pos < 4:
                scores[:, j] += bf(rel[0, i] @ proj[:, i-pos])
        p = np.exp(scores)
        expected = p @ v[0, idx, 0] / (np.exp(sink[0, i]) + p.sum(-1))[:, None]
        if gated:
            expected /= 1 + np.exp(-gate[0, i].reshape(h, d))
        _close(actual[0, i], expected, .007)


def _pack(q):
    shifts = np.arange(8, dtype=np.uint32)*4
    return np.bitwise_or.reduce(q.reshape(*q.shape[:-1], -1, 8).astype(np.uint32) << shifts, axis=-1)


def test_draft_q4_ring(xp, rng):
    q = _rand(rng, 2, 3, 64)
    k, v = (rng.integers(0, 16, (1, 11, 64), dtype=np.uint8) for _ in range(2))
    s = np.full((1, 11, 1), .125, np.float16)
    b = np.full_like(s, -.75)
    y = emit.run_draft_q4_ring_metal3(*_arrays(xp, q, _pack(k), _pack(v), s, s, b, b),
                                      cursor=8, length=9)
    idx = (np.arange(9)+8) % 11
    weights = k.astype(np.float32)*s + b
    _close(y, _suffix_attention(q, weights[:, idx], (v.astype(np.float32)*s+b)[:, idx]), .001)
    fifo = np.array([1, 3, 11, 0, 7, 2, 6, 8, 1], np.int32)
    bias = _rand(rng, 11)
    args = q[0], _pack(k[0]), s[0], b[0], fifo, bias
    out = emit.run_draft_q4_ring_linear_metal3(*_arrays(xp, *args))
    selected = np.maximum(0, fifo-1)
    _close(out, bf(bf(q[0]) @ weights[0, selected].T) + bias[selected], .01)


def test_general_linear(xp, rng):
    x, weight = _rand(rng, 4, 128), _rand(rng, 13, 128)
    _close(gen.run_bf16_linear(xp, *_arrays(xp, x, weight)), bf(x) @ bf(weight).T)
    codes = rng.integers(0, 16, weight.shape, dtype=np.uint8)
    scales, biases = (_rand(rng, 13, 2).astype(np.float16) for _ in range(2))
    words = _pack(codes)
    assert (words.nbytes + scales.nbytes + biases.nbytes)/codes.size == .5625
    w = codes.astype(np.float32)*scales.repeat(64, -1) + biases.repeat(64, -1)
    for fn in (gen.run_q4_g64_linear, q4.run_qwen4_q4_g64_linear):
        _close(fn(xp, *_arrays(xp, x, words, scales, biases)), x @ w.T, 1e-4)


def _rms(x, w, group, offset=1., gated=None):
    a = x.reshape(-1, group)
    y = (a/np.sqrt(np.mean(a*a, axis=-1, keepdims=True)+1e-6)).reshape(x.shape)
    if gated is not None:
        return bf(bf(bf(y)*w)/(1+np.exp(-gated)))
    return y*(w+offset)


def _rotate(x, angles):
    width = angles.shape[-1]
    z = x[..., :width] + 1j*x[..., width:2*width]
    y = z * np.exp(1j*angles)
    return np.concatenate([y.real, y.imag, x[..., 2*width:]], axis=-1)


@pytest.mark.parametrize("rotary,theta,scaling,norm,offset", [
    (128, 500000., (8., 1., 4., 8192), False, 0.),
    (128, 1e6, None, True, 0.), (64, 1e7, None, True, 1.)])
def test_rope(xp, rng, rotary, theta, scaling, norm, offset):
    q, k = _rand(rng, 3, 4, 128), _rand(rng, 3, 2, 128)
    pos = np.array([0, 7, 103], np.int32)
    qw, kw = _rand(rng, 128), _rand(rng, 128)
    actual = gen.run_rope_qk_norm(xp, *_arrays(xp, q, k, pos, qw, kw), theta=theta,
                                  rotary_dim=rotary, llama3_scaling=scaling,
                                  qk_norm=norm, scale_offset=offset)
    freq = theta**(-np.arange(0, rotary, 2)/rotary)
    if scaling:
        wave = 2*np.pi/freq
        mix = np.clip((8192/wave-1)/3, 0, 1)
        freq = mix*freq+(1-mix)*freq/8
    for y, x, w in zip(actual, (q, k), (qw, kw)):
        source = _rms(x, w, 128, offset) if norm else x
        _close(y, _rotate(source, pos[:, None, None]*freq), 1e-4)


@pytest.mark.parametrize("norm", ["softmax", "softmax_topk", "sigmoid_bias"])
def test_routing_order_and_activation(xp, rng, norm):
    logits = np.array([[0, -110, -105], [1, 2, 2]], np.float32)
    bias = np.array([1, 0, .1], np.float32) if norm == "sigmoid_bias" else None
    g, u = _rand(rng, 2, 2, 7), _rand(rng, 2, 2, 7)
    ids, weights, y = gen.run_softmax_topk_router(
        xp, xp.array(logits), 2, norm=norm, bias=None if bias is None else xp.array(bias),
        gates=xp.array(g), ups=xp.array(u))
    expected = {"softmax_topk": [[0, 2], [1, 2]], "softmax": [[0, 1], [1, 2]],
                "sigmoid_bias": [[0, 2], [0, 2]]}[norm]
    np.testing.assert_array_equal(_host(ids), expected)
    score = np.take_along_axis(logits.astype(np.float64), np.array(expected), axis=-1)
    p = 1/(1+np.exp(-score)) if bias is not None else np.exp(score)
    _close(weights, p/p.sum(-1, keepdims=True))
    _close(y, g*u/(1+np.exp(-g)))
    if norm == "softmax_topk":
        ids, _ = gen.run_softmax_topk_router(xp, xp.array(logits), 2)
        np.testing.assert_array_equal(_host(ids), expected)


@pytest.mark.parametrize("storage", ["bf16", "fp8"])
def test_functional_kv_commit(xp, storage):
    incoming = np.arange(2*3*8, dtype=np.float32).reshape(2, 3, 1, 8)/16
    cache = np.zeros((2, 5, 1, 8), np.uint8 if storage == "fp8" else np.float32)
    data = bf(incoming)
    if storage == "fp8":
        data = codec.encode_e4m3fn(data*np.array([16, 32], np.float32)[:, None, None, None])
    y = gen.run_kv_commit(xp, *_arrays(xp, cache, incoming), 4, codec=storage, ring_cap=5)
    expected = cache.copy()
    expected[:, [4, 0, 1]] = data
    _close(y, expected)
    assert not cache.any()


@pytest.mark.parametrize("width,group,gated", [(8192, 2048, False), (8192, 0, False), (128, 128, True)])
def test_rms(xp, rng, width, group, gated):
    x, w = _rand(rng, 2, width), _rand(rng, width)
    x[:, :width//4] *= 8
    z = _rand(rng, 2, width) if gated else None
    actual = q4.run_qwen4_rmsnorm(xp, *_arrays(xp, x, w), group_size=group,
                                   scale_offset=float(not gated), bf16_before_scale=gated,
                                   z=xp.array(z) if gated else None)
    _close(actual, _rms(x, w, group or width, gated=z), .008 if gated else 1e-4)


def test_residual_streams(xp, rng):
    h, norm = _rand(rng, 2, 4, 32), _rand(rng, 128)
    down, up, inj = _rand(rng, 7, 128), _rand(rng, 128, 7), _rand(rng, 4, 128)
    x = _rms(h.reshape(2, 128), norm, 32)
    u = (x @ down.T)/4
    expected = (x/(1+np.exp(-(u/(1+np.exp(-u))) @ up.T))).reshape(h.shape).mean(1)
    alpha = 2/(1+np.exp(-(x @ inj.T)/4))
    args = _arrays(xp, h, norm, down, up)
    got, coeff = q4.run_qwen4_hyper_connection_read(xp, *args, xp.array(inj))
    _close(got, expected)
    _close(coeff, alpha)
    mixed = q4.run_qwen4_hyper_connection_inject(xp, args[0], coeff, got)
    _close(mixed, h+alpha[:, :, None]*expected[:, None])
    final, scale = q4.run_qwen4_hyper_connection_read(xp, *args)
    _close(final, expected)
    assert scale is None


def _delta_oracle(state, q, k, v, a, b, alog, bias):
    def unit(x):
        return x / np.sqrt(np.square(x).sum(-1, keepdims=True)+1e-6)
    query, key = unit(q)/q.shape[-1]**.5, unit(k)
    gamma = np.exp(-np.exp(alog)*np.logaddexp(0., a+bias))
    prior = state*gamma[..., None, None]
    key2 = key.repeat(v.shape[1]//k.shape[1], axis=1)
    u = (v-(prior @ key2[..., None])[..., 0])/(1+np.exp(-b[..., None]))
    updated = prior + u[..., None]*key2[..., None, :]
    y = (updated @ query.repeat(v.shape[1]//k.shape[1], axis=1)[..., None])[..., 0]
    return y, updated, (key, u, gamma)


@pytest.mark.parametrize("hk,hv,dv,dk", [(2, 4, 7, 39), (16, 32, 128, 128)])
def test_delta_step_and_rank_one_replay(xp, rng, hk, hv, dv, dk):
    state = _rand(rng, 1, hv, dv, dk)
    args = [_rand(rng, 1, 4, *shape) for shape in ((hk, dk), (hk, dk), (hv, dv), (hv,), (hv,))]
    alog, bias = _rand(rng, hv), _rand(rng, hv)
    s, *inputs = _arrays(xp, state, *args)
    params = _arrays(xp, alog, bias)
    verify = q4.run_qwen4_gated_deltanet_verify_and_commit
    parents = [-1, 0, 0, 2]
    y, rolled, journal = verify(xp, s, *inputs, *params, parents=parents)
    np.testing.assert_array_equal(_host(rolled).view(np.uint32), state.view(np.uint32))
    assert [a.shape for a in journal] == [args[i].shape for i in (1, 2, 3)]
    states = [state]
    for i, parent in enumerate(parents):
        ref, new, factors = _delta_oracle(states[parent+1], *(x[:, i] for x in args), alog, bias)
        states.append(new)
        _close(y[:, i], ref)
        for got, expected in zip(journal, factors):
            _close(got[:, i], expected)
    path = [0, 2, 3]
    current = s
    for step, node in enumerate(path, 1):
        result, current = q4.run_qwen4_gated_deltanet_step(
            xp, current, *(x[:, node] for x in inputs), *params)
        _close(result, _host(y[:, node]))
        _, committed, _ = verify(xp, s, *inputs, *params, parents=parents, accepted_paths=[path[:step]])
        _close(committed, states[node+1])
        np.testing.assert_array_equal(_host(committed).view(np.uint32), _host(current).view(np.uint32))
    np.testing.assert_array_equal(_host(s).view(np.uint32), state.view(np.uint32))
    if dk != dv:
        current = s
        for node in range(4):
            _, current = q4.run_qwen4_gated_deltanet_step(
                xp, current, *(x[:, node] for x in inputs), *params)
            _, committed, _ = verify(xp, s, *inputs, *params, accepted_paths=[list(range(node+1))])
            np.testing.assert_array_equal(_host(committed).view(np.uint32), _host(current).view(np.uint32))
        inactive, _, journal = verify(xp, s, *inputs, *params, active_m=2)
        assert all(not _host(x)[:, 2:].any() for x in (inactive, *journal))
    with pytest.raises(ValueError):
        verify(xp, s, *inputs, *params, parents=parents, active_m=2, accepted_paths=[[0, 2]])


@pytest.mark.parametrize("length", range(2047, 2054))
def test_sparse_eviction(xp, rng, length):
    # Only block one has zero score. Other blocks match an unrotated channel,
    # including the newly completed block at length 2052.
    t, h, kv, d, dim = length-1, 4, 2, 128, 128
    qg = _rand(rng, 1, h, 2*d)
    qg[..., d:] += np.arange(h)[None, :, None] - 2
    k, v = _rand(rng, 1, kv, d), _rand(rng, 1, kv, d)
    qw, kw = _rand(rng, d), _rand(rng, d)
    iq, raw = np.zeros((1, 4, dim), np.float32), np.zeros((1, dim), np.float32)
    iq[..., -1] = raw[..., -1] = 1
    idx_weight = np.zeros(dim, np.float32)
    cache = bf(_rand(rng, 1, 2, 2056, kv, d))
    blocks = np.zeros((1, 514, dim), np.float32)
    blocks[:, :t//4, -1] = 1
    blocks[:, 1, -1] = -1
    tail = np.zeros((1, 3, dim), np.float32)
    tail[:, :t%4, -1] = 1
    args = (qg, k, v, iq, raw, qw, kw, idx_weight, idx_weight, cache, blocks, tail)
    y, new, index, pending, ids = q4.run_qwen4_sparse_indexer_attention(
        xp, *_arrays(xp, *args), t, H=h, KV=kv, HD=d)
    keep = np.arange(length)
    if length >= 2052:
        keep = np.delete(keep, np.s_[4:8])
    np.testing.assert_array_equal(_host(ids), keep[None])
    if length % 4 == 0:
        assert _host(index)[0, t//4, -1] > 10
        assert not _host(pending).any()
    else:
        _close(pending[:, t%4], raw)
    phase = t * 1e7**(-np.arange(32, dtype=np.float32)/32)
    query = bf(_rotate(bf(_rms(qg[..., :d], qw, d)), phase))
    cache[0, 0, t] = bf(_rotate(bf(_rms(k, kw, d)), phase))[0]
    cache[0, 1, t] = bf(v[0])
    _close(new[:, :, t], cache[:, :, t], .009)
    for i in range(h):
        keys, values = cache[0, :, :, i//2][:, keep]
        scores = keys @ query[0, i]/d**.5
        p = np.exp(scores-scores.max())
        expected = (p @ values)/p.sum()/(1+np.exp(-qg[0, i, d:]))
        _close(y[0, i], expected, 2e-4)


@pytest.mark.parametrize("dilation", [1, 3])
def test_chronological_conv(xp, rng, dilation):
    x, hist, taps = _rand(rng, 2, 5, 33), _rand(rng, 2, 3*dilation, 33), _rand(rng, 33, 1, 4)
    y, tail = q4.run_qwen4_dilated_conv(xp, *_arrays(xp, x, hist, taps), dilation=dilation)
    seq = np.concatenate([hist, x], axis=1)
    conv = sum(seq[:, i*dilation:i*dilation+5] * taps[:, 0, i] for i in range(4))
    _close(y, conv/(1+np.exp(-conv)))
    _close(tail, seq[:, -3*dilation:])
