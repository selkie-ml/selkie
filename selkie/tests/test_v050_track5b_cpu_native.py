"""CPU decode parity against independent FP64 math and the unfused HF executor."""
from contextlib import closing
from dataclasses import replace
import json
import math
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from selkie.backends.cpu_sme import build_ext, load_cpu_sme_ext, serve_adapter as cpu
from selkie.backends.cpu_sme.decode_plan import native_steps
from selkie.core_ir import CoreOp, interp
from selkie.frontend import default_hf_config, lower_hf_config_to_coreir, expected_weight_shapes
from selkie.pack import pack_q4_g64, unpack_q4_g64
from selkie.serve.hf_loader import load_hf_model
from selkie.tests.test_wave61d_unified_serve import _checkpoint, _tokenizer, _write_safetensors


@pytest.fixture(scope="module")
def ext():
    return load_cpu_sme_ext()


@pytest.fixture(params=["f", "d"])
def dtype(request):
    return request.param


@pytest.fixture
def rng():
    return np.random.default_rng(5058)


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5 if actual.dtype.char == "f" else 1e-12)


def both(shape, dtype, call, ref):
    one = np.empty(shape, dtype)
    four = np.empty_like(one)
    call(one, 1)
    call(four, 4)
    check(one, ref)
    np.testing.assert_array_equal(one, four)


@pytest.mark.parametrize("width", [1, 17, 256])
@pytest.mark.parametrize("offset,center", [(0, False), (1, False), (0, True), (None, True)])
def test_norm(ext, dtype, rng, width, offset, center):
    x = rng.normal(size=(11, width)).astype(dtype)
    weight = None if offset is None else rng.normal(size=width)
    a = x.astype("d")
    if center:
        a -= a.mean(-1, keepdims=True)
    ref = a/np.sqrt(np.mean(a*a, axis=-1, keepdims=True)+1e-6)
    if weight is not None:
        ref *= weight+offset
    both(x.shape, dtype, lambda y, w: ext.ops_rmsnorm(x, weight, y, 1e-6, offset or 0., center, w), ref)


@pytest.mark.parametrize("time,pos_type", [(1, "q"), (5, "i"), (3, "d"), (4, "f")])
@pytest.mark.parametrize("dim,amp,paired,interleaved", [
    (16, 1., False, False), (10, 1.31, False, False), (12, .93, True, False), (16, 1., False, True)])
def test_rope(ext, dtype, rng, time, pos_type, dim, amp, paired, interleaved):
    x = rng.normal(size=(2, time, 5, 16)).astype(dtype)
    pos = np.arange(117, 117+time, dtype=pos_type)
    freq = np.geomspace(1., .0003, dim//2).astype(dtype)
    angle = pos.astype("d")[:, None, None]*freq.astype("d")
    c, s = np.cos(angle)*amp, np.sin(angle)*amp
    ref = x.astype("d")
    part = ref[..., :dim].copy()
    a, b = (part[..., ::2], part[..., 1::2]) if paired or interleaved else np.split(part, 2, -1)
    real, imag = a*c-b*s, a*s+b*c
    ref[..., :dim] = (np.stack([real, imag], -1).reshape(part.shape) if interleaved else
                      np.concatenate([real, imag], -1))
    both(x.shape, dtype, lambda y, w: ext.ops_rope(x, pos, freq, y, dim, amp, paired, interleaved, w), ref)


@pytest.mark.parametrize("pos,t", [(0, 1), (4, 3), (5, 1), (19, 3), (22, 9)])
def test_commit(ext, rng, dtype, pos, t):
    cap = 5
    old = rng.normal(size=(cap, 3, 2, 89)).astype(dtype)
    new = rng.normal(size=(3, t, 2, 89)).astype(dtype)
    ref = np.concatenate([np.roll(old, -pos, 0).swapaxes(0, 1), new], 1)
    final = old.copy()
    for j in range(t):
        final[(pos+j) % cap] = new[:, j]
    for w in (1, 4):
        for out in (None, np.empty_like(ref, order="C")):
            ring = old.copy()
            ext.ops_kv_commit(ring, new, out, pos, workers=w)
            np.testing.assert_array_equal(final, ring)
            if out is not None:
                np.testing.assert_array_equal(out, ref)


def softmax(x):
    a = x.astype("d")
    peak = a.max(-1, keepdims=True)
    weights = np.exp(a-np.where(np.isfinite(peak), peak, 0.))
    mass = weights.sum(-1, keepdims=True)
    return weights/np.where(mass == 0, 1., mass)


def attend(q, k, v, scale, pos, window, cap, softcap, sinks=None, causal=True):
    b, t, h, _ = q.shape
    k, v = (a.astype("d").repeat(h//a.shape[2], axis=2) for a in (k, v))
    scores = np.einsum("bthd,bshd->bths", q.astype("d"), k)*scale
    if softcap:
        scores = softcap*np.tanh(scores/softcap)
    keys = np.arange(k.shape[1])+(pos-cap if cap else 0)
    age = pos+np.arange(t)[:, None]-keys
    if cap:
        window = min(window or cap, cap)
    visible = (keys >= 0) & ((age >= 0) | (not causal and not cap)) & ((age < window) | (not window))
    scores = np.where(visible[:, None], scores, -np.inf)
    if sinks is not None:
        scores = np.concatenate([scores, np.broadcast_to(sinks, (b, t, h))[..., None]], -1)
    return np.einsum("bths,bshv->bthv", softmax(scores)[..., :len(keys)], v)


@pytest.mark.parametrize("kv,window,cap,pos,clip,sink,causal", [
    (6, 0, 0, 0, 0., False, True), (2, 3, 0, 2, .8, True, True),
    (1, 0, 0, 1, 0., False, False), (2, 9, 5, 1, 1.2, False, True),
    (3, 2, 5, 13, 0., True, True)])
def test_attention(ext, dtype, rng, kv, window, cap, pos, clip, sink, causal):
    q = rng.normal(size=(2, 4, 6, 65)).astype(dtype)
    k = rng.normal(size=(2, 9, kv, 65)).astype(dtype)
    v = rng.normal(size=(2, 9, kv, 7)).astype(dtype)
    sinks = rng.normal(size=6).astype(dtype) if sink else None
    ref = attend(q, k, v, .17, pos, window, cap, clip, sinks, causal)
    both(ref.shape, dtype, lambda y, w: ext.ops_attention(
        q, k, v, y, .17, pos, window, clip, sinks, causal, cap, workers=w), ref)


@pytest.mark.parametrize("project", [False, True])
def test_mla(ext, dtype, rng, project):
    q = rng.normal(size=(2, 4, 6, 23)).astype(dtype)
    kv = rng.normal(size=(2, 9, 23)).astype(dtype)
    uv = rng.normal(size=(6, 11, 15)).astype(dtype) if project else None
    for cap in (0, 5):
        ref = attend(q, kv[:, :, None], kv[:, :, None, :15], .2, 3, 4, cap, .9)
        if project:
            ref = np.einsum("bthr,hvr->bthv", ref, uv)
        both(ref.shape, dtype, lambda y, w: ext.ops_mla_attention(
            q, kv, y, 15, .2, 3, 4, .9, ring_cap=cap, uv=uv, workers=w), ref)


@pytest.mark.parametrize("mode", ["gqa", "mla", "project"])
@pytest.mark.parametrize("window", [0, 3])
def test_ring_decode(ext, dtype, rng, mode, window):
    cap, b, h = 5, 2, 4
    mla = mode != "gqa"
    data = rng.normal(size=(b, 18, 13) if mla else (b, 18, 2, 19)).astype(dtype)
    ring = np.zeros((cap, b, *data.shape[2:]), dtype)
    uv = rng.normal(size=(h, 7, 9)).astype(dtype) if mode == "project" else None
    sinks = None if mla else rng.normal(size=h).astype(dtype)
    for pos, t in [(0, 4)]+[(i, 1) for i in range(4, 18)]:
        q = rng.normal(size=(b, t, h, 13)).astype(dtype)
        ext.ops_kv_commit(ring, data[:, pos:pos+t].copy(), None, pos, workers=4)
        past = data[:, :pos+t]
        k, v = (past[:, :, None], past[:, :, None, :9]) if mla else np.split(past, [13], -1)
        ref = attend(q, k, v, .4, pos, window or cap, 0, 1.1, sinks)
        if uv is not None:
            ref = np.einsum("bthr,hvr->bthv", ref, uv)

        def run(y, w):
            opts = dict(logical_pos=pos, window=window, softcap=1.1, ring_kv=ring, workers=w)
            if mla:
                ext.ops_mla_attention(q, None, y, 9, .4, uv=uv, **opts)
            else:
                ext.ops_attention(q, None, None, y, .4, sinks=sinks, ring_cap=cap, **opts)
        both(ref.shape, dtype, run, ref)


@pytest.mark.parametrize("kind", range(6))
def test_activation(ext, dtype, rng, kind):
    a, b = rng.normal(0, 3, (2, 3, 4, 29)).astype(dtype)
    x, up = a.astype("d"), b.astype("d")
    if kind == 2:
        gate = np.minimum(x, 2.)
        ref = gate*interp._map([1.702*gate], {"op": "sigmoid"})*(np.clip(up, -2., 2.)+1)
    elif kind in (3, 4):
        ref = .5*x*(1+np.tanh(math.sqrt(2/math.pi)*(x+.044715*x**3)))
        if kind == 4:
            ref *= up
    else:
        ref = interp._map([x] if kind == 0 else [x, up], {"op": {0: "silu", 1: "swiglu", 5: "geglu"}[kind]})
    both(a.shape, dtype, lambda y, w: ext.ops_activation(
        kind, a, None if kind in (0, 3) else b, y, 2., 1.702, workers=w), ref)


def test_add_and_reductions(ext, dtype, rng):
    a = rng.normal(size=(9, 47)).astype(dtype)
    for shape in (a.shape, (47,), (1, 47), (47, 1)):
        b = rng.normal(size=shape).astype(dtype)
        both(a.shape, dtype, lambda y, w: ext.ops_residual_add(a, b, y, .7, w),
             a.astype("d")+.7*b.astype("d").reshape(-1, 47))
    a[0] = -np.inf
    a[1, ::3] = 900
    both(a.shape, dtype, lambda y, w: ext.ops_softmax(a, y, workers=w), softmax(a))
    a[2, ::2] = np.nan
    for largest in (True, False):
        ref, order = interp._topk(a, {"largest": largest}, 13)
        for w in (1, 4):
            y, ids = np.empty_like(ref), np.empty_like(order, dtype=np.int64)
            ext.ops_topk(a, y, ids, 13, largest, w)
            np.testing.assert_array_equal(y, ref)
            np.testing.assert_array_equal(ids, order)


def test_invalid(ext):
    x = np.ones((2, 4))
    y = np.empty_like(x)
    readonly = x.copy()
    readonly.flags.writeable = False
    unaligned = np.ndarray(x.shape, x.dtype, buffer=bytearray(x.nbytes+1), offset=1)
    a = x.reshape(1, 1, 2, 4)
    for call in (
        lambda: ext.ops_softmax(x, readonly), lambda: ext.ops_softmax(x, unaligned),
        lambda: ext.ops_softmax(x, y, workers=-1), lambda: ext.ops_softmax(x, y.astype("f")),
        lambda: ext.ops_rmsnorm(x, x[0], x, .1), lambda: ext.ops_rmsnorm(x, x[0, :3], y, .1),
        lambda: ext.ops_activation(1, x, None, y), lambda: ext.ops_activation(2, x, x, x),
        lambda: ext.ops_kv_commit(x, x, None, 0), lambda: ext.ops_kv_commit(readonly, y.T.copy(), None, 0),
        lambda: ext.ops_rope(a, np.ones(1), x[0, :2], a, 4),
        lambda: ext.ops_rope(a, np.ones(1), x[0, :2], a.copy(), 3),
        lambda: ext.ops_attention(a, a, a, a, 1.), lambda: ext.ops_attention(a, a, a, a.copy(), 1., sinks=x),
        lambda: ext.ops_attention(a, None, None, a.copy(), 1., ring_kv=a),
        lambda: ext.ops_mla_attention(a, a[:, :, 0].copy(), a, 4, 1.),
        lambda: ext.ops_mla_attention(a, None, a.copy(), 4, 1., ring_kv=x),
        lambda: ext.ops_topk(x, y, y.view("q"), 4), lambda: ext.ops_topk(x, y, y.astype("i"), 4),
        lambda: ext.ops_residual_add(x, x, x), lambda: ext.ops_residual_add(x, y[:, :1].copy(), y),
    ):
        with pytest.raises((ValueError, BufferError, TypeError)):
            call()
    assert not ext.is_quarantined()


@pytest.mark.parametrize("kind,step", [(0, 2), (1, 1), (2, 4)])
@pytest.mark.parametrize("routed", [True, False])
def test_panels_and_expert_groups(ext, rng, kind, step, routed):
    # Floating routed projections use a packed GEMM for each selected expert.
    m, n, k = 71, 53, 133
    dtype = "b" if kind == 2 else "f"
    x = rng.integers(-5, 6, (m, k)).astype(dtype)
    bank = rng.integers(-5, 6, (2 if routed else 1, n, k)).astype(dtype)
    ids = np.arange(m) % len(bank)
    ref = np.einsum("mk,mnk->mn", x.astype("d"), bank[ids])

    def run(y, workers):
        def pack(a):
            panel = np.empty(((len(a)+31)//32, (k+step-1)//step, 32, step), ("H", "f", "b")[kind])
            ext.pack(kind, a, panel, False, workers)
            if k % step:
                panel[:, -1, :, k % step:] = 7
            return panel

        for e, weights in enumerate(bank):
            rows = ids == e
            dest = np.empty((rows.sum(), n), y.dtype)
            ext.gemm(kind, pack(x[rows]), pack(weights), dest, k, workers)
            y[rows] = dest
    both((m, n), "i" if kind == 2 else "f", run, ref)


@pytest.mark.parametrize("kind", [0, 2])
@pytest.mark.parametrize("routed", [True, False])
def test_moe(ext, rng, kind, routed):
    # One expert and one route is also the CPU adapter's dense Q4 GEMM.
    m, n, k = 39, 35, 131 if kind else 128
    e, top = (3, 2) if routed else (1, 1)
    ids = rng.integers(0, e, (m, top), np.int32)
    if kind:
        x = rng.integers(-120, 121, (m, k), np.int8)
        codes = rng.integers(-120, 121, (e, n, k), np.int8)
        sx = rng.uniform(.001, .01, m).astype("f")
        scales = rng.uniform(.001, .01, (e, n)).astype("f")
        bias = None
        ref = np.einsum("mk,mtnk->mtn", x.astype("i"), codes[ids]).astype("f")*(sx[:, None, None]*scales[ids])
    else:
        x = rng.normal(0, .2, (m, k)).astype("f")
        codes, scales, bias = pack_q4_g64(rng.normal(0, .2, (e, n, k)), scale_dtype=np.float32)
        ref = np.einsum("mk,mtnk->mtn", x.astype("d"), unpack_q4_g64(codes, scales, bias)[ids])
        sx = None
    for mode in (0, 1, 2):
        both(ref.shape, "f", lambda y, w: ext.moe(kind, x, ids, codes, scales, bias, sx, y, w, False, mode), ref)


def test_build_sources():
    root = Path(build_ext.__file__).parent
    assert "cpu58_ops.cpp" in build_ext._SOURCES
    assert '_ROOT / "cpu58_ops.cpp"' in (root/"build_ext.py").read_text()
    for file, symbol in [("ext.cpp", "c58_amx_gemm"), ("cpu58_ragged.cpp", "c58_amx_moe_chunk")]:
        source = (root/file).read_text()
        before, after = source.split(symbol, 1)
        assert before.rfind("#ifdef SELKIE_AMX") > before.rfind("#endif")
        assert "#endif" in after and "c58_amx_release" in source
        assert symbol in (root/"cpu58_amx.cpp").read_text()
    assert '#include "cpu58_ops.cpp"' in (root/"ext.cpp").read_text()


def test_fusion_guards():
    cfg = default_hf_config("qwen3", tiny=True, max_layers=1)
    dense = lower_hf_config_to_coreir(cfg, seq=4, include_state=False).expand()
    assert any(s.op == "attention" for s in native_steps(dense, None)[0].values())
    graph = lower_hf_config_to_coreir(cfg, seq=3, ring_cap=5).expand()
    steps, skip = native_steps(graph, 5)
    assert any(step.op == "attention" for step in steps.values())
    for op in (CoreOp.RaggedScatter, CoreOp.Reduce, CoreOp.Split):
        i = next(i for i in sorted(skip) if graph.nodes[i].op == op)
        node = graph.nodes[i]
        fenced = replace(node, meta=replace(node.meta, rounding_fence=True))
        changed = replace(graph, nodes=graph.nodes[:i]+(fenced,)+graph.nodes[i+1:])
        assert i not in native_steps(changed, 5)[1]
        shared = replace(graph, outputs=graph.outputs+node.outputs[:1])
        assert i not in native_steps(shared, 5)[1]


def checkpoint(root, family):
    if family not in ("deepseek_v2", "gemma3_text"):
        _checkpoint(root, family)
        return
    config = default_hf_config(family, tiny=True, max_layers=2)
    if family == "gemma3_text":
        config.update(sliding_window_pattern=2, attn_logit_softcapping=.7)
    (root/"config.json").write_text(json.dumps(config))
    _tokenizer(root, config["vocab_size"])
    rng = np.random.default_rng(502)
    weights = {name: rng.normal(float("norm" in name and family == "deepseek_v2"), .08, shape).astype("f")
               for name, shape in expected_weight_shapes(config).items()}
    _write_safetensors(root/"model.safetensors", weights)


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma3_text", "deepseek_v2", "gpt_oss", "cohere"])
def test_engine(tmp_path, family, monkeypatch):
    checkpoint(tmp_path, family)
    results = []
    with load_hf_model(tmp_path, "cpu", max_model_len=24) as loaded:
        for native in (False, True):
            with closing(cpu.from_hf_bundle(loaded, workers=4, use_native_ops=native)) as engine:
                regular = engine.batch_logits([[5, 6, 7, 8, 9, 10, 11]], 5)
                # Force a small ring independently of the request's length limit.
                monkeypatch.setattr(engine._executor, "_capacity", lambda end: 5)
                chunks = [[2, 3, 4, 5], [6, 7, 8]]+[[i] for i in range(9, 18)]
                with cpu._Episode(engine) as ep:
                    nxt = ep.empty((1, 1), np.int64, persistent=True)
                    rows = []
                    for chunk in chunks:
                        rows.append(ep.forward(ep.stage([chunk]), Event(), nxt))
                        assert not ep.scratch
                    state = list(ep.state.values())
                    assert state and all(len(slot) == 5 for slot in state)
                assert not ep.slabs and not ep.state and not engine._active
                assert all(not slot.any() for slot in state)
                results.append(np.vstack([regular[0], rows]))
                stats = engine.stats
                assert engine.wipe_count == 2 and stats["last_wipe_nz"] == 0 and stats["scratch_wipe_bytes"] > 0
                assert stats["native_gemm_calls"]
                ops = ["rmsnorm", "rope", "kv_commit", "activation", "vector", "residual_add",
                       "mla_attention" if family == "deepseek_v2" else "attention"]
                if family in ("deepseek_v2", "gpt_oss"):
                    ops += ["softmax", "topk"]
                for op in ops:
                    assert bool(stats["native_"+op+"_calls"]) == native, (op, dict(stats))
    ref, actual = results
    diff = np.max(abs(ref-actual))
    p, q = softmax(ref), softmax(actual)
    mbpb = abs(1000*np.mean(np.sum(p*np.log2(p/q), axis=-1)))
    print(f"{family} max_abs={diff:.9g} KL={mbpb:.6g} mBPB")
    assert diff <= 1e-5 and mbpb < 1e-6


def test_environment_toggle(tmp_path, monkeypatch):
    _checkpoint(tmp_path)
    monkeypatch.setenv("SELKIE_CPU_NATIVE_OPS", "0")
    with load_hf_model(tmp_path, "cpu") as loaded:
        with closing(cpu.from_hf_bundle(loaded)) as engine:
            assert not engine.use_native_ops
        with closing(cpu.from_hf_bundle(loaded, use_native_ops=True)) as engine:
            assert engine.use_native_ops


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2", "deepseek_v2", "gpt_oss"])
def test_dense_prefill(tmp_path, family, monkeypatch):
    checkpoint(tmp_path, family)
    rows = []
    with load_hf_model(tmp_path, "cpu", max_model_len=16) as loaded:
        for enabled in (False, True):
            with closing(cpu.from_hf_bundle(loaded, workers=4, use_native_ops=enabled)) as engine:
                monkeypatch.setattr(engine._executor, "_capacity", lambda end: None)
                rows.append(engine.batch_logits([[2, 3, 5, 7, 9], [8, 6, 4, 3, 2]]))
                stat = "native_mla_attention_calls" if family == "deepseek_v2" else "native_attention_calls"
                assert bool(engine.stats[stat]) == enabled
                assert engine.stats["native_kv_commit_calls"] == 0
                assert engine.wipe_count == 1 and engine.stats["last_wipe_nz"] == 0
    check(*rows)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_noncausal_window_attention_bounds(ext, dtype):
    # Regression for P0 scratch sizing when causal=False and window < length.
    rng = np.random.default_rng(509)
    b, t, h, kv, s, d, dv = 2, 3, 4, 2, 12, 8, 6
    q = rng.normal(size=(b, t, h, d)).astype(dtype)
    k = rng.normal(size=(b, s, kv, d)).astype(dtype)
    v = rng.normal(size=(b, s, kv, dv)).astype(dtype)
    out = np.empty((b, t, h, dv), dtype=dtype)
    scale = d ** -0.5
    ext.ops_attention(q, k, v, out, scale, window=4, causal=False, workers=4)
    # Reference: noncausal with left-bound first = max(0, q_pos + 1 - window), end = s.
    q64, k64, v64 = q.astype("d"), k.astype("d"), v.astype("d")
    ref = np.empty((b, t, h, dv), dtype=np.float64)
    group = h // kv
    for bi in range(b):
        for ti in range(t):
            first = max(0, ti + 1 - 4)
            for hi in range(h):
                kvi = hi // group
                scores = scale * (k64[bi, first:, kvi] @ q64[bi, ti, hi])
                probs = softmax(scores)
                ref[bi, ti, hi] = probs @ v64[bi, first:, kvi]
    check(out, ref)


def test_softmax_f32_single_rounding_and_nan(ext):
    # Regression for P1 DeepSeek-V2 router FP32 tie-breaking and NaN propagation.
    a = np.float32(-524 / 100000)
    b = np.nextafter(a, np.float32(0.0))
    x = np.array([[a, b, 0.0, -25.0, -25.0, -25.0],
                  [1.0, np.nan, 2.0, 3.0, 4.0, 5.0]], dtype=np.float32)
    out = np.empty_like(x)
    ext.ops_softmax(x, out, True, workers=2)
    ref0 = softmax(x[0:1].astype(np.float64)).astype(np.float32)
    assert out[0, 0] < out[0, 1]
    assert np.array_equal(out[0], ref0[0])
    assert np.all(np.isnan(out[1]))

