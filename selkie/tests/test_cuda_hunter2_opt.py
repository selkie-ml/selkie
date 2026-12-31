"""Host oracles and dispatch contracts for lossless CUDA specializations."""
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import emit, real_decode as decode, serve_adapter as serve
from selkie.backends.cuda_cute import sm103_kernels as kernels
from selkie.serve.engine import GenerationRequest
from selkie.serve.tokenizer import EchoTokenizer


@pytest.fixture
def torch():
    lib = pytest.importorskip("torch")
    threads = lib.get_num_threads()
    lib.set_num_threads(1)
    try:
        yield lib
    finally:
        lib.set_num_threads(threads)


@pytest.fixture
def episode(torch):
    caches, prompts = [], []
    stream = Mock()
    runtime = NS(cuda=NS(current_stream=lambda device: stream), inference_mode=torch.inference_mode)
    cfg = NS(layers=2, kv_heads=2, head_dim=8)
    engine = serve._CudaEngine(EchoTokenizer(), "tiny", runtime, cfg,
                               {"model.embed_tokens.weight": torch.empty(0)},
                               max_model_len=12, quant="bf16")
    engine._bound_kv = True

    def forward(ids, start, cache, cancel):
        if not start:
            caches.append(cache)
            prompts.append(ids)
        cache.fill_(42)
        logits = np.zeros(engine.info.vocab_size, np.float32)
        logits[65] = 1
        return logits

    engine._forward = forward
    return engine, caches, prompts, stream


@pytest.mark.parametrize("prompt,tokens,bos,expected", [
    ([1, 2], 3, None, 5), ([], 3, 7, 4), ([], 2, None, 3),
    ([1]*10, 5, None, 12), ([1]*12, 3, None, 0), ([], 0, None, 0),
])
def test_capacity(episode, prompt, tokens, bos, expected):
    engine, caches, prompts, stream = episode
    engine.tokenizer.bos_token_id = bos
    events = list(engine.generate(GenerationRequest(prompt, tokens, temperature=0)))
    assert events[-1].finish_reason == "length"
    assert serve._generation.get() is None
    if not expected:
        assert not caches and not stream.synchronize.called
        return
    assert prompts == [prompt or [bos or engine.info.eos_token_ids[0]]]
    assert caches[0].shape == (2, 2, 2, expected, 8)
    assert not caches[0].count_nonzero()
    stream.synchronize.assert_called_once()


@pytest.mark.parametrize("outcome", ["close", "cancel", "exception"])
def test_interleaved_and_direct_teardown(episode, outcome):
    engine, caches, _, stream = episode
    cancel = Event()
    request = engine.generate(GenerationRequest([1], 4, temperature=0), cancel)
    next(request)
    assert serve._generation.get() is None
    direct = engine._logits([2], Event())
    next(direct)
    assert [t.size(-2) for t in caches] == [5, 12]
    if outcome == "exception":
        engine._forward = Mock(side_effect=ValueError("failed forward"))
        with pytest.raises(ValueError, match="failed forward"):
            next(request)
    elif outcome == "cancel":
        cancel.set()
        assert list(request) == []
    else:
        request.close()
    assert not caches[0].count_nonzero() and caches[1].count_nonzero()
    direct.close()
    assert not caches[1].count_nonzero() and stream.synchronize.call_count == 2
    assert list(engine._logits([1], Event(), 0)) == []
    assert len(caches) == 2


def test_first_next_error_and_opt_out(episode):
    engine, caches, _, stream = episode
    engine._bound_kv = False
    before = engine._forward

    def fail(*args):
        before(*args)
        raise ValueError("prefill")

    engine._forward = fail
    with pytest.raises(ValueError, match="prefill"):
        next(engine.generate(GenerationRequest([1], 1)))
    assert serve._generation.get() is None and not caches[0].count_nonzero()
    assert caches[0].size(-2) == 12
    stream.synchronize.assert_called_once()


@pytest.mark.parametrize("kind", ["llama", "qwen3"])
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_forward_local_angles(torch, monkeypatch, kind, dtype):
    cfg = serve._layout(dict(model_type=kind, num_hidden_layers=2, hidden_size=32,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                             intermediate_size=64, vocab_size=16, rms_norm_eps=1e-6))
    rng = torch.Generator().manual_seed(12)
    weights = {n: (torch.randn(s, generator=rng)*0.25).to(getattr(torch, dtype))
               for n, s in cfg.shapes.items()}
    engine = serve._CudaEngine(NS(vocab_size=16, eos_token_ids=(0,)), "tiny", torch,
                               cfg, weights, quant=dtype, max_model_len=8)
    angles = Mock(wraps=decode._angles)
    monkeypatch.setattr(decode, "_angles", angles)
    outputs = []
    for mode in ("baseline", "hoist", "fused"):
        angles.reset_mock()
        engine._rope_mode = mode
        cache = torch.zeros(2, 2, 2, 8, 8, dtype=getattr(torch, dtype))
        results = [engine._forward(ids, start, cache, Event())
                   for ids, start in (([1, 2], 0), ([3], 2), ([4], 3))]
        assert angles.call_count == (12 if mode == "baseline" else 3)
        if mode != "baseline":
            assert [c.args[0].tolist() for c in angles.call_args_list] == [[0, 1], [2], [3]]
        outputs.append((np.stack(results).tobytes(), cache.view(torch.int16).numpy().tobytes()))
    assert outputs[0] == outputs[1] == outputs[2]
    src = decode.rotate_append_source(dtype == "bfloat16")
    assert src.count("__fmul_rn") == 4 and "__fsub_rn" in src and "__fadd_rn" in src
    assert "fmaf" not in src


def op(kind, codec="q4_g64", names=("weight",)):
    return NS(op=NS(value=kind), attrs=dict(codec=codec, K=8, E=2, f=256), weights=names)


@pytest.mark.parametrize("m,cap,k,codec,enabled", [
    (4, (8, 9), 512, "q4_g64", True), (1, (8, 9), 256, "q4_g64", True),
    (4, (8, 9), 320, "q4_g64", False), (5, (8, 9), 512, "q4_g64", False),
    (4, (10, 3), 512, "q4_g64", False), (4, (8, 9), 512, "bf16", False),
])
def test_panel_dispatch(torch, monkeypatch, m, cap, k, codec, enabled):
    monkeypatch.delenv("SELKIE_CUDA_ADA_PANEL", raising=False)
    spec = NS(ops=[op("Linear", codec)])
    codes = torch.arange(8*k//2).to(torch.uint8).reshape(8, -1)
    scale = torch.arange(8*k//64, dtype=torch.float16).reshape(8, -1)
    original = codes, scale, -scale
    weights = dict(weight=original)
    decode._prepare_q4(spec, weights, m, cap)
    assert (len(weights["weight"]) == 2) == enabled
    if enabled:
        words, pairs = weights["weight"]
        assert torch.equal(words.transpose(1, 2).reshape(8, -1).view(torch.uint8), codes)
        assert torch.equal(pairs.transpose(1, 2).reshape(8, -1).view(torch.float16),
                           torch.stack((scale, -scale), -1).flatten(1))
    monkeypatch.setenv("SELKIE_CUDA_ADA_PANEL", "0")
    weights["weight"] = original
    decode._prepare_q4(spec, weights, m, cap)
    assert weights["weight"] is original


def test_ada_panel_launch(torch, monkeypatch):
    x = torch.empty(4, 4096)
    words = torch.empty(1, dtype=torch.int32).expand(14336//4, 4096//8, 4)
    pairs = torch.empty(1, dtype=torch.int32).expand(14336//4, 4096//64, 4)
    panel = Mock()
    monkeypatch.setattr(decode, "_ada_panel", panel)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    y = decode.linear(x, (words, pairs), "q4_g64")
    panel.assert_called_once_with(4, 2)
    panel.return_value.assert_called_once()
    args = panel.return_value.call_args.args
    assert args[:3] == ("selkie_q4_panel", (1792, 1), 64)
    assert args[3].data_ptr() == x.data_ptr()
    assert args[4] is words and args[5] is pairs and args[6] is y
    assert args[7:] == (14336, 4096)


def test_stream_emission():
    for rows in range(1, 5):
        for ilp in (1, 2):
            src = kernels.panel_source(rows, ilp, arch="sm89")
            assert "ld.global.v8" not in src and "a.lo=x[0]; a.hi=x[1]" in src
            assert "lop3.b32" in src and "sc*0.0625f,bi" in src
            assert src.count("s=fmaf(a[r]") == 8 and "selkie_warp_sum(sums" in src
    assert "ld.global.v8" in kernels.panel_source(1)
    with pytest.raises(ValueError):
        kernels.panel_source(4, arch="sm75")


@pytest.mark.parametrize("m,d,enabled,count", [(1,128,True,1), (4,128,True,1),
                                                (4,128,False,8), (5,128,True,10),
                                                (2,64,True,4)])
def test_attention_launches(torch, monkeypatch, m, d, enabled, count):
    monkeypatch.delenv("SELKIE_CUDA_SINGLETONS", raising=False)
    launch = Mock()
    monkeypatch.setattr(decode, "compile_kernels", lambda *a, **kw: launch)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    q = torch.empty(m, 32*d)
    kv = torch.empty(m, 8*d, dtype=torch.bfloat16)
    decode.attention((q, kv, kv), dict(H=32, KV=8, HD=d, kv_codec="bf16"), {},
                     singletons=enabled)
    assert launch.call_count == count
    if count == 1:
        assert launch.call_args.args[:3] == ("selkie_flash_singletons", (32, m), 32)


@pytest.mark.parametrize("arch", ["sm89", "sm103"])
def test_singleton_order_and_zero_mass(arch):
    for splits in (4, 16):
        for length in range(1, 5):
            parts = [range(i*length//splits, (i+1)*length//splits) for i in range(splits)]
            assert [tuple(p) for p in parts if p] == [(t,) for t in range(length)]
    src = emit.emit_flash_singletons(arch, 32, 8).split("void selkie_flash_singletons")[1]
    assert "scratch" not in src and "t<=row" in src
    assert "fmax_nan(neg_inf,score)" in src and "flash_weight(score,single)" in src
    assert src.index("weight==0.f") < src.index("fmax_nan(peak,single)")
    assert "mass=fmaf(mass,a,__fmul_rn(weight,b));" in src
    assert "part=fmaf(p,float(v[src+j]),0.f*alpha);" in src
    assert "num[j]=fmaf(num[j],a,__fmul_rn(part,b));" in src
    assert "mass==0.f ? 0.f" in src


def test_singleton_merge_bits():
    # Model the split scratch with FP32 stores and the ordered merge with
    # one FMA per update. Include empty, underflowed and NaN contributions.
    f = np.float32

    def weight(x, peak):
        if np.isneginf(x) and not np.isnan(peak):
            return f(0)
        return np.exp(f(x - peak))

    def merge(partials):
        peak, mass, num = f(-np.inf), f(0), f(0)
        for score, size, value in partials:
            if size == 0:
                continue
            peak2 = np.maximum(peak, score)
            a, b = weight(peak, peak2), weight(score, peak2)
            mass = f(float(mass)*float(a) + float(f(size*b)))
            num = f(float(num)*float(a) + float(f(value*b)))
            peak = peak2
        return f(0) if mass == 0 else f(num/mass)

    for scores in ((-np.inf,)*4, (1.5, -101., 2.3, 0.1), (3., -np.inf, 3., 2.), (np.nan, 1.)):
        partials = []
        for i, score in enumerate(map(f, scores)):
            peak = np.maximum(f(-np.inf), score)
            p = weight(score, peak)
            partials.append((peak, p, f(p*f(1.25-i))))
        for splits in (4, 16):
            bounds = [s*len(scores)//splits for s in range(splits+1)]
            scratch = [partials[i] if i != j else (f(-np.inf), f(0), f(0))
                       for i, j in zip(bounds, bounds[1:])]
            assert merge(partials).tobytes() == merge(scratch).tobytes()


def test_expert_permutation(torch, monkeypatch):
    monkeypatch.delenv("SELKIE_CUDA_EXPERT_LANES", raising=False)
    rng = np.random.default_rng(85)
    e, n, d = 2, 512, 512
    spec = NS(ops=[op("GroupedMoE", names=("gate", "down"))])
    weights, expected = {}, {}
    for name, rows, k in (("gate", n, d), ("down", d, n//2)):
        codes = rng.integers(0, 256, (e, rows, k//2), dtype=np.uint8)
        scale = rng.uniform(.001, .01, (e, rows, k//64)).astype(np.float16)
        bias = rng.uniform(-.2, .2, scale.shape).astype(np.float16)
        expected[name] = codes, np.stack((scale, bias), -1)
        packed = emit.repack_weights_cuda((codes, scale, bias), "q4_g64")
        weights[name] = tuple(torch.from_numpy(packed[t]) for t in ("codes","scales","biases"))
    before = sum(t.nbytes for w in weights.values() for t in w)
    decode._prepare_q4(spec, weights, 4, (10, 3))
    assert sum(t.nbytes for w in weights.values() for t in w) == before
    for name, (codes, pairs) in weights.items():
        raw, affine = expected[name]
        restored = codes.permute(0,1,4,2,3,6,7,5).reshape(raw.shape)
        meta = pairs.permute(0,1,4,2,3,5).reshape(affine.shape)
        assert restored.numpy().tobytes() == raw.tobytes()
        assert meta.numpy().tobytes() == affine.tobytes()
        for lane in range(32):
            g, j = divmod(lane, 4)
            for tile in range(codes.size(2)):
                offset = tile*128
                assert np.array_equal(codes[1,1,tile,1,g,j].flatten(),
                                      raw[1,8+g,offset+64+j:offset+128:4])
                assert np.array_equal(pairs[1,1,tile,:,g], affine[1,8+g,4*tile:4*tile+4])


def test_lane_source():
    args = 128, 8, 2048, 768, 0., 0.
    packed = kernels.q4_expert_source(*args, lane_packed=True)
    assert "__shfl_sync" not in packed and "tile*64+32+lane" in packed
    assert "meta[p]+8*(2*h+group)" in packed and "q4_weight_pair(u,byte+1" in packed
    for text in ("mma.sync.aligned.m16n8k16", "bf16_fence(y)", "cvt.rn.bf16x2"):
        assert text in packed and text in kernels.q4_expert_source(*args)
    with pytest.raises(ValueError):
        kernels.q4_expert_source(*args, lane_packed=True, columns=16)
