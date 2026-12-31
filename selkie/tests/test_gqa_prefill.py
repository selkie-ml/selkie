"""CPU checks for causal prefill and CUDA Flash attention dispatch."""
from contextlib import contextmanager
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from selkie.backends.cuda_cute import serve_adapter as cuda

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module", autouse=True)
def _tiny_tensor_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _inputs(groups, length, dtype=torch.float32):
    rng = torch.Generator().manual_seed(31)
    query = torch.randn(length, 2 * groups, 8, generator=rng, dtype=dtype).transpose(0, 1)
    keys = torch.randn(2, length + 7, 8, generator=rng, dtype=dtype)
    values = torch.randn(2, length + 7, 8, generator=rng, dtype=dtype)
    keys[:, length:] = float("nan")
    values[:, length:] = float("inf")
    return query, keys, values


def _flatten(context):
    return context.flatten(0, 1).transpose(0, 1).reshape(context.shape[2], -1)


def _reference(query, keys, values):
    heads, length, _ = query.shape
    groups = heads // keys.shape[0]
    k = keys[:, :length].repeat_interleave(groups, 0)
    v = values[:, :length].repeat_interleave(groups, 0)
    return _flatten(torch.nn.functional.scaled_dot_product_attention(
        query[None], k[None], v[None], is_causal=True))


@pytest.mark.parametrize("groups", [1, 4, 8])
@pytest.mark.parametrize("length", [1, 17, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_matches_reference(groups, length, dtype):
    query, keys, values = _inputs(groups, length, dtype)
    actual = _flatten(cuda._prefill_sdpa(torch, query, keys, values, length))
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, _reference(query, keys, values), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("groups", [1, 4, 8])
def test_prefill_is_causal(groups):
    length, t = 17, 6
    query, keys, values = _inputs(groups, length)
    before = _flatten(cuda._prefill_sdpa(torch, query, keys, values, length))
    keys[:, t + 1:length].neg_()
    values[:, t + 1:length].add_(10)
    after = _flatten(cuda._prefill_sdpa(torch, query, keys, values, length))
    assert torch.equal(before[:t + 1], after[:t + 1])
    assert not torch.equal(before[t + 1:], after[t + 1:])


def _mock_flash(monkeypatch, path):
    attention = torch.nn.attention
    events = []

    def legacy_params(q, k, v, mask, dropout, causal):
        return q, k, v, mask, dropout, causal, False

    def modern_params(q, k, v, mask, dropout, causal, enable_gqa):
        return q, k, v, mask, dropout, causal, enable_gqa

    def legacy_fields(*args):
        assert len(args) == 6
        return legacy_params(*args)

    legacy_fields.is_causal = True

    def can_flash(params, debug):
        q, k, v, mask, dropout, causal, native = params
        assert mask is None and dropout == 0.0 and causal is True and debug is False
        assert native == (q.shape[1] != k.shape[1])
        assert k.shape == v.shape
        events.append("native" if native else "expanded")
        return path == "native" or (path in ("legacy", "legacy_fields", "expanded") and not native)

    @contextmanager
    def kernel(backend):
        assert backend == attention.SDPBackend.FLASH_ATTENTION
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    params = {"legacy": legacy_params, "legacy_fields": legacy_fields}.get(path, modern_params)
    monkeypatch.setattr(attention, "SDPAParams", params)
    monkeypatch.setattr(torch.backends.cuda, "can_use_flash_attention", can_flash)
    monkeypatch.setattr(attention, "sdpa_kernel", kernel)
    return events


@pytest.mark.parametrize("path,probes", [
    ("equal", []),
    ("native", ["native"]),
    ("legacy", ["expanded"]),
    ("legacy_fields", ["expanded"]),
    ("expanded", ["native", "expanded"]),
    ("fallback", ["native", "expanded"]),
])
def test_prefill_dispatch(monkeypatch, path, probes):
    if path == "native" and not hasattr(torch.nn.attention.SDPAParams, "enable_gqa"):
        pytest.skip("CPU SDPA requires PyTorch 2.5+ for enable_gqa")
    groups, length = (1 if path == "equal" else 4), 17
    query, keys, values = _inputs(groups, length)
    expected = _reference(query, keys, values)
    events = _mock_flash(monkeypatch, path)
    repeat = torch.Tensor.repeat_interleave
    real_sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def repeat_spy(tensor, repeats, dim):
        assert path == "fallback"
        assert (repeats, dim) == (groups, 0)
        events.append("repeat")
        return repeat(tensor, repeats, dim)

    def sdpa_spy(q, k, v, **kwargs):
        events.append("sdpa")
        calls.append((q, k, v, kwargs))
        return real_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(torch.Tensor, "repeat_interleave", repeat_spy)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", sdpa_spy)
    context = cuda._prefill_sdpa(torch, query, keys, values, length)
    torch.testing.assert_close(_flatten(context), expected, atol=1e-5, rtol=1e-5)
    (q, k, v, kwargs), = calls
    assert kwargs == ({"is_causal": True, "enable_gqa": True} if path == "native"
                      else {"is_causal": True})
    assert context.shape == q.shape
    if path in ("legacy", "legacy_fields", "expanded"):
        assert q.shape == k.shape == v.shape == (2, groups, length, 8)
        assert k.stride(1) == v.stride(1) == 0
    else:
        assert q.shape == (1, groups * 2, length, 8)
        assert k.shape == v.shape == (1, 2 if path == "native" else groups * 2, length, 8)
    if path == "fallback":
        assert events == probes + ["repeat", "repeat", "sdpa"]
    else:
        assert events == probes + (["sdpa"] if path == "equal" else ["enter", "sdpa", "exit"])
        for arg, source in ((q, query), (k, keys), (v, values)):
            assert arg.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()


@pytest.mark.parametrize("path", ["native", "legacy"])
@pytest.mark.parametrize("error", [RuntimeError("simulated CUDA out of memory"), TypeError("kernel error")])
def test_prefill_propagates_kernel_errors(monkeypatch, path, error):
    events = _mock_flash(monkeypatch, path)
    sdpa = Mock(side_effect=error)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", sdpa)
    monkeypatch.setattr(torch.Tensor, "repeat_interleave", lambda *args: pytest.fail("unexpected fallback"))
    with pytest.raises(type(error), match=str(error)):
        cuda._prefill_sdpa(torch, *_inputs(4, 17), 17)
    sdpa.assert_called_once()
    assert events == ["native" if path == "native" else "expanded", "enter", "exit"]


@pytest.mark.parametrize("missing", ["attention", "SDPAParams", "sdpa_kernel", "SDPBackend",
                                     "can_use_flash_attention"])
def test_missing_flash_api(monkeypatch, missing):
    inputs = _inputs(4, 17)
    expected = _reference(*inputs)
    owner = {"attention": torch.nn, "can_use_flash_attention": torch.backends.cuda}
    monkeypatch.delattr(owner.get(missing, torch.nn.attention), missing)
    actual = _flatten(cuda._prefill_sdpa(torch, *inputs, 17))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("heads,kv_heads,end", [(3, 2, 17), (0, 2, 17), (4, 0, 17), (4, 2, 16)])
def test_invalid_prefill(heads, kv_heads, end):
    query = torch.empty(heads, 17, 8)
    keys = torch.empty(kv_heads, 18, 8)
    with pytest.raises(ValueError):
        cuda._prefill_sdpa(torch, query, keys, keys, end)


def test_forward_prefill_and_decode(monkeypatch):
    cfg = cuda._layout(dict(model_type="llama", num_hidden_layers=1, hidden_size=32,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                            intermediate_size=64, vocab_size=16, rms_norm_eps=1e-6))
    rng = torch.Generator().manual_seed(47)
    weights = {name: torch.randn(shape, generator=rng) for name, shape in cfg.shapes.items()}
    tokenizer = SimpleNamespace(vocab_size=16, eos_token_ids=(0,))
    engine = cuda._CudaEngine(tokenizer, "tiny", torch, cfg, weights, quant="fp32", max_model_len=8)
    cache = torch.zeros(1, 2, 2, 8, 8)
    cancel = Event()
    prefill = Mock(wraps=cuda._prefill_sdpa)
    monkeypatch.setattr(cuda, "_prefill_sdpa", prefill)
    assert engine._forward([1, 2, 3], 0, cache, cancel).shape == (16,)
    prefill.assert_called_once()
    assert prefill.call_args.args[-1] == 3

    sdpa = Mock(wraps=torch.nn.functional.scaled_dot_product_attention)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", sdpa)
    assert engine._forward([4], 3, cache, cancel).shape == (16,)
    prefill.assert_called_once()
    sdpa.assert_called_once()
    q, k, v = sdpa.call_args.args
    assert q.shape == (2, 2, 1, 8)
    assert k.shape == v.shape == (2, 1, 4, 8)
    assert not sdpa.call_args.kwargs
    assert torch.equal(k, cache[0, 0, :, None, :4])
    assert torch.equal(v, cache[0, 1, :, None, :4])

    before = cache.clone()
    with pytest.raises(ValueError, match="non-zero KV cache offset requires single-token decode"):
        engine._forward([5, 6], 4, cache, cancel)
    assert torch.equal(cache, before)
    for ids, start in (([5, 6], -3), ([5], -1), ([], 0), ([5], 8), ([5] * 9, 0)):
        with pytest.raises(ValueError, match="invalid KV cache range"):
            engine._forward(ids, start, cache, cancel)
        assert torch.equal(cache, before)
    assert engine._forward([5], 7, cache, cancel).shape == (16,)
