"""Sampling parity against the original stable full sort and greedy episode tests."""
from statistics import median
import threading
from time import perf_counter_ns

import numpy as np
import pytest

from selkie.serve.engine import (
    EngineError, GenerationRequest, LogitsEngine, _distribution, _validate_sampling, sample_next_token,
)
from selkie.serve.tokenizer import EchoTokenizer


def _reference(logits: np.ndarray, *, temperature: float = 0.0, top_p: float = 1.0,
                      top_k: int = 0, rng: np.random.Generator | None = None) -> int:
    """Sample a single row, retaining the token that crosses the nucleus threshold."""
    _validate_sampling(temperature, top_p, top_k)
    values = np.asarray(logits)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("logits must be a nonempty vector of finite values")
    if temperature == 0 or top_k == 1:
        return int(values.argmax())
    ids = None
    if 0 < top_k < values.size:
        ids = np.argpartition(values, -top_k)[-top_k:]
        values = values[ids]
    values = values.astype(np.float64)
    with np.errstate(over="ignore", under="ignore"):
        probs = np.exp((values - values.max()) / temperature)
    probs /= probs.sum()
    if top_p < 1:
        order = np.argsort(-probs, kind="stable")
        keep = order[:np.searchsorted(np.cumsum(probs[order]), top_p) + 1]
        ids = keep if ids is None else ids[keep]
        probs = probs[keep]
        probs /= probs.sum()
    rng = np.random.default_rng() if rng is None else rng
    index = rng.choice(probs.size, p=probs)
    return int(index if ids is None else ids[index])


class _Capture:
    def choice(self, size, *, p):
        assert size == p.size
        self.probs = p.copy()
        return 0


def _check(row, temperature, top_p, top_k, monkeypatch):
    options = dict(temperature=temperature, top_p=top_p, top_k=top_k)
    if temperature and top_k != 1:
        # Observe the reference's stable permutation and the exact FP64
        # probabilities passed to choice, leaving its source unchanged.
        capture = _Capture()
        ids = np.arange(row.size)
        if 0 < top_k < row.size:
            ids = np.argpartition(row, -top_k)[-top_k:]
        original = np.argsort

        def observe(*args, **kwargs):
            capture.order = original(*args, **kwargs)
            return capture.order

        with monkeypatch.context() as patch:
            patch.setattr(np, "argsort", observe)
            _reference(row, rng=capture, **options)
        if top_p < 1:
            ids = ids[capture.order[:capture.probs.size]]
        actual, probs = _distribution(row, **options)
        np.testing.assert_array_equal(ids, np.arange(row.size) if actual is None else actual)
        assert probs.dtype == capture.probs.dtype == np.float64
        assert probs.tobytes() == capture.probs.tobytes()

    left, right = np.random.default_rng(12), np.random.default_rng(12)
    for _ in range(4):
        assert sample_next_token(row, rng=left, **options) == _reference(row, rng=right, **options)
    assert left.random() == right.random()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32])
@pytest.mark.parametrize("temperature", [0., .001, .5, 1., 2., 10.])
@pytest.mark.parametrize("top_p,top_k", [
    (1., 0), (.9, 0), (.2, 1), (1., 53), (.91, 50), (.75, 5000), (.8, 8192), (.5, 9000),
])
def test_exact_distribution(dtype, temperature, top_p, top_k, monkeypatch):
    row = (np.random.default_rng(23).standard_normal(8192) * 3).astype(dtype)
    _check(row, temperature, top_p, top_k, monkeypatch)


@pytest.mark.parametrize("row", [
    np.zeros(8192),
    np.tile([3., 3., 3., 3., 2., -50.], 4096),
    np.tile([1e-19, -1e-19, 0., -100., -50.], 1600),
    np.tile([-1e6, -1e3, 1e3, 1e6, 1e6], 1300),
    np.r_[0., -1., -709., -743., -744., -745., -746., -1e6],
    np.r_[np.zeros(8192), 1e6],
    np.array([np.finfo(float).max, -np.finfo(float).max, 0.]),
    np.array([0.]),
])
@pytest.mark.parametrize("top_p,top_k", [(.5, 0), (.9, 0), (np.nextafter(1., 0.), 0), (.7, 4500)])
def test_boundaries(row, top_p, top_k, monkeypatch):
    _check(row, 1., top_p, top_k, monkeypatch)
    for t, k in ((0., 0), (1., 1)):
        assert sample_next_token(row, temperature=t, top_k=k) == int(row.argmax())


def _fresh_logits(rng, *, peaked=False):
    row = rng.standard_normal(152064, dtype=np.float32)
    if peaked:
        row *= 3.
        row[np.argpartition(row, -32)[-32:]] += 4.
    return row


@pytest.mark.parametrize("peaked", [False, True])
def test_full_vocab_parity(peaked, monkeypatch):
    row = _fresh_logits(np.random.default_rng(1), peaked=peaked)
    _check(row, 1., .9, 0, monkeypatch)
    if peaked:
        assert 1 < _distribution(row, 1., .9, 0)[0].size <= 64


def test_unrepresentative_tail_sample(monkeypatch):
    # The strided sample sees only high logits, but those alone cannot
    # supply the nucleus. The second candidate set must include lower ties.
    row = np.tile([-2., -100.], 4096)
    row[::128] = 1.
    _check(row, 1., .9, 0, monkeypatch)


def test_colliding_radix_keys(monkeypatch):
    # The adjacent low logits differ only in bits dropped by the first
    # radix pass. Preserving input order for those would be incorrect.
    row = np.tile([0., 1.e-12, 1., -100.], 2048)
    _check(row, 1., .9, 0, monkeypatch)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_tail_rejected_before_top_k(bad):
    row = _fresh_logits(np.random.default_rng(1))
    row[-1] = bad
    with pytest.raises(ValueError, match="finite"):
        sample_next_token(row, temperature=1., top_p=.9, top_k=50)


def test_numpy_scalar_promotion():
    row = np.linspace(-1., 1., 4096)
    for temperature in (1., np.longdouble(1.), np.longdouble(1.5)):
        left, right = _Capture(), _Capture()
        _reference(row, temperature=temperature, top_p=.9, rng=left)
        sample_next_token(row, temperature=temperature, top_p=.9, rng=right)
        assert left.probs.dtype == right.probs.dtype
        np.testing.assert_array_equal(left.probs, right.probs)


@pytest.mark.parametrize("row", [[], [np.inf], [-np.inf], [0., np.nan], [[0.]], 4.])
@pytest.mark.parametrize("kwargs", [{}, {"temperature": 1.}, {"top_k": 1}])
def test_invalid_logits(row, kwargs):
    with pytest.raises(ValueError, match="nonempty vector"):
        sample_next_token(np.asarray(row), **kwargs)


@pytest.mark.parametrize("kwargs", [
    {"temperature": -1}, {"temperature": np.inf}, {"temperature": np.nan},
    {"top_p": np.nan}, {"top_p": 0.}, {"top_p": 1.01},
    {"top_k": -1}, {"top_k": True}, {"top_k": 1.5},
])
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        sample_next_token(np.ones(3), **kwargs)


class _Device(LogitsEngine):
    def __init__(self, tokens):
        super().__init__(EchoTokenizer(), "mock", backend="mock", quant="none", max_model_len=32)
        self.tokens = tokens
        self.closed = False
        self.received = []

    def step_greedy_token(self, prompt_ids, cancel_event):
        assert prompt_ids == [65]
        try:
            for token in self.tokens:
                previous = yield token
                self.received.append(previous)
        finally:
            self.closed = True

    def _logits(self, prompt_ids, cancel_event):
        raise AssertionError("greedy decoding transferred logits")


@pytest.mark.parametrize("params", [dict(temperature=0.), dict(temperature=.9, top_k=1)])
@pytest.mark.parametrize("stops,text,n,reason", [
    ({}, "éxyz", 6, "stop"),
    (dict(stop_strings=["xy"]), "é", 4, "stop"),
    (dict(stop_token_ids=[121]), "éx", 4, "stop"),
    (dict(ignore_eos=True), "éxyz!", 7, "length"),
])
def test_greedy_device_episode(params, stops, text, n, reason):
    tokens = [*"éxyz".encode(), 256, 33]
    device = _Device(tokens)
    events = list(device.generate(GenerationRequest([65], 7, **params, **stops)))
    assert [e.token_id for e in events] == tokens[:n]
    assert device.received == tokens[:n - 1] and device.closed
    assert "".join(e.text_delta for e in events) == text
    assert events[-1].finish_reason == reason
    assert events[-1].completion_tokens == n and events[-1].prompt_tokens == 1
    assert events[0].ttft_ms >= 0 and events[0].tpot_ms is None
    assert all(e.ttft_ms == events[0].ttft_ms and e.tpot_ms >= 0 for e in events[1:])


def test_stochastic_uses_logits_and_excludes_padding():
    class Both(_Device):
        def _logits(self, prompt_ids, cancel_event):
            logits = np.full(self.info.vocab_size + 1, -1e6)
            logits[66], logits[-1] = 0., 1e6
            yield logits

    for k in (0, 2):
        device = Both([67])
        event, = device.generate(GenerationRequest([65], 1, temperature=1., top_k=k))
        assert event.token_id == 66 and not device.closed


def test_greedy_cancel_and_close():
    req = GenerationRequest([65], 4, temperature=0.)
    cancel = threading.Event()
    device = _Device([66, 67])
    stream = device.generate(req, cancel)
    assert next(stream).token_id == 66
    cancel.set()
    assert list(stream) == [] and device.closed
    device = _Device([66])
    assert list(device.generate(req, cancel)) == [] and not device.closed
    stream = device.generate(req)
    next(stream)
    stream.close()
    assert device.closed

    def interrupted():
        cancel.set()
        yield 66

    cancel.clear()
    device = _Device(interrupted())
    assert list(device.generate(req, cancel)) == [] and device.closed


@pytest.mark.parametrize("tokens", [[], [-1], [259], [True], [None]])
def test_invalid_device_output_closes_episode(tokens):
    device = _Device(tokens)
    with pytest.raises(EngineError):
        list(device.generate(GenerationRequest([65], 1, temperature=0.)))
    assert device.closed


def test_greedy_validation_and_backend_error():
    def failed():
        yield 66
        raise RuntimeError("device failure")

    device = _Device(failed())
    with pytest.raises(ValueError, match="top_p"):
        list(device.generate(GenerationRequest([65], 2, temperature=0., top_p=0.)))
    assert not device.closed
    with pytest.raises(RuntimeError, match="device failure"):
        list(device.generate(GenerationRequest([65], 2, top_k=1)))
    assert device.closed


@pytest.mark.parametrize("temperature", [0., 1.], ids=["greedy", "peaked_top_p"])
def test_fresh_row_latency(temperature):
    rows = np.random.default_rng(1)
    draws = np.random.default_rng(1)
    times = []
    for _ in range(41):
        row = _fresh_logits(rows, peaked=temperature > 0)
        start = perf_counter_ns()
        sample_next_token(row, temperature=temperature, top_p=.9, rng=draws)
        times.append((perf_counter_ns() - start) / 1000)
    elapsed = median(times)
    print(f"fresh-row median {elapsed:.3f} µs, min {min(times):.3f} µs")
    if temperature == 0:
        assert elapsed <= 50
    else:
        assert elapsed < 1000
