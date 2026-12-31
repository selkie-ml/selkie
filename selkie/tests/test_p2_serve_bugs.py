"""CPU regressions for CUDA teardown, HIP checkpoint selection and stream boundaries."""
from contextlib import ExitStack
import ctypes as ct
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import serve_adapter as cuda
from selkie.backends.rocm_hip import serve_adapter as hip
from selkie.serve.engine import GenerationRequest, LogitsEngine
from selkie.serve.tokenizer import EchoTokenizer, StreamDecoder, Tokenizer
from selkie.tests.test_zero_pytorch_serve import MockDriver


class _TrackingDriver(MockDriver):
    def __init__(self, stack):
        super().__init__(stack)
        self.events = []
        self.hosts = set()
        self.failed_wipes = set()
        self.fail_bind = False

    def bind(self):
        if self.fail_bind:
            raise RuntimeError("bind failed")

    def alloc(self, size, owner):
        ptr = super().alloc(size, owner)
        owner.callback(self.events.append, "free device")
        return ptr

    def pinned(self, size, owner):
        ptr = super().pinned(size, owner)
        self.hosts.add(ptr)
        owner.callback(self.events.append, "free host")
        return ptr

    def wipe(self, ptr, size):
        if ptr in self.failed_wipes:
            raise RuntimeError("wipe failed")
        super().wipe(ptr, size)
        self.events.append("wipe device")


@pytest.fixture
def engine(monkeypatch):
    resources = ExitStack()
    driver = _TrackingDriver(resources)
    resources.callback(driver.events.append, "release resources")
    memset = ct.memset

    def trace_zero(ptr, value, size):
        result = memset(ptr, value, size)
        if ptr in driver.hosts and value == 0:
            driver.events.append("zero host")
        return result

    monkeypatch.setattr(ct, "memset", trace_zero)
    tok = EchoTokenizer()
    cfg = cuda._layout(dict(model_type="llama", num_hidden_layers=1, hidden_size=16,
                            num_attention_heads=2, intermediate_size=32,
                            vocab_size=tok.vocab_size, rms_norm_eps=1e-5))
    weights = {key: driver.upload(np.ones(shape, np.float16)) for key, shape in cfg.shapes.items()}
    weights["freq"] = driver.upload(np.ones(cfg.head_dim, np.float32))
    return cuda._CudaEngine(tok, "tiny", driver, cfg, weights, resources,
                            quant="fp16", max_model_len=8)


_RELEASE = ["wipe device", "zero host", "free host", "free device"]


def _check_retry(engine, session):
    driver = engine._driver
    assert engine._episodes == {session} and engine._weights
    assert session.closed is False and session._closing is True
    with pytest.raises(RuntimeError, match="episode is closed"):
        session.forward([1], 0)
    before = driver.events.copy()
    engine.close()
    assert session.closed and session._device_wiped and session._host_wiped
    assert not session._host_busy and not session._device_quarantined
    assert not engine._episodes and not engine._weights
    driver.fail_bind = True
    engine.close()
    session.close()
    assert driver.events == before + _RELEASE + ["release resources"]


@pytest.mark.parametrize("outcome", ["logits", "greedy", "cancel", "write", "read"])
def test_bind_failure_after_forward(engine, monkeypatch, outcome):
    driver = engine._driver
    with pytest.raises(RuntimeError, match="bind failed"):
        with engine.episode(1, 4) as session:
            if outcome in ("write", "read"):
                monkeypatch.setattr(driver, outcome, Mock(side_effect=RuntimeError("copy failed")))
                with pytest.raises(RuntimeError, match="copy failed"):
                    session.forward([1], 0)
            elif outcome == "cancel":
                cancel = Mock()
                cancel.is_set.side_effect = [False, True]
                assert session.forward([1], 0, cancel, eager=True) is None
            else:
                session.forward([1], 0, greedy=outcome == "greedy")
            snapshot = ct.string_at(session.host, session.host_size)
            assert any(snapshot)
            driver.fail_bind = True

    busy = outcome in ("cancel", "write", "read")
    assert session._host_busy is busy
    assert session._host_wiped is not busy
    assert ct.string_at(session.host, session.host_size) == (snapshot if busy else bytes(session.host_size))
    assert driver.events == ([] if busy else ["zero host"])
    driver.fail_bind = False
    _check_retry(engine, session)


@pytest.mark.parametrize("busy", [False, True])
def test_failed_wipe_quarantines_until_retry(engine, busy):
    driver = engine._driver
    with pytest.raises(RuntimeError, match="wipe failed"):
        with engine.episode(1, 4) as session:
            driver.failed_wipes.add(session.base)
            session._host_busy = busy
            snapshot = ct.string_at(session.host, session.host_size)
    with pytest.raises(RuntimeError, match="wipe failed"):
        engine.close()
    assert session._device_quarantined and not session._device_wiped
    assert any(ct.string_at(session.base, session.size))
    assert ct.string_at(session.host, session.host_size) == (snapshot if busy else bytes(session.host_size))
    assert driver.events == ([] if busy else ["zero host"] * 2)
    with pytest.raises(RuntimeError, match="CUDA engine is closed"):
        with engine.episode(1, 4):
            pytest.fail("accepted an episode during shutdown")
    driver.failed_wipes.clear()
    _check_retry(engine, session)


def test_shutdown_attempts_every_session(engine):
    driver = engine._driver
    with engine.episode(1, 4), engine.episode(1, 4):
        # Fail the first session in the engine's iteration order.
        failed, other = tuple(engine._episodes)
        driver.failed_wipes.add(failed.base)
        with pytest.raises(RuntimeError, match="wipe failed"):
            engine.close()
        assert other.closed
        assert driver.events == ["zero host", *_RELEASE]
        driver.failed_wipes.clear()
        _check_retry(engine, failed)


def test_shutdown_bind_failure_without_sessions(engine):
    driver = engine._driver
    driver.fail_bind = True
    with pytest.raises(RuntimeError, match="bind failed"):
        engine.close()
    assert engine._weights and not driver.events
    with pytest.raises(RuntimeError, match="CUDA engine is closed"):
        with engine.episode(1, 4):
            pytest.fail("accepted an episode during shutdown")
    driver.fail_bind = False
    engine.close()
    engine.close()
    assert not engine._weights and driver.events == ["release resources"]


@pytest.mark.parametrize("failure", ["bind", "wipe"])
def test_cuda_error_preserved_if_host_zero_also_fails(engine, monkeypatch, failure):
    driver = engine._driver
    with monkeypatch.context() as faults:
        with pytest.raises(RuntimeError, match=f"{failure} failed") as caught:
            with engine.episode(1, 4) as session:
                session.owner.callback(driver.events.append, "destroy graph")
                if failure == "bind":
                    driver.fail_bind = True
                else:
                    driver.failed_wipes.add(session.base)
                faults.setattr(ct, "memset", Mock(side_effect=OSError("host zero failed")))
    assert isinstance(caught.value.__cause__, OSError)
    assert session in engine._episodes and not session._host_wiped and not driver.events
    driver.fail_bind = False
    driver.failed_wipes.clear()
    engine.close()
    assert driver.events == ["wipe device", "destroy graph", "zero host",
                             "free host", "free device", "release resources"]


def test_failed_graph_cleanup_wipes_before_retry(engine):
    driver = engine._driver
    with pytest.raises(RuntimeError, match="graph failed"):
        with engine.episode(1, 4) as session:
            session.owner.callback(Mock(side_effect=RuntimeError("graph failed")))
    assert driver.events == ["wipe device", "zero host"]
    assert not any(ct.string_at(session.host, session.host_size))
    assert session._device_wiped and session in engine._episodes
    engine.close()
    assert driver.events == ["wipe device", "zero host", "zero host",
                             "free host", "free device", "release resources"]


def test_host_free_error_still_frees_wiped_device(engine):
    driver = engine._driver
    with engine.episode(1, 4) as session:
        session._host_stack.callback(Mock(side_effect=RuntimeError("host free failed")))
        with pytest.raises(RuntimeError, match="host free failed"):
            engine.close()
        assert session.closed and not engine._episodes
        assert engine._weights and driver.events == _RELEASE
    engine.close()
    assert driver.events == _RELEASE + ["release resources"]


def test_init_failure_unwinds_both_allocations(engine, monkeypatch):
    driver = engine._driver
    pinned = driver.pinned

    def fail_after_alloc(size, owner):
        pinned(size, owner)
        raise RuntimeError("pinned allocation failed")

    monkeypatch.setattr(driver, "pinned", fail_after_alloc)
    with pytest.raises(RuntimeError, match="pinned allocation failed"):
        with engine.episode(1, 4):
            pytest.fail("expected initialization to fail")
    assert driver.events == ["free host", "free device"] and not engine._episodes
    engine.close()


def _llama_shape(**config):
    checks = Mock()
    checks.config.return_value = dict(model_type="llama", **config)
    return hip._checkpoint_shape(Path("Llama-3-8B"), 128, checks)


@pytest.mark.parametrize("config", [
    {},
    dict(rope_theta=None, rope_parameters=None, rope_scaling=None),
    dict(rope_parameters={"rope_type": "default", "rope_theta": 500000.0}),
    dict(rope_theta=500000, rope_parameters={"type": "base", "rope_theta": 500000.0}),
    dict(rope_parameters={"rope_type": "base"}, rope_scaling={}),
])
def test_llama_theta(config):
    assert _llama_shape(**config).theta == 500000


@pytest.mark.parametrize("config", [
    dict(rope_parameters={"rope_type": "default", "rope_theta": 10000.0}),
    dict(rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0}),
    dict(rope_parameters={"type": "linear"}),
    dict(rope_parameters={"rope_type": "default", "type": "linear"}),
    dict(rope_parameters=[]), dict(rope_scaling=False),
    dict(rope_parameters="base"), dict(rope_scaling=[1]),
    dict(rope_scaling={"rope_theta": 500000.0}),
    dict(use_sliding_window=True),
])
def test_unsupported_llama_rope(config):
    with pytest.raises(ValueError):
        _llama_shape(**config)


@pytest.mark.parametrize("key", [None, "rope_parameters", "rope_scaling"])
@pytest.mark.parametrize("value", [0.0, -1, True, "500000", float("inf"), float("nan")])
def test_invalid_theta_at_each_location(key, value):
    config = {"rope_theta": value}
    with pytest.raises(ValueError, match="Invalid rope_theta"):
        _llama_shape(**({key: config} if key else config))


@pytest.mark.parametrize("config", [
    dict(rope_theta=500000, rope_parameters={"rope_theta": 10000}),
    dict(rope_theta=10000, rope_parameters={"rope_theta": 500000}),
    dict(rope_theta=500000, rope_scaling={"rope_theta": 10000}),
    dict(rope_parameters={"rope_theta": 500000}, rope_scaling={"rope_theta": 10000}),
    dict(rope_theta=500000, rope_parameters={"rope_theta": 500000}, rope_scaling={"rope_theta": 10000}),
])
def test_conflicting_theta(config):
    with pytest.raises(ValueError, match="Conflicting rope_theta"):
        _llama_shape(**config)


def _metaspace(prepend="always"):
    words = ["<bos>", "<eos>", "▁Hello", "▁a", "▁b", "▁", "b"]
    return Tokenizer({
        "model": {"type": "BPE", "vocab": {word: i for i, word in enumerate(words)}},
        "decoder": {"type": "Metaspace", "prepend_scheme": prepend},
    })


def _generate(tok, prompt, pieces, stops=()):
    engine = LogitsEngine(tok, "tiny", backend="test", quant="none", max_model_len=16)

    def step(prompt_ids, cancel):
        assert prompt_ids == (prompt or [tok.bos_token_id])
        for piece in pieces:
            yield tok.vocab[piece]

    engine.step_greedy_token = step
    request = GenerationRequest(prompt, len(pieces), temperature=0, stop_strings=stops)
    return list(engine.generate(request))


@pytest.mark.parametrize("prompt", [[], [0], [1], [0, 1]])
def test_empty_or_special_prompt_strips_metaspace_prefix(prompt):
    tok = _metaspace()
    decoder = StreamDecoder(tok, prompt_ids=prompt)
    assert decoder._first and decoder.push(tok.vocab["▁Hello"]) == "Hello"
    event, = _generate(tok, prompt, ["▁Hello"])
    assert event.text_delta == "Hello"
    assert event.prompt_tokens == max(1, len(prompt))


def test_visible_special_prompt_counts_as_continuation():
    tok = _metaspace()
    decoder = StreamDecoder(tok, skip_special_tokens=False, prompt_ids=[tok.bos_token_id])
    assert not decoder._first and decoder.push(tok.vocab["▁Hello"]) == " Hello"


@pytest.mark.parametrize("pieces", [["▁b"], ["▁", "b"]])
def test_metaspace_stop_at_prompt_boundary(pieces):
    tok = _metaspace()
    prompt = [tok.bos_token_id, tok.vocab["▁a"]]
    events = _generate(tok, prompt, pieces)
    assert "".join(event.text_delta for event in events) == " b"
    events = _generate(tok, prompt, [*pieces, "▁Hello"], stops=[" b"])
    assert [event.text_delta for event in events] == [""] * len(pieces)
    assert events[-1].finish_reason == "stop"


@pytest.mark.parametrize("prompt,piece,expected", [
    ([], "world", "world"), ([0], "world", "world"),
    ([1], "world", " world"), ([0, 1], "##ing", "ing"),
    *(([1], mark, mark) for mark in ".,!?;:"),
])
def test_wordpiece_continuation(prompt, piece, expected):
    words = ["<bos>", "hello", "world", "##ing", *".,!?;:"]
    tok = Tokenizer({"model": {"type": "WordPiece", "vocab": {w: i for i, w in enumerate(words)}}})
    event, = _generate(tok, prompt, [piece])
    assert event.text_delta == expected


@pytest.mark.parametrize("visible", [False, True])
def test_no_prefix_metaspace_and_bytelevel_unchanged(visible):
    tok = _metaspace("never")
    prompt = [tok.vocab["▁a"]] if visible else []
    event, = _generate(tok, prompt, ["▁b"])
    assert event.text_delta == " b"

    byte = EchoTokenizer()
    decoder = StreamDecoder(byte, prompt_ids=byte.encode("a") if visible else [])
    assert "".join(decoder.push(i) for i in byte.encode("b 🚀")) + decoder.flush() == "b 🚀"
