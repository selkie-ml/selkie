"""Deterministic release checks, including real local HTTP requests."""
from dataclasses import replace
import json
import re
import threading

import numpy as np
import pytest

from selkie.serve.engine import EchoServeEngine, LogitsEngine
from selkie.serve.quality_sanity import (
    CallableLogitsTarget, EngineTarget, OpenAIHTTPTarget, QualitySanityConfig,
    build_reference_receipt, dumps_receipt, format_footer, run_quality_sanity,
)
from selkie.serve.server import create_server
from selkie.serve.tokenizer import EchoTokenizer


def _answer(text):
    if text.startswith("Remember"):
        return re.search(r"The passkey is (\d+)", text)[1]
    if text.startswith("What is 8"):
        return "47"
    if text.startswith("Write only"):
        return "def inc(x):\n    return x + 1"
    if text.startswith("Return only"):
        return '{"n":47,"ok":true}'
    if text.startswith("Reply only"):
        return "CLEAN"
    if tag := re.search(r"Z\d+R\d+", text):
        return tag[0]
    return "A plausible reply."


def _vector(token):
    values = np.zeros(259)
    values[token] = 10
    return values


class Faithful(LogitsEngine):
    def __init__(self, *, capacity=4096, overrides=None, poison=None):
        super().__init__(EchoTokenizer(), "fixture", backend="test", quant="test",
                         max_model_len=capacity)
        self.overrides = overrides or {}
        self.poison = poison
        self.active = False
        self.needles = []

    def _logits(self, prompt_ids, cancel_event):
        assert not self.active
        self.active = True
        try:
            text = self.tokenizer.decode(prompt_ids)
            if text.startswith("Remember"):
                self.needles.append((len(prompt_ids), text.index("The passkey is")))
            answer = self.overrides.get(len(prompt_ids), _answer(text))
            for prefix, replacement in self.overrides.items():
                if isinstance(prefix, str) and text.startswith(prefix):
                    answer = replacement
            for token in (*answer.encode(), 256):
                values = _vector(token)
                if self.poison is not None and text.startswith("In one"):
                    values[0] = self.poison
                yield values
        finally:
            self.active = False


class Callback:
    """Cache next-token decisions for each prompt and its greedy prefixes."""
    def __init__(self, fault=None):
        self.next_token = {}
        self.fault = fault
        self.sizes = set()
        self.resets = 0
        self.stale = b""

    def single(self, ids):
        probe = b"Reply only with CLEAN."
        if self.stale and bytes(ids).startswith(probe):
            offset = len(ids) - len(probe)
            return _vector(self.stale[offset] if offset < len(self.stale) else 256)
        prefix = tuple(ids)
        if prefix not in self.next_token:
            text = bytes(ids).decode()
            for token in (*_answer(text).encode(), 256):
                self.next_token[prefix] = token
                prefix += (token,)
        return _vector(self.next_token[tuple(ids)])

    def batch(self, prompts):
        self.sizes.add(len(prompts))
        values = np.stack([self.single(ids) for ids in prompts])
        first = bytes(prompts[0])
        shared = first.startswith(b"Shared")
        if first.startswith(b"In one") and self.fault == "parity":
            values[0, 0] = 9
        if shared or first.startswith(b"Quote"):
            if self.fault == ("shared" if shared else "heterogeneous"):
                values[0] = values[1]
            if self.fault == "drift":
                values[0, 0] = 4
            if self.fault == "nonfinite":
                values[0, 0] = np.inf
            if self.fault == "wipe":
                self.stale = re.search(rb"Z\d{2}R\d{3}", first)[0]
        return values

    def reset(self):
        self.resets += 1

    def target(self):
        return CallableLogitsTarget(self.single, vocab_size=259, eos_token_ids=(256,),
                                    batch_logits_fn=self.batch, reset_fn=self.reset)


def _run(target, failure=None, **kwargs):
    receipt = run_quality_sanity(target, **kwargs)
    assert json.loads(json.dumps(receipt, allow_nan=False)) == json.loads(dumps_receipt(receipt))
    assert receipt["release_gate_passed"] is (failure is None), receipt["checks"]
    if failure:
        assert failure in receipt["failed_checks"], receipt["checks"]
    return receipt


def test_clean_release():
    engine = Faithful()
    r = _run(engine)
    assert not engine.active
    assert r["schema"] == "selkie.quality_sanity.v1"
    assert (r["model"], r["backend"], r["quant"], r["max_model_len"]) == (
        "fixture", "test", "test", 4096)
    assert r["wall_s"] < r["max_wall_s"] == 10.0 and r["within_budget_s"]
    assert r["failed_checks"] == []
    assert set(r["checks"]) == {"parity", "needle", "smoke", "coherence", "batch_isolation"}
    assert r["checks"]["parity"]["reference_present"] is False
    assert r["checks"]["parity"]["batches"] == [1, 4]
    assert r["checks"]["parity"]["batch_mode"] == "sequential"
    assert [count for count, _ in engine.needles] == [992, 4064]
    assert all(.4 < position / count < .6 for count, position in engine.needles)
    assert r["footer"] == format_footer(r) == (
        "Parity KL 0.00 mBPB · Greedy Match 100.0% · 4K Needle PASS · 0 NaN · 0 Batch Leak")


@pytest.mark.parametrize("tokens", [0, 257, 1.5])
def test_config(tokens):
    with pytest.raises(ValueError, match="parity_max_new_tokens"):
        QualitySanityConfig(parity_max_new_tokens=tokens)


def test_budget():
    r = _run(Faithful(), "wall_s", config=QualitySanityConfig(max_wall_s=0))
    assert not r["within_budget_s"]


def test_callback_and_engine_native_batches():
    model = Callback()
    for target in (model.target(), EngineTarget(Faithful(), batch_logits_fn=model.batch,
                                                reset_fn=model.reset)):
        r = _run(target)
        assert model.sizes == {4, 16}
        isolation = r["checks"]["batch_isolation"]
        assert isolation["wipe_passed"] and isolation["max_kl_mbpb"] == 0
        assert {(c["batch"], c["shared_prefix"]) for c in isolation["cases"]} == {
            (4, False), (4, True), (16, False), (16, True)}
    assert model.resets == 8


def test_reference_parity():
    ref = json.loads(dumps_receipt(build_reference_receipt(Faithful())))
    assert _run(Faithful(), reference=ref)["checks"]["parity"]["reference_present"]
    ref["quant"] = "different"
    assert "quant" in _run(Faithful(), "parity", reference=ref)["checks"]["parity"]["reason"]
    ref["quant"] = "test"
    row = ref["batches"]["4"]["prose"]
    row["logits"][0][0] = 15
    result = _run(Faithful(), "parity", reference=ref)["checks"]["parity"]
    assert result["kl_mbpb"] > 5 and result["top1_agreement"] == 1
    row["logits"][0][0] = 0
    row["token_ids"] = [0] * len(row["token_ids"])
    result = _run(Faithful(), "parity", reference=ref)["checks"]["parity"]
    assert result["kl_mbpb"] == 0 and result["top1_agreement"] < .90


def test_self_parity_drift():
    r = _run(Callback("parity").target(), "parity")
    assert r["summary"]["parity_kl_mbpb"] > 5


def test_poisoned_reference():
    ref = build_reference_receipt(Faithful())
    ref["batches"]["1"]["math"]["logits"][0][0] = np.nan
    r = _run(Faithful(), "parity", reference=ref)
    assert r["summary"]["nonfinite_count"] == 1
    assert r["summary"]["parity_kl_mbpb"] is None


@pytest.mark.parametrize("poison", [np.nan, np.inf, -np.inf])
def test_nonfinite(poison):
    model = Faithful(poison=poison)
    r = _run(model, "parity")
    assert not model.active
    assert r["summary"]["nonfinite_count"] == r["checks"]["parity"]["nonfinite_count"] == 2


@pytest.mark.parametrize("length", [1024, 4096])
def test_needle_miss(length):
    r = _run(Faithful(overrides={length - 32: "unknown"}), "needle")
    for n in (1, 4):
        assert r["summary"][f"needle_{n}k_passed"] is (n * 1024 != length)


def test_context_too_short():
    r = _run(Faithful(capacity=2048), "needle")
    assert r["summary"]["needle_1k_passed"] and not r["summary"]["needle_4k_passed"]
    assert "max_model_len=2048" in r["checks"]["needle"]["lengths"]["4096"]["reason"]


@pytest.mark.parametrize("name,prefix,reply", [
    ("math", "What is 8", "147"),
    ("python", "Write only", "def inc("),
    ("python", "Write only", "def inc(x): return x - 1"),
    ("json", "Return only", "{bad}"),
    ("json", "Return only", '{"ok":true,"n":NaN}'),
    ("json", "Return only", '{"ok":true,"n":Infinity}'),
    ("json", "Return only", '{"ok":1,"n":47}'),
    ("json", "Return only", '{"ok":true,"n":47,"extra":0}'),
    ("json", "Return only", '{"ok":true,"n":0,"n":47}'),
])
def test_smoke(name, prefix, reply):
    r = _run(Faithful(overrides={prefix: reply}), "smoke")
    assert not r["checks"]["smoke"]["results"][name]


@pytest.mark.parametrize("answer,metric", [
    ("bad\ufffd", "utf8_error_count"), ("a b c d " * 4, "repetition_loop_count"),
    ("abcd" * 4, "repetition_loop_count"), ("", "invalid_output_count"),
])
def test_coherence(answer, metric):
    r = _run(Faithful(overrides={"In one": answer}), "coherence")
    assert r["checks"]["coherence"][metric] > 0


def test_text_only_serve_engine():
    class TextEngine:
        engine = Faithful()
        info = engine.info
        tokenizer = engine.tokenizer
        reason = "stop"

        def generate(self, request):
            for event in self.engine.generate(request):
                yield replace(event, finish_reason=self.reason) if event.finish_reason else event

    engine = TextEngine()
    assert _run(engine)["summary"]["parity_kl_mbpb"] is None
    engine.reason = "error"
    _run(engine, "coherence")


@pytest.mark.parametrize("fault", ["heterogeneous", "shared", "nonfinite", "drift", "wipe"])
def test_isolation(fault):
    result = _run(Callback(fault).target(), "batch_isolation")["checks"]["batch_isolation"]
    if fault == "wipe":
        assert not result["wipe_passed"]
        assert result["sibling_leak_count"] == 4
    elif fault == "drift":
        assert .1 < result["max_kl_mbpb"] < 5
        _run(Callback(fault).target(), config=QualitySanityConfig(batch_isolation_max_kl_mbpb=5))
    elif fault == "nonfinite":
        assert result["nonfinite_count"] > 0
    else:
        assert result["sibling_leak_count"] > 0


def test_echo():
    r = _run(EchoServeEngine(), "smoke")
    assert r["summary"]["nonfinite_count"] == r["summary"]["batch_leak_count"] == 0
    assert not any(r["checks"]["smoke"]["results"].values())


@pytest.mark.parametrize("complete", [True, False])
def test_http_logprobs(complete):
    target = OpenAIHTTPTarget("http://localhost", "test")

    def post(body):
        text = _answer(body["prompt"])
        choice = dict(text=text, finish_reason="stop")
        if "logprobs" in body:
            top = [{"a": np.log(.8), "b": np.log(.2)} if complete else {"a": np.log(.8)}
                   for _ in text]
            choice["logprobs"] = dict(tokens=list(text), top_logprobs=top)
        return dict(choices=[choice], usage=dict(prompt_tokens=len(body["prompt"])))

    target._post = post
    r = _run(target)
    assert r["checks"]["parity"]["kl_available"] is complete
    assert r["summary"]["parity_kl_mbpb"] == (0.0 if complete else None)
    assert r["summary"]["batch_max_kl_mbpb"] == (0.0 if complete else None)


def test_live_http_echo():
    with create_server(EchoServeEngine(), host="127.0.0.1", port=0) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            r = _run(OpenAIHTTPTarget(url, "echo"), "smoke")
        finally:
            server.shutdown()
            thread.join(timeout=2)
    assert not thread.is_alive() and server.socket.fileno() == -1
    assert not r["checks"]["parity"]["kl_available"]
    assert r["summary"]["parity_kl_mbpb"] is None and r["summary"]["greedy_match_rate"] == 1
    assert r["summary"]["batch_max_kl_mbpb"] is None and r["summary"]["batch_leak_count"] == 0
    assert r["footer"].startswith("Parity KL n/a · Greedy Match 100.0%")
    assert r["failed_checks"] == ["needle", "smoke"]
