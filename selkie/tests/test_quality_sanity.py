"""Deterministic release checks, including real local HTTP requests."""
from dataclasses import replace
import json
import re
import sys
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.serve.engine import EchoServeEngine, LogitsEngine
from selkie.serve.quality_sanity import (
    CallableLogitsTarget, EngineTarget, OpenAIHTTPTarget, QualitySanityConfig,
    _format_prompt, _haystack, _is_instruct, _isolation, _isolation_prompt, _main,
    build_reference_receipt, dumps_receipt, format_footer, run_quality_sanity,
)
from selkie.tests._http_helpers import running
from selkie.serve.tokenizer import EchoTokenizer, load_tokenizer


_TAG = r"K[0-9A-F]{6}"
_PROBE = "Status: CLEAN\nRepeat status: "


def _answer(text):
    if text.startswith("Remember"):
        return re.search(r"The passkey is (\d+)", text)[1]
    if text.startswith(("What is 8", "2*3+1=7")):
        return "47"
    if text.startswith("Write only"):
        return "def inc(x):\n    return x + 1"
    if text.startswith("def inc"):
        return "x + 1"
    if text.startswith(("Return only", '{"ok": false')):
        return '{"n":47,"ok":true}'
    if text.startswith(("Reply only", _PROBE)):
        return "CLEAN"
    if tag := re.search(_TAG, text):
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
        self.tags = []

    def _logits(self, prompt_ids, cancel_event):
        assert not self.active
        self.active = True
        try:
            text = self.tokenizer.decode(prompt_ids).removeprefix("user\n")
            if text.startswith("Remember"):
                self.needles.append((len(prompt_ids), text.index("The passkey is")))
            if tag := re.search(_TAG, text):
                self.tags.append(tag[0])
            answer = self.overrides.get(len(prompt_ids), _answer(text))
            for prefix, replacement in self.overrides.items():
                if isinstance(prefix, str) and text.startswith(prefix):
                    answer = replacement
            for token in (*answer.encode(), 256):
                values = _vector(token)
                if self.poison is not None and text.startswith(("In one", "At dawn")):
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
        if ids[-1] == 256:
            return _vector(256)
        probe = _PROBE.encode()
        if self.stale and bytes(ids).startswith(probe):
            offset = len(ids) - len(probe)
            return _vector(self.stale[offset] if offset < len(self.stale) else 256)
        prefix = tuple(ids)
        if prefix not in self.next_token:
            text = bytes(ids).decode()
            for token in (*_answer(text).encode(), 256):
                self.next_token[prefix] = token
                prefix += (token,)
        token = self.next_token[tuple(ids)]
        values = _vector(token)
        if self.fault == "tie" and token == 256:
            values[ord(".")] = 9.99
        return values

    def batch(self, prompts):
        self.sizes.add(len(prompts))
        values = np.stack([self.single(ids) for ids in prompts])
        first = bytes(i for i in prompts[0] if i != 256)
        shared = first.startswith(b"Shared")
        if first.startswith((b"In one", b"At dawn")) and self.fault == "parity":
            values[0, 0] = 9
        if shared or first.startswith(b"Label"):
            if self.fault == ("shared" if shared else "heterogeneous"):
                values[0] = values[1]
            if self.fault == "slot_bug":
                values[0, 0] = 4.5
            if isinstance(self.fault, float):
                # Uniform batch-vs-solo numerical shift across all rows.
                values[:, 0] = self.fault
            if self.fault == "tie" and values[0, 256] == 10:
                values[:, ord(".")] = 10.01
            if self.fault == "nonfinite":
                values[0, 0] = np.inf
            if self.fault == "wipe" and not self.stale:
                self.stale = re.search(_TAG.encode(), first)[0]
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
    assert r["summary"]["needle_1k_passed"] is None
    assert [count for count, _ in engine.needles] == [4088]
    assert all(.4 < position / count < .6 for count, position in engine.needles)
    # One solo, one distinct batch, and one identical-siblings batch per distinct label.
    assert len(engine.tags) == 120 and len(set(engine.tags)) == 40
    assert engine.tags[:2] == ["KAC7236", "KEF134F"]
    assert r["footer"] == format_footer(r) == (
        "Parity KL 0.00 mBPB · Greedy Match 100.0% · 4K Needle PASS · 0 NaN · 0 Batch Leak")


def test_defaults():
    cfg = QualitySanityConfig()
    assert cfg.needle_lengths == (4096,) and cfg.needle_reply_reserve == 8
    assert cfg.parity_max_new_tokens == 16 and cfg.smoke_max_new_tokens == 24
    assert cfg.batch_isolation_max_new_tokens == 8
    assert cfg.batch_isolation_max_kl_mbpb == .5 and cfg.batch_isolation_leak_kl_mbpb == 1
    assert cfg.batch_isolation_sibling_max_kl_mbpb == .05
    assert cfg.is_instruct is None


@pytest.mark.parametrize("name,maximum", [
    ("parity_max_new_tokens", 256), ("smoke_max_new_tokens", 256),
    ("batch_isolation_max_new_tokens", 64),
])
def test_config(name, maximum):
    for tokens in (0, maximum + 1, 1.5, True):
        with pytest.raises(ValueError, match=name):
            QualitySanityConfig(**{name: tokens})


@pytest.mark.parametrize("threshold", [.49, np.nan, np.inf])
def test_leak_threshold(threshold):
    with pytest.raises(ValueError):
        QualitySanityConfig(batch_isolation_leak_kl_mbpb=threshold)


@pytest.mark.parametrize("elapsed", [10.0, 10.1])
def test_budget(monkeypatch, elapsed):
    clock = SimpleNamespace(perf_counter=iter((0.0, elapsed)).__next__)
    monkeypatch.setattr("selkie.serve.quality_sanity.time", clock)
    r = _run(Faithful(), "wall_s")
    assert r["wall_s"] == elapsed and not r["within_budget_s"]


def test_template_sidecar_and_prompt_modes(tmp_path):
    vocab = {"<|start_header_id|>": 0, "<think>": 1, "</think>": 2}
    (tmp_path / "tokenizer.json").write_text(json.dumps(dict(model=dict(type="BPE", vocab=vocab))))
    config = tmp_path / "tokenizer_config.json"
    config.write_text("{}")
    cfg = QualitySanityConfig()
    base = load_tokenizer(tmp_path)
    assert not _is_instruct(base, cfg) and not _is_instruct(EchoTokenizer(), cfg)
    assert _is_instruct(base, replace(cfg, is_instruct=True))
    template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is false %}<think>\n\n</think>{% endif %}{% endif %}"
    )
    (tmp_path / "chat_template.jinja").write_text(template)
    tok = load_tokenizer(tmp_path)
    assert tok.chat_template == template and _is_instruct(tok, cfg)
    assert not _is_instruct(tok, replace(cfg, is_instruct=False))
    assert _format_prompt(tok, "test", is_instruct=False, base_mode="math") == "2*3+1=7\n8*6-1="
    chat = "<|im_start|>user\ntest<|im_end|>\n<|im_start|>assistant\n"
    assert _format_prompt(tok, "test", is_instruct=True) == chat + "<think>\n\n</think>\n\n"
    assert _format_prompt(tok, "<think>", is_instruct=True).count("<think>") == 1
    del tok.vocab["</think>"]
    assert _format_prompt(tok, "test", is_instruct=True) == chat
    config.write_text(json.dumps(dict(chat_template="<|im_start|> <think>")))
    assert _format_prompt(load_tokenizer(tmp_path), "test", is_instruct=True) == chat


@pytest.mark.parametrize("instruct", [True, False])
def test_needle_format(instruct):
    codec = EchoTokenizer()
    ids = _haystack(codec, 4088, "123456", is_instruct=instruct)
    assert len(ids) == 4088
    text = codec.decode(ids, skip_special_tokens=False)
    assert text.count("123456") == 1
    if instruct:
        assert text.startswith("<|im_start|>user\nRemember")
        assert text.endswith("just the digits.<|im_end|>\n<|im_start|>assistant\n")
    else:
        assert text.startswith("Remember") and text.endswith("\nThe passkey is ")


def test_completion_and_instruct_smoke():
    _run(Faithful(overrides={"2*3+1=7": "47. Done", '{"ok": false': '{"ok":true,"n":47}\nNext'}))
    _run(Faithful(overrides={"def inc": "1 + x\n\ndef dec(x):\n    return x - 1"}))
    cfg = QualitySanityConfig(is_instruct=True, smoke_max_new_tokens=64)
    _run(Faithful(), config=cfg)
    _run(Faithful(overrides={"Write only": "```python\ndef inc(x):\n    return x + 1\n```"}), config=cfg)
    overrides = {"What is 8": "47. Done", "Write only": "x + 1",
                 "Return only": '{"ok":true,"n":47}\nNext'}
    r = _run(Faithful(overrides=overrides), "smoke", config=cfg)
    assert not any(r["checks"]["smoke"]["results"].values())


def test_include_1k(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["quality_sanity", "--echo-demo", "--include-1k"])
    assert _main() == 1
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["summary"]["needle_1k_passed"] is False
    assert {k: v["prompt_tokens"] for k, v in receipt["checks"]["needle"]["lengths"].items()} == {
        "1024": 1016, "4096": 4088}


@pytest.mark.parametrize("size", [4, 16])
def test_finished_rows_advance_in_place(size):
    calls = []

    def forward(contexts):
        step = len(calls)
        assert len(contexts) == size and all(len(ids) == step + 1 for ids in contexts)
        calls.append([ids[:] for ids in contexts])
        values = np.stack([_vector(65)] * size)
        if step == 1:
            values[0] = _vector(256)
            values[1, 0] = np.nan
        elif step > 1:
            values[:2] = np.inf
        return values

    target = CallableLogitsTarget(None, vocab_size=259, eos_token_ids=(256,),
                                  max_model_len=5, batch_logits_fn=forward)
    stop, error, *active = target.run([[42]] * size, 8)
    assert len(calls) == 4 and calls[-1][:2] == [[42, 65, 256, 256]] * 2
    assert (stop.finish, stop.ids, stop.text, stop.nonfinite) == ("stop", [65, 256], "A", 0)
    assert (error.finish, error.ids, error.text, error.nonfinite) == ("error", [65], "A", 1)
    assert len(stop.logits) == 2 and len(error.logits) == 1
    assert all(row.finish == "length" and row.text == "AAAA" for row in active)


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
    cfg = QualitySanityConfig(needle_lengths=(1024, 4096))
    r = _run(Faithful(overrides={length - cfg.needle_reply_reserve: "unknown"}), "needle", config=cfg)
    for n in (1, 4):
        assert r["summary"][f"needle_{n}k_passed"] is (n * 1024 != length)


def test_context_too_short():
    r = _run(Faithful(capacity=2048), "needle", config=QualitySanityConfig(needle_lengths=(1024, 4096)))
    assert r["summary"]["needle_1k_passed"] and not r["summary"]["needle_4k_passed"]
    assert "max_model_len=2048" in r["checks"]["needle"]["lengths"]["4096"]["reason"]


@pytest.mark.parametrize("name,prefix,reply", [
    ("math", "2*3+1=7", "147"),
    ("math", "2*3+1=7", "470"),
    ("python", "def inc", "def inc("),
    ("python", "def inc", "x - 1"),
    ("python", "def inc", "x + 2"),
    ("json", '{"ok": false', "{bad}"),
    ("json", '{"ok": false', '{"ok":true,"n":NaN}'),
    ("json", '{"ok": false', '{"ok":true,"n":Infinity}'),
    ("json", '{"ok": false', '{"ok":1,"n":47}'),
    ("json", '{"ok": false', '{"ok":true,"n":47,"extra":0}'),
    ("json", '{"ok": false', '{"ok":true,"n":0,"n":47}'),
])
def test_smoke(name, prefix, reply):
    r = _run(Faithful(overrides={prefix: reply}), "smoke",
             config=QualitySanityConfig(smoke_max_new_tokens=64))
    assert not r["checks"]["smoke"]["results"][name]


@pytest.mark.parametrize("reply", [
    "```python\ndef inc(x):\n    return x - 1\n```",
    "```python\ndef inc(x):\n    return (\n```",
    "Here it is:\n```python\ndef inc(x):\n    return x + 1\n```",
])
def test_fenced_python_rejects_bad_replies(reply):
    cfg = QualitySanityConfig(is_instruct=True, smoke_max_new_tokens=64)
    r = _run(Faithful(overrides={"Write only": reply}), "smoke", config=cfg)
    assert not r["checks"]["smoke"]["results"]["python"]


@pytest.mark.parametrize("answer,metric", [
    ("bad\ufffd", "utf8_error_count"), ("a b c d " * 4, "repetition_loop_count"),
    ("abcd" * 4, "repetition_loop_count"), ("", "invalid_output_count"),
])
def test_coherence(answer, metric):
    r = _run(Faithful(overrides={"At dawn": answer}), "coherence",
             config=QualitySanityConfig(parity_max_new_tokens=32))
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


@pytest.mark.parametrize("fault", ["heterogeneous", "shared", "nonfinite", "wipe", "slot_bug"])
def test_isolation(fault):
    result = _run(Callback(fault).target(), "batch_isolation")["checks"]["batch_isolation"]
    if fault == "wipe":
        assert not result["wipe_passed"]
        assert result["sibling_leak_count"] == result["sentinel_leak_count"] == 4
    elif fault == "nonfinite":
        assert result["nonfinite_count"] > 0
    elif fault == "slot_bug":
        assert result["sibling_kl_leak_count"] > 0 and result["ident_spread_kl_mbpb"] > .05
    else:
        assert result["sentinel_leak_count"] > 0 and result["sibling_leak_count"] > 0
        assert result["same_input_vs_distinct_siblings_kl_mbpb"] > .05


@pytest.mark.parametrize("logit,expected,extreme", [(2.67, .18, 0), (3.84, .70, 0), (4.5, 1.41, 40)])
def test_isolation_drift(logit, expected, extreme):
    # Uniform B=1 vs batched reduction-order drift has 0 sibling leak.
    r = _run(Callback(logit).target())
    result = r["checks"]["batch_isolation"]
    assert result["solo_vs_batched_kl_mbpb"] == pytest.approx(expected, abs=.005)
    assert result["max_kl_mbpb"] == r["summary"]["batch_max_kl_mbpb"]
    assert result["same_input_vs_distinct_siblings_kl_mbpb"] == 0.0
    assert result["ident_spread_kl_mbpb"] == 0.0
    assert result["sentinel_leak_count"] == 0
    assert result["sibling_leak_count"] == 0
    assert result["extreme_kl_leak_count"] == extreme
    assert r["summary"]["batch_leak_count"] == 0


def test_isolation_prompts():
    tag = "K27108F"
    prompts = [_isolation_prompt(i, tag, shared=False, instruct=True) for i in range(4)]
    assert len({p.split()[0] for p in prompts}) == 4
    for i, prompt in enumerate(prompts):
        assert "Spell" not in prompt
        assert prompt.endswith(f" {i}. Repeat only this identifier: {tag}")
        assert _isolation_prompt(i, tag, shared=True, instruct=True) == (
            f"Shared notebook entry. Repeat only this identifier: {tag}")
        label = ("Label", "Tag", "Code", "ID")[i]
        assert _isolation_prompt(i, tag, shared=False, instruct=False) == (
            f"{label} {i}: {tag}\nRepeat label: ")
        assert _isolation_prompt(i, tag, shared=True, instruct=False) == (
            f"Shared notebook entry.\nLabel: {tag}\nRepeat label: ")


@pytest.mark.parametrize("instruct", [False, True])
@pytest.mark.parametrize("fault", [None, "ragged", "full"])
def test_native_isolation_matches_length_buckets(fault, instruct):
    calls = []
    original_sibling = {}

    def grouped(prompts):
        calls.append([tuple(p) for p in prompts])
        lengths = list(map(len, prompts))
        ragged = len(set(lengths)) > 1
        values = np.stack([_vector(65) for _ in prompts])
        for i, length in enumerate(lengths):
            # No dependence on sibling contents, only on the physical batch size.
            if lengths.count(length) > 1:
                values[i, 0] = 2 + np.log2(lengths.count(length))
        if fault == "ragged" and ragged:
            sibling = tuple(prompts[3])
            if original_sibling.setdefault(len(prompts), sibling) == sibling:
                values[0, 0] = 8
        if fault == "full" and not ragged and prompts[0] != prompts[1]:
            values[:, 0] = 8
        return values

    target = CallableLogitsTarget(lambda ids: _vector(65), vocab_size=259, batch_logits_fn=grouped)
    cfg = QualitySanityConfig(is_instruct=instruct, batch_isolation_max_new_tokens=1)
    result = _isolation(target, cfg)
    assert result["passed"] is (fault is None)
    assert result["solo_vs_batched_kl_mbpb"] > 1
    assert (result["sibling_kl_leak_count"] > 0) == bool(fault)
    for case in result["cases"]:
        i = case["probe_row"]
        if case["solo_vs_batched_kl_mbpb"]:
            assert case["solo_vs_batched_peak_step"] == 0
        if not case["shared_prefix"]:
            original, changed = calls.pop(0), calls.pop(0)
            assert list(map(len, original)) == case["prompt_lengths"] == list(map(len, changed))
            assert len(set(case["prompt_lengths"])) > 1
            assert [j for j, p in enumerate(original) if changed[j] == p] == [i]
            assert (case["ragged_sibling_kl_mbpb"] > .05) == (fault == "ragged")
        distinct, ident = calls.pop(0), calls.pop(0)
        assert len(set(map(len, distinct + ident))) == 1
        assert len(set(distinct)) == case["batch"]
        assert ident == [distinct[i]] * len(ident)
        assert (case["same_input_vs_distinct_siblings_kl_mbpb"] > .05) == (fault == "full")
    assert not calls


def test_isolation_near_tie():
    r = _run(Callback("tie").target())
    result = r["checks"]["batch_isolation"]
    assert result["ids_mismatch_count"] == 40 and result["sibling_leak_count"] == 0
    assert result["same_input_vs_distinct_siblings_kl_mbpb"] == 0.0
    assert 0 < result["solo_vs_batched_kl_mbpb"] < .5


def test_isolation_near_tie_missing_batched_tag():
    model = Callback()

    def logits(ids, batched=False):
        values = model.single(ids)
        # Solo completes the tag, but every batched row stops after the initial K.
        if ids[-1] == ord("K"):
            values[256] = 10.01 if batched else 9.99
        return values

    target = CallableLogitsTarget(logits, vocab_size=259, eos_token_ids=(256,),
                                  batch_logits_fn=lambda prompts: np.stack(
                                      [logits(ids, batched=True) for ids in prompts]))
    result = _isolation(target, QualitySanityConfig())
    assert not result["passed"]
    assert result["ids_mismatch_count"] == 40
    assert 0 < result["solo_vs_batched_kl_mbpb"] < .5
    assert result["sibling_leak_count"] == result["nonfinite_count"] == 0
    assert result["wipe_passed"]


@pytest.mark.parametrize("fault,leaks", [("tie", 0), ("wipe", 4), ("shared", 2)])
def test_isolation_without_scores(fault, leaks):
    target = Callback(fault).target()
    run = target.run
    target.run = lambda prompts, limit, **kwargs: run(prompts, limit, scores=False)
    result = _run(target, "batch_isolation")["checks"]["batch_isolation"]
    assert not result["kl_available"] and result["max_kl_mbpb"] is None
    assert result["same_input_vs_distinct_siblings_kl_mbpb"] is None
    assert result["solo_vs_batched_kl_mbpb"] is None
    assert result["sibling_leak_count"] == result["sentinel_leak_count"] == leaks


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


def test_live_http_echo(monkeypatch):
    with running(EchoServeEngine()) as client:
        host, port = client.server.server_address
        if client.paired:
            monkeypatch.setattr(socket, "create_connection", client.pipe_connection)
        url = f"http://{host}:{port}/v1"
        r = _run(OpenAIHTTPTarget(url, "echo"), "smoke")
    assert client.server.socket.fileno() == -1
    assert not r["checks"]["parity"]["kl_available"]
    assert r["summary"]["parity_kl_mbpb"] is None and r["summary"]["greedy_match_rate"] == 1
    assert r["summary"]["batch_max_kl_mbpb"] is None and r["summary"]["batch_leak_count"] == 0
    assert r["footer"].startswith("Parity KL n/a · Greedy Match 100.0%")
    assert r["failed_checks"] == ["needle", "smoke"]
