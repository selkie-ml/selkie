"""Small deterministic release probes for local and OpenAI-compatible decoders.

Run with `python3 -m selkie.serve.quality_sanity --echo-demo`. Echo is expected
to fail recall and smoke. A reference contains full parity traces and is stored
separately from the compact release receipt. Engines remain caller-owned.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from selkie.numcheck.oracle import BPB_PER_NAT, kl_metrics
from selkie.serve.engine import EchoServeEngine, EngineInfo, GenerationRequest, LogitsEngine
from selkie.serve.tokenizer import EchoTokenizer, load_tokenizer

SCHEMA = "selkie.quality_sanity.v1"


@dataclass(frozen=True)
class QualitySanityConfig:
    parity_max_kl_mbpb: float = 5.0
    parity_min_top1_agreement: float = 0.90
    parity_max_new_tokens: int = 16
    parity_batches: tuple[int, ...] = (1, 4)
    needle_lengths: tuple[int, ...] = (4096,)
    needle_reply_reserve: int = 8
    batch_isolation_max_kl_mbpb: float = 0.5
    batch_isolation_batches: tuple[int, ...] = (4, 16)
    repetition_ngram: int = 4
    repetition_max_repeats: int = 4
    max_wall_s: float = 10.0
    bytes_per_token: float | None = None
    is_instruct: bool | None = None
    smoke_max_new_tokens: int = 24
    batch_isolation_max_new_tokens: int = 8
    batch_isolation_leak_kl_mbpb: float = 1.0
    batch_isolation_sibling_max_kl_mbpb: float = 0.05
    parity_per_token: bool = False
    parity_strict_trace: bool = False

    def __post_init__(self):
        for name, maximum in (("parity_max_new_tokens", 256), ("smoke_max_new_tokens", 256),
                              ("batch_isolation_max_new_tokens", 64)):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f"{name} must be in [1, {maximum}]")
        if not 0 <= self.parity_min_top1_agreement <= 1:
            raise ValueError("invalid parity_min_top1_agreement")
        for limit in (self.parity_max_kl_mbpb, self.batch_isolation_max_kl_mbpb,
                      self.batch_isolation_leak_kl_mbpb,
                      self.batch_isolation_sibling_max_kl_mbpb, self.max_wall_s):
            if not math.isfinite(limit) or limit < 0:
                raise ValueError("thresholds must be finite and nonnegative")
        if self.batch_isolation_leak_kl_mbpb < self.batch_isolation_max_kl_mbpb:
            raise ValueError("batch_isolation_leak_kl_mbpb must be at least batch_isolation_max_kl_mbpb")
        for sizes in (self.parity_batches, self.batch_isolation_batches, self.needle_lengths):
            if not sizes or any(type(n) is not int or n < 1 for n in sizes):
                raise ValueError("expected positive batch sizes and needle lengths")
        if min(self.needle_reply_reserve, self.repetition_ngram, self.repetition_max_repeats) < 1:
            raise ValueError("reply reserve and repetition settings must be positive")
        if self.bytes_per_token is not None and not (
                math.isfinite(self.bytes_per_token) and self.bytes_per_token > 0):
            raise ValueError("bytes_per_token must be finite and positive")


@dataclass
class _Reply:
    text: str
    ids: list
    finish: str | None
    logits: np.ndarray | None = None
    nonfinite: int = 0
    prompt_tokens: int | None = None
    # HTTP top_logprobs use token strings instead of a fixed vocabulary order.
    labels: list | None = None

    @property
    def valid(self):
        return bool(self.text.strip()) and self.finish in ("stop", "length") and not self.nonfinite


def _bad(values):
    return int(values.size - np.count_nonzero(np.isfinite(values)))


class _LocalTarget:
    @property
    def batch_mode(self):
        return "native" if self.batch_logits_fn is not None else "sequential"

    def run(self, prompts, limit, *, scores=True):
        capacity = self.info.max_model_len - max(map(len, prompts))
        if capacity <= 0:
            raise ValueError(f"no reply space within max_model_len={self.info.max_model_len}")
        limit = min(limit, capacity)
        if len(prompts) > 1 and self.batch_logits_fn is not None:
            return self._decode(prompts, limit, self.batch_logits_fn, scores)
        return [self._one(ids, limit, scores) for ids in prompts]

    def _decode(self, prompts, limit, forward, scores):
        # Advance every context in lockstep, freezing finished replies and traces.
        rows = [_Reply("", [], None) for _ in prompts]
        traces = [[] for _ in prompts]
        contexts = [list(p) for p in prompts]
        eos = self.info.eos_token_ids
        for _ in range(limit):
            values = np.asarray(forward(contexts))
            if values.shape != (len(rows), self.info.vocab_size):
                raise ValueError(f"unexpected batch logits shape {values.shape}")
            for row, trace, context, vector in zip(rows, traces, contexts, values):
                if not row.finish:
                    row.nonfinite = _bad(vector)
                    if row.nonfinite:
                        row.finish = "error"
                if row.finish:
                    context.append(eos[0] if eos else context[-1])
                    continue
                if scores:
                    trace.append(vector.copy())
                token = int(vector.argmax())
                row.ids.append(token)
                context.append(token)
                if token in eos:
                    row.finish = "stop"
            if all(r.finish for r in rows):
                break
        for row, trace in zip(rows, traces):
            visible = row.ids[:-1] if row.finish == "stop" else row.ids
            row.text = self.tokenizer.decode(visible)
            row.finish = row.finish or "length"
            if trace:
                row.logits = np.stack(trace)
        return rows


class CallableLogitsTarget(_LocalTarget):
    """Adapt a next-token callback. The default codec uses UTF-8 byte IDs."""

    def __init__(self, logits_fn, *, vocab_size, eos_token_ids=(), tokenizer=None,
                 model_name="callable", backend="callable", quant="unknown",
                 max_model_len=8192, batch_logits_fn=None, reset_fn=None):
        self.info = EngineInfo(model_name, "", backend, quant, max_model_len,
                               vocab_size, tuple(eos_token_ids))
        self.tokenizer = tokenizer or EchoTokenizer()
        self.logits_fn = logits_fn
        self.batch_logits_fn = batch_logits_fn
        self.reset_fn = reset_fn

    def _one(self, ids, limit, scores):
        def forward(batch):
            return [self.logits_fn(batch[0])]

        return self._decode([ids], limit, forward, scores)[0]


class EngineTarget(_LocalTarget):
    """Compare raw logits independently of any optimized greedy generation path."""

    def __init__(self, engine, *, batch_logits_fn=None, reset_fn=None):
        self.engine = engine
        self.info = engine.info
        self.tokenizer = engine.tokenizer
        self.batch_logits_fn = batch_logits_fn
        self.reset_fn = reset_fn

    def _one(self, ids, limit, scores):
        request = GenerationRequest(ids, limit, temperature=0.0)
        row = _Reply("", [], None)
        raw = getattr(self.engine, "_logits", None)
        if scores and callable(raw) and getattr(raw, "__func__", None) is not LogitsEngine._logits:
            episode = raw(ids, threading.Event())

            def forward(batch):
                token = batch[0][-1] if len(batch[0]) > len(ids) else None
                return [np.asarray(episode.send(token))[:self.info.vocab_size]]

            try:
                scored, = self._decode([ids], limit, forward, scores)
            finally:
                episode.close()
            # The standard greedy path would run this same logits episode twice.
            standard = (getattr(self.engine.generate, "__func__", None) is LogitsEngine.generate
                        and not callable(getattr(self.engine, "step_greedy_token", None))
                        and not callable(getattr(self.engine, "_greedy_stream", None)))
            if scored.nonfinite or standard:
                return scored
            row.logits = scored.logits

        events = self.engine.generate(request)
        try:
            for event in events:
                row.text += event.text_delta
                if event.token_id is not None:
                    row.ids.append(int(event.token_id))
                if event.finish_reason is not None:
                    row.finish = event.finish_reason
                    break
        finally:
            if hasattr(events, "close"):
                events.close()
        if not row.ids:
            row.ids = self.tokenizer.encode(row.text, add_special_tokens=False)
        return row


class OpenAIHTTPTarget:
    """Use concurrent greedy completions. Supply the model codec for token sizing."""

    batch_mode = "concurrent"
    reset_fn = None

    def __init__(self, base_url, model, *, api_key=None, timeout_s=30.0, tokenizer=None):
        root = base_url.rstrip("/").removesuffix("/v1")
        self.url = root + "/v1/completions"
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.timeout = timeout_s
        self.tokenizer = tokenizer or EchoTokenizer()
        self.use_ids = tokenizer is not None
        self.info = EngineInfo(model, "", "http", "unknown", None, self.tokenizer.vocab_size, ())

    def run(self, prompts, limit, *, scores=True):
        def complete(ids):
            body = dict(model=self.info.model_name, max_tokens=limit, temperature=0,
                        prompt=ids if self.use_ids else self.tokenizer.decode(ids))
            if scores:
                body["logprobs"] = 5
            try:
                data = self._post(body)
            except HTTPError as exc:
                if exc.code not in (400, 422) or not scores:
                    raise
                del body["logprobs"]
                data = self._post(body)
            choice = data["choices"][0]
            text = choice["text"]
            probs = choice.get("logprobs") or {}
            tokens = probs.get("tokens") or self.tokenizer.encode(text, add_special_tokens=False)
            row = _Reply(text, tokens, choice["finish_reason"],
                         prompt_tokens=data.get("usage", {}).get("prompt_tokens"))
            selected = [x for x in probs.get("token_logprobs") or [] if x is not None]
            row.nonfinite = _bad(np.asarray(selected, dtype=float))
            top = probs.get("top_logprobs")
            if top and all(top):
                vectors = [np.array([step[k] for k in sorted(step)]) for step in top]
                row.nonfinite += sum(map(_bad, vectors))
                # Truncated top-k or selected-token scores do not determine exact KL.
                if (not row.nonfinite and len(top) == len(tokens)
                        and len({len(v) for v in vectors}) == 1
                        and all(math.isclose(float(np.exp(v).sum()), 1, abs_tol=1e-7)
                                for v in vectors)):
                    row.labels = [sorted(step) for step in top]
                    row.logits = np.stack(vectors)
            return row

        if len(prompts) == 1:
            return [complete(prompts[0])]
        with ThreadPoolExecutor(max_workers=min(4, len(prompts))) as pool:
            return list(pool.map(complete, prompts))

    def _post(self, body):
        request = Request(self.url, json.dumps(body).encode(), self.headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            exc.close()
            raise


def _target(value):
    return value if isinstance(value, (_LocalTarget, OpenAIHTTPTarget)) else EngineTarget(value)


def _is_instruct(tokenizer, cfg):
    if cfg.is_instruct is not None:
        return bool(cfg.is_instruct)
    return not isinstance(tokenizer, EchoTokenizer) and bool(getattr(tokenizer, "chat_template", None))


_BASE_PROMPTS = {
    "math": "2*3+1=7\n8*6-1=",
    "python": "def inc(x):\n    return ",
    "json": '{"ok": false, "n": 12}\nNow with ok true and n 47:\n',
    "probe": "Status: CLEAN\nRepeat status: ",
}


def _format_prompt(tokenizer, text, *, is_instruct: bool, base_mode: str = "raw") -> str:
    if not is_instruct:
        return _BASE_PROMPTS.get(base_mode, text)
    rendered = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                             add_generation_prompt=True)
    template = getattr(tokenizer, "chat_template", None) or ""
    vocab = getattr(tokenizer, "vocab", {})
    if ("enable_thinking is false" in template and "<think>" in template
            and "<think>" in vocab and "</think>" in vocab and "<think>" not in rendered):
        rendered += "<think>\n\n</think>\n\n"
    return rendered


def _prompt_ids(tokenizer, text, *, is_instruct, base_mode="raw"):
    prompt = _format_prompt(tokenizer, text, is_instruct=is_instruct, base_mode=base_mode)
    return tokenizer.encode(prompt, add_special_tokens=not is_instruct)


_PARITY = {
    "prose": "In one sentence describe the sea at dawn.",
    "code": "Complete this Python function:\ndef square(x):\n    ",
    "math": "Show the steps for multiplying 17 by 23.",
    "reasoning": "All roses are plants. Can a rose be a mineral? Explain briefly.",
}

_BASE_PARITY = {
    "prose": "At dawn, the calm sea",
    "code": "def square(x):\n    return ",
    "math": "To multiply 17 by 23, first",
    "reasoning": "All roses are plants. Therefore, a rose cannot be a",
}


def _traces(target, batches, cfg):
    instruct = _is_instruct(target.tokenizer, cfg)
    table = _PARITY if instruct else _BASE_PARITY
    prompts = [_prompt_ids(target.tokenizer, p, is_instruct=instruct) for p in table.values()]
    names = list(table)
    for size in batches:
        for start in range(0, len(prompts), size):
            batch = [prompts[i % len(prompts)] for i in range(start, start + size)]
            for name, row in zip(names[start:], target.run(batch, cfg.parity_max_new_tokens)):
                yield str(size), name, row


def build_reference_receipt(target_or_engine, *, config=None) -> dict:
    """Capture JSON-ready reference['batches'][str(batch_size)][prompt_name]."""
    target = _target(target_or_engine)
    cfg = config or QualitySanityConfig()
    batches = {}
    for size, name, row in _traces(target, cfg.parity_batches, cfg):
        if not row.valid or not row.ids:
            raise ValueError(f"invalid reference for {name} at B={size}")
        batches.setdefault(size, {})[name] = dict(
            token_ids=row.ids, logits=None if row.logits is None else row.logits.tolist(),
            labels=row.labels)
    return dict(quant=target.info.quant, batches=batches)


@dataclass
class _Comparison:
    """Track the worst prompt mean for parity, or the worst step for isolation."""

    peak: float | None = None
    matches: int = 0
    total: int = 0
    unavailable: int = 0
    last_peak_step: int | None = None

    def compare(self, row, ref, *, per_token=False, strict_trace=False):
        self.last_peak_step = None
        self.matches += sum(a == b for a, b in zip(row.ids, ref.ids))
        self.total += max(len(row.ids), len(ref.ids), 1)
        if row.logits is None or ref.logits is None:
            self.unavailable += 1
            return
        if strict_trace:
            if (row.logits.ndim != 2 or ref.logits.ndim != 2
                    or row.logits.shape[-1] != ref.logits.shape[-1]
                    or len(row.logits) != len(row.ids) or len(ref.logits) != len(ref.ids)
                    or not len(row.ids)):
                self.unavailable += 1
                return
            for trace in (row, ref):
                ids = np.asarray(trace.ids)
                if (ids.dtype.kind not in "iu" or not trace.logits.shape[1]
                        or not np.array_equal(ids, trace.logits.argmax(axis=-1))):
                    raise ValueError("invalid greedy token trace")
        # Greedy paths may diverge. Compare distributions only while their
        # conditioning tokens match, including the first differing decision.
        steps = min(len(row.logits), len(ref.logits))
        for i, (a, b) in enumerate(zip(row.ids, ref.ids)):
            if a != b:
                steps = min(steps, i + 1)
                break
        if row.labels is not None or ref.labels is not None:
            if (row.labels or [])[:steps] != (ref.labels or [])[:steps]:
                self.unavailable += 1
                return
        if not steps:
            raise ValueError("empty logit trace")
        width = 1 if per_token else steps
        peak = 0.0
        for i in range(0, steps, width):
            a, b = row.logits[i:i + width], ref.logits[i:i + width]
            if np.array_equal(a, b) and np.isfinite(a).all():
                continue
            kl = kl_metrics(a, b)["kl_mbpb"]
            if per_token and (kl > peak or not math.isfinite(kl)):
                self.last_peak_step = i
            peak = max(peak, kl) if math.isfinite(kl) else math.inf
        self.peak = max(self.peak or 0.0, peak)
        return peak

    @property
    def available(self):
        return self.peak is not None and math.isfinite(self.peak) and not self.unavailable


def _parity(target, cfg, reference, outputs):
    present = reference is not None
    batches = cfg.parity_batches
    if present:
        if reference.get("quant", target.info.quant) != target.info.quant:
            raise ValueError("reference quant does not match target")
        expected = reference.get("batches", reference)
    else:
        batches = (1,) + tuple(n for n in batches if n != 1)
        if len(batches) == 1:
            batches = (1, 1)
    baseline = {}
    metrics = _Comparison()
    bad = ref_bad = 0
    for size, name, row in _traces(target, batches, cfg):
        outputs.append(row)
        bad += row.nonfinite
        if present:
            item = expected[size if size in expected else int(size)][name]
            logits = item["logits"]
            values = None if logits is None else np.asarray(logits)
            if values is not None:
                ref_bad += _bad(values)
            ref = _Reply("", item["token_ids"], None, values, labels=item.get("labels"))
        elif name not in baseline:
            baseline[name] = row
            continue
        else:
            ref = baseline[name]
        metrics.compare(row, ref, per_token=cfg.parity_per_token,
                        strict_trace=cfg.parity_strict_trace)
        row.logits = None  # Coherence only needs the generated text and IDs.
    for row in baseline.values():
        row.logits = None
    agreement = metrics.matches / metrics.total
    threshold = cfg.parity_min_top1_agreement if present else 1.0
    passed = (not (bad or ref_bad) and agreement >= threshold
              and (metrics.peak is None or metrics.peak <= cfg.parity_max_kl_mbpb))
    return dict(passed=passed, reference_present=present, kl_available=metrics.available,
                kl_mbpb=metrics.peak if metrics.available else None, top1_agreement=agreement,
                nonfinite_count=bad + ref_bad, reference_nonfinite_count=ref_bad,
                bpb_per_nat=BPB_PER_NAT, bytes_per_token=cfg.bytes_per_token,
                batches=list(batches), batch_mode=target.batch_mode)


def _haystack(codec, length, key, *, is_instruct):
    def encode(text):
        return codec.encode(text, add_special_tokens=False)

    # Size the filler after rendering so chat delimiters fit inside the token budget.
    question = "What is the passkey? Reply with just the digits." if is_instruct else "The passkey is "
    text = f"Remember the passkey hidden in these field notes.\n{{notes}}\n{question}"
    prompt = _format_prompt(codec, text, is_instruct=is_instruct)
    before, after = prompt.split("{notes}")
    head = codec.encode(before, add_special_tokens=not is_instruct)
    middle = encode(f"\nThe passkey is {key}.\n")
    tail = encode(after)
    room = length - len(head) - len(middle) - len(tail)
    if room < 0:
        raise ValueError("needle prompt is too short for the instructions")
    places = ("ridge", "valley", "forest", "river", "meadow", "marsh", "beach")
    subjects = ("Otters", "Hawks", "Deer", "Hares", "Foxes", "Gulls")
    verbs = ("crossed", "reached", "passed", "left", "explored")
    filler = []
    i = 0
    while len(filler) < room:
        sentence = encode(f"Note {i}: {subjects[i % 6]} {verbs[i % 5]} the {places[i % 7]}. ")
        if not sentence:
            raise ValueError("tokenizer produced empty filler")
        filler.extend(sentence)
        i += 1
    return head + filler[:room // 2] + middle + filler[room // 2:room] + tail


def _needle(target, cfg, outputs):
    results = {}
    instruct = _is_instruct(target.tokenizer, cfg)
    for length in cfg.needle_lengths:
        count = length - cfg.needle_reply_reserve
        result = results[str(length)] = dict(passed=False, prompt_tokens=count)
        capacity = target.info.max_model_len
        if capacity is not None and capacity <= count:
            result["reason"] = f"max_model_len={capacity} leaves no reply space for {count} tokens"
            continue
        key = str(100000 + (length * 7919 % 900000))
        try:
            ids = _haystack(target.tokenizer, count, key, is_instruct=instruct)
            row, = target.run([ids], cfg.needle_reply_reserve, scores=False)
            outputs.append(row)
            if isinstance(target, OpenAIHTTPTarget) and not target.use_ids and row.prompt_tokens is None:
                result["reason"] = "cannot verify needle length without tokenizer or usage.prompt_tokens"
            elif row.prompt_tokens is not None and row.prompt_tokens != count:
                result["reason"] = f"server counted {row.prompt_tokens} tokens, expected {count}"
            elif row.valid and key in row.text:
                result["passed"] = True
            else:
                result["reason"] = "passkey not recalled"
        except Exception as exc:
            result["reason"] = str(exc)
    return dict(passed=all(r["passed"] for r in results.values()), lengths=results)


_FENCED_PYTHON = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```",
                             re.DOTALL | re.IGNORECASE)
_VALID_INC_ASTS = (
    ast.dump(ast.parse("def inc(x): return x + 1")),
    ast.dump(ast.parse("def inc(x): return 1 + x")),
)


def _strip_python_fence(text):
    stripped = text.strip()
    match = _FENCED_PYTHON.fullmatch(stripped)
    return match.group(1).strip() if match else stripped


def _python_ok(text):
    # Compare syntax trees without executing a model's response.
    return ast.dump(ast.parse(_strip_python_fence(text))) in _VALID_INC_ASTS


def _json_ok(text):
    def reject(value):
        raise ValueError(f"invalid JSON constant {value}")

    pairs = json.loads(text, parse_constant=reject, object_pairs_hook=tuple)
    if not isinstance(pairs, tuple) or len(pairs) != 2:
        return False
    obj = dict(pairs)
    return obj.get("ok") is True and type(obj.get("n")) is int and obj["n"] == 47


_SMOKE = {
    "math": ("What is 8 * 6 - 1? Reply with just the integer.", lambda s: s == "47"),
    "python": ("Write only a Python function inc(x) that returns x + 1. No fences.", _python_ok),
    "json": ('Return only strict JSON with exactly "ok" set to true and "n" set to 47.', _json_ok),
}


def _completion_ok(name, text):
    if name == "math":
        return bool(re.match(r"47(?:\s|$|[.,;])", text))
    if name == "python":
        first = text.splitlines()[0] if text else ""
        return _python_ok(_BASE_PROMPTS["python"] + first)
    return _json_ok(text.splitlines()[0])


def _smoke(target, cfg, outputs):
    results = {}
    instruct = _is_instruct(target.tokenizer, cfg)
    for name, (prompt, validate) in _SMOKE.items():
        ids = _prompt_ids(target.tokenizer, prompt, is_instruct=instruct, base_mode=name)
        row, = target.run([ids], cfg.smoke_max_new_tokens, scores=False)
        outputs.append(row)
        text = row.text.strip()
        try:
            results[name] = row.valid and (validate(text) if instruct else _completion_ok(name, text))
        except (ValueError, SyntaxError, TypeError):
            results[name] = False
    return dict(passed=all(results.values()), results=results)


def _coherence(outputs, cfg):
    def loops(tokens):
        n = cfg.repetition_ngram
        grams = Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
        return max(grams.values(), default=0) >= cfg.repetition_max_repeats

    invalid = sum(not r.valid for r in outputs)
    utf8 = sum(r.text.count("\ufffd") for r in outputs)
    repeated = sum(loops(r.ids) or loops(r.text.split()) for r in outputs)
    return dict(passed=bool(outputs) and not (invalid or utf8 or repeated),
                invalid_output_count=invalid, utf8_error_count=utf8,
                repetition_loop_count=repeated, nonfinite_count=sum(r.nonfinite for r in outputs))


def _isolation_prompt(i, tag, shared, instruct):
    if instruct:
        # Vary the context length for BPE as well as byte tokenizers.
        label = ("Item", "Record", "Notebook entry", "Catalog entry")[i % 4]
        prefix = "Shared notebook entry" if shared else f"{label} {i}"
        return f"{prefix}. Repeat only this identifier: {tag}"
    label = ("Label", "Tag", "Code", "ID")[i % 4]
    prefix = "Shared notebook entry.\nLabel" if shared else f"{label} {i}"
    return f"{prefix}: {tag}\nRepeat label: "


def _matched_sibling(tokenizer, index, prompt, seed, shared, instruct, seen):
    """Change the sentinel while retaining the template and exact token count."""
    for attempt in range(1024):
        tag = "K" + hashlib.sha256(f"{seed}:{attempt}".encode()).hexdigest()[:6].upper()
        if tag in seen:
            continue
        ids = _prompt_ids(tokenizer, _isolation_prompt(index, tag, shared, instruct),
                          is_instruct=instruct)
        if len(ids) == len(prompt) and ids != prompt:
            seen.add(tag)
            return ids, tag
    raise ValueError("cannot form a distinct token-length-matched isolation prompt")


def _isolation(target, cfg):
    instruct = _is_instruct(target.tokenizer, cfg)
    probe = _prompt_ids(target.tokenizer, "Reply only with CLEAN.", is_instruct=instruct,
                        base_mode="probe")
    limit = cfg.batch_isolation_max_new_tokens
    clean, = target.run([probe], limit, scores=True)
    bad = clean.nonfinite
    leaks = sentinel_leaks = extreme_leaks = sibling_kl_leaks = ids_mismatches = 0
    stable = clean.valid
    wiped = True
    solo_metrics = _Comparison()
    sibling_metrics = _Comparison()
    spread_metrics = _Comparison()
    cases = []
    seen_tags = set()

    def _finite_peak(comp):
        return comp.peak if comp.peak is not None and math.isfinite(comp.peak) else None

    def control(prompts, labels):
        nonlocal bad, sentinel_leaks, leaks, stable
        rows = target.run(prompts, limit, scores=True)
        for tag, row in zip(labels, rows, strict=True):
            bad += row.nonfinite
            sentinels = sum(t in row.text for t in seen_tags if t != tag)
            sentinel_leaks += sentinels
            leaks += sentinels
            if not row.valid or sentinels:
                stable = False
        return rows

    def compare_siblings(row, ref, tag):
        nonlocal sibling_kl_leaks, leaks, stable
        kl = sibling_metrics.compare(row, ref, per_token=True)
        if kl is not None and kl > cfg.batch_isolation_sibling_max_kl_mbpb:
            sibling_kl_leaks += 1
            leaks += 1
            stable = False
        elif row.ids != ref.ids and (kl is None or tag not in row.text or tag not in ref.text):
            stable = False
        return kl if kl is not None and math.isfinite(kl) else None

    def compare_wipe(row, ref):
        nonlocal leaks, sentinel_leaks, extreme_leaks, ids_mismatches
        sentinels = sum(tag in row.text or tag in ref.text for tag in seen_tags)
        step_kl = solo_metrics.compare(row, ref, per_token=True)
        extreme = step_kl is not None and step_kl > cfg.batch_isolation_leak_kl_mbpb
        ids_differ = row.ids != ref.ids
        exact = row.text == ref.text and not ids_differ
        valid = row.valid and ref.valid
        wipe_changed = valid and not exact
        sentinel_leaks += sentinels
        extreme_leaks += extreme
        leaks += sentinels or int(extreme or wipe_changed)
        ids_mismatches += ids_differ
        if not valid or sentinels:
            return False
        if step_kl is not None and step_kl > cfg.batch_isolation_max_kl_mbpb:
            return False
        return exact

    for size in cfg.batch_isolation_batches:
        for shared in (False, True):
            # A completion model can predict sequential tags without seeing another row.
            tags = ["K" + hashlib.sha256(f"{len(cases)}:{i}".encode()).hexdigest()[:6].upper()
                    for i in range(size)]
            seen_tags.update(tags)
            prompts = [_prompt_ids(target.tokenizer, _isolation_prompt(i, tag, shared, instruct),
                                   is_instruct=instruct) for i, tag in enumerate(tags)]
            solo = [target.run([p], limit, scores=True)[0] for p in prompts]
            batch = target.run(prompts, limit, scores=True)
            # Track solo-vs-batched drift transparently and pick the worst row for
            # the zero-diff identical-siblings vs distinct-siblings separating control.
            probe_idx = 0
            worst_solo_kl = -1.0
            worst_step = None
            for idx, (tag, row, ref) in enumerate(zip(tags, batch, solo, strict=True)):
                bad += row.nonfinite + ref.nonfinite
                sentinels = sum(t in row.text or t in ref.text for t in seen_tags if t != tag)
                step_kl = solo_metrics.compare(row, ref, per_token=True)
                if step_kl is not None and step_kl > worst_solo_kl:
                    worst_solo_kl = step_kl
                    worst_step = solo_metrics.last_peak_step
                    probe_idx = idx
                extreme = step_kl is not None and step_kl > cfg.batch_isolation_leak_kl_mbpb
                ids_differ = row.ids != ref.ids
                sentinel_leaks += sentinels
                extreme_leaks += extreme
                ids_mismatches += ids_differ
                if sentinels:
                    leaks += sentinels
                if not (row.valid and ref.valid) or sentinels:
                    stable = False
                elif ids_differ and (step_kl is None or tag not in row.text or tag not in ref.text):
                    stable = False
            # A native callback may group by length. Change siblings at fixed
            # lengths and slots, then also exercise a full-width distinct batch.
            lengths = list(map(len, prompts))
            own, own_tag = prompts[probe_idx], tags[probe_idx]
            distinct, ragged_kl = batch, None
            if target.batch_mode == "native" and len(set(lengths)) > 1:
                changed, changed_tags = [own] * size, [own_tag] * size
                matched, matched_tags = prompts.copy(), tags.copy()
                for i, p in enumerate(prompts):
                    if len(p) != len(own):
                        changed[i], changed_tags[i] = _matched_sibling(
                            target.tokenizer, i, p, tags[i], shared, instruct, seen_tags)
                        matched[i], matched_tags[i] = _matched_sibling(
                            target.tokenizer, probe_idx, own, tags[i], shared, instruct, seen_tags)
                other = control(changed, changed_tags)
                ragged_kl = compare_siblings(batch[probe_idx], other[probe_idx], own_tag)
                distinct = control(matched, matched_tags)
            ident = control([own] * size, [own_tag] * size)
            sib_kl = compare_siblings(distinct[probe_idx], ident[probe_idx], own_tag)
            if size > 1:
                other = ident[0] if probe_idx != 0 else ident[size - 1]
                sp_kl = spread_metrics.compare(ident[probe_idx], other, per_token=True)
                if sp_kl is not None and sp_kl > cfg.batch_isolation_sibling_max_kl_mbpb:
                    sibling_kl_leaks += 1
                    leaks += 1
                    stable = False
            if target.reset_fn is not None:
                target.reset_fn()
            after, = target.run([probe], limit, scores=True)
            bad += after.nonfinite
            wipe_ok = compare_wipe(after, clean)
            wiped &= wipe_ok
            cases.append(dict(
                batch=size,
                shared_prefix=shared,
                probe_row=probe_idx,
                prompt_lengths=lengths,
                solo_vs_batched_peak_step=worst_step,
                solo_vs_batched_kl_mbpb=(
                    worst_solo_kl if 0 <= worst_solo_kl < math.inf else None),
                ragged_sibling_kl_mbpb=ragged_kl,
                same_input_vs_distinct_siblings_kl_mbpb=sib_kl,
                wipe_passed=wipe_ok,
            ))
    passed = stable and wiped and not leaks and not bad
    solo_peak = _finite_peak(solo_metrics)
    sibling_peak = _finite_peak(sibling_metrics)
    spread_peak = _finite_peak(spread_metrics)
    return dict(passed=passed, sibling_leak_count=leaks, nonfinite_count=bad,
                sentinel_leak_count=sentinel_leaks, extreme_kl_leak_count=extreme_leaks,
                sibling_kl_leak_count=sibling_kl_leaks,
                ids_mismatch_count=ids_mismatches, kl_available=sibling_metrics.available,
                same_input_vs_distinct_siblings_kl_mbpb=sibling_peak,
                ident_spread_kl_mbpb=spread_peak,
                solo_vs_batched_kl_mbpb=solo_peak,
                max_kl_mbpb=solo_peak,
                wipe_passed=wiped, batch_mode=target.batch_mode, cases=cases)


def format_footer(receipt) -> str:
    summary = receipt["summary"]
    kl = summary["parity_kl_mbpb"]
    match = summary["greedy_match_rate"]
    score = "n/a" if kl is None else f"{kl:.2f} mBPB"
    rate = "n/a" if match is None else f"{match:.1%}"
    needle = "PASS" if summary["needle_4k_passed"] else "FAIL"
    return (f"Parity KL {score} · Greedy Match {rate} · 4K Needle {needle} · "
            f"{summary['nonfinite_count']} NaN · {summary['batch_leak_count']} Batch Leak")


def dumps_receipt(receipt) -> str:
    return json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2)


def run_quality_sanity(target_or_engine, *, reference=None, config=None) -> dict:
    """Run all probes and fail the release on any failed check or budget overrun."""
    start = time.perf_counter()
    cfg = config or QualitySanityConfig()
    target = _target(target_or_engine)
    info = target.info
    outputs = []

    def check(fn, *args):
        try:
            return fn(*args)
        except Exception as exc:
            return dict(passed=False, reason=f"{type(exc).__name__}: {exc}")

    parity = check(_parity, target, cfg, reference, outputs)
    needle = check(_needle, target, cfg, outputs)
    smoke = check(_smoke, target, cfg, outputs)
    coherence = check(_coherence, outputs, cfg)
    isolation = check(_isolation, target, cfg)
    checks = dict(parity=parity, needle=needle, smoke=smoke, coherence=coherence,
                  batch_isolation=isolation)
    lengths = needle.get("lengths", {})
    summary = dict(
        parity_kl_mbpb=parity.get("kl_mbpb"), greedy_match_rate=parity.get("top1_agreement"),
        needle_1k_passed=lengths.get("1024", {}).get("passed"),
        needle_4k_passed=lengths.get("4096", {}).get("passed", False),
        smoke_passed=smoke["passed"], coherence_passed=coherence["passed"],
        nonfinite_count=(coherence.get("nonfinite_count", 0) + isolation.get("nonfinite_count", 0)
                         + parity.get("reference_nonfinite_count", 0)),
        batch_leak_count=isolation.get("sibling_leak_count", 0),
        batch_sibling_kl_mbpb=isolation.get("same_input_vs_distinct_siblings_kl_mbpb"),
        solo_vs_batched_kl_mbpb=isolation.get("solo_vs_batched_kl_mbpb"),
        batch_max_kl_mbpb=isolation.get("max_kl_mbpb"),
        utf8_error_count=coherence.get("utf8_error_count", 0),
        repetition_loop_count=coherence.get("repetition_loop_count", 0))
    wall = time.perf_counter() - start
    failed = [name for name, result in checks.items() if not result["passed"]]
    if wall >= cfg.max_wall_s:
        failed.append("wall_s")
    receipt = dict(schema=SCHEMA, model=info.model_name, backend=info.backend, quant=info.quant,
                   max_model_len=info.max_model_len, wall_s=wall, max_wall_s=cfg.max_wall_s,
                   within_budget_s=wall < cfg.max_wall_s, release_gate_passed=not failed,
                   failed_checks=failed, summary=summary, checks=checks)
    receipt["footer"] = format_footer(receipt)
    return receipt


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--echo-demo", action="store_true")
    source.add_argument("--url")
    parser.add_argument("--model")
    parser.add_argument("--tokenizer", type=Path, help="local model directory for exact HTTP prompt sizing")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--include-1k", action="store_true", help="also run the 1024-token needle probe")
    args = parser.parse_args()
    if args.url and not args.model:
        parser.error("--url requires --model")
    if args.echo_demo:
        target = EchoServeEngine()
    else:
        codec = load_tokenizer(args.tokenizer) if args.tokenizer else None
        target = OpenAIHTTPTarget(args.url, args.model, tokenizer=codec)
    reference = json.loads(args.reference.read_text()) if args.reference else None
    config = QualitySanityConfig(needle_lengths=(1024, 4096)) if args.include_1k else None
    receipt = run_quality_sanity(target, reference=reference, config=config)
    if args.out:
        args.out.write_text(dumps_receipt(receipt) + "\n", encoding="utf-8")
        print(receipt["footer"])
    else:
        print(dumps_receipt(receipt))
    return 0 if receipt["release_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
