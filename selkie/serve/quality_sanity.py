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
import json
import math
from pathlib import Path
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
    parity_max_new_tokens: int = 32
    parity_batches: tuple[int, ...] = (1, 4)
    needle_lengths: tuple[int, ...] = (1024, 4096)
    needle_reply_reserve: int = 32
    batch_isolation_max_kl_mbpb: float = 0.1
    batch_isolation_batches: tuple[int, ...] = (4, 16)
    repetition_ngram: int = 4
    repetition_max_repeats: int = 4
    max_wall_s: float = 10.0
    bytes_per_token: float | None = None

    def __post_init__(self):
        if type(self.parity_max_new_tokens) is not int or not 1 <= self.parity_max_new_tokens <= 256:
            raise ValueError("parity_max_new_tokens must be in [1, 256]")
        if not 0 <= self.parity_min_top1_agreement <= 1:
            raise ValueError("invalid parity_min_top1_agreement")
        for limit in (self.parity_max_kl_mbpb, self.batch_isolation_max_kl_mbpb, self.max_wall_s):
            if not math.isfinite(limit) or limit < 0:
                raise ValueError("thresholds must be finite and nonnegative")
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
        # Preserve batch width after EOS. Finished rows are frozen and ignored.
        rows = [_Reply("", [], None) for _ in prompts]
        traces = [[] for _ in prompts]
        contexts = [list(p) for p in prompts]
        for _ in range(limit):
            values = np.asarray(forward(contexts))
            if values.shape != (len(rows), self.info.vocab_size):
                raise ValueError(f"unexpected batch logits shape {values.shape}")
            for row, trace, context, vector in zip(rows, traces, contexts, values):
                if row.finish:
                    continue
                row.nonfinite = _bad(vector)
                if row.nonfinite:
                    row.finish = "error"
                    continue
                if scores:
                    trace.append(vector.copy())
                token = int(vector.argmax())
                row.ids.append(token)
                if token in self.info.eos_token_ids:
                    row.finish = "stop"
                else:
                    context.append(token)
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
            trace = []
            try:
                token = None
                for _ in range(limit):
                    vector = np.asarray(episode.send(token))[:self.info.vocab_size]
                    if vector.shape != (self.info.vocab_size,):
                        raise ValueError(f"unexpected logits shape {vector.shape}")
                    row.nonfinite = _bad(vector)
                    if row.nonfinite:
                        row.finish = "error"
                        return row
                    trace.append(vector.copy())
                    token = int(vector.argmax())
                    if token in self.info.eos_token_ids:
                        break
            finally:
                episode.close()
            if trace:
                row.logits = np.stack(trace)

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


_PARITY = {
    "prose": "In one sentence describe the sea at dawn.",
    "code": "Complete this Python function:\ndef square(x):\n    ",
    "math": "Show the steps for multiplying 17 by 23.",
    "reasoning": "All roses are plants. Can a rose be a mineral? Explain briefly.",
}


def _traces(target, batches, limit):
    prompts = [target.tokenizer.encode(p) for p in _PARITY.values()]
    for size in batches:
        for start in range(0, len(prompts), size):
            batch = [prompts[i % len(prompts)] for i in range(start, start + size)]
            for name, row in zip(list(_PARITY)[start:], target.run(batch, limit)):
                yield str(size), name, row


def build_reference_receipt(target_or_engine, *, config=None) -> dict:
    """Capture JSON-ready reference['batches'][str(batch_size)][prompt_name]."""
    target = _target(target_or_engine)
    cfg = config or QualitySanityConfig()
    batches = {}
    for size, name, row in _traces(target, cfg.parity_batches, cfg.parity_max_new_tokens):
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

    def compare(self, row, ref, *, per_token=False):
        self.matches += sum(a == b for a, b in zip(row.ids, ref.ids))
        self.total += max(len(row.ids), len(ref.ids), 1)
        if row.logits is None or ref.logits is None:
            self.unavailable += 1
            return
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
            kl = kl_metrics(row.logits[i:i + width], ref.logits[i:i + width])["kl_mbpb"]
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
    for size, name, row in _traces(target, batches, cfg.parity_max_new_tokens):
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
        metrics.compare(row, ref)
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


def _haystack(codec, length, key):
    def encode(text):
        return codec.encode(text, add_special_tokens=False)

    head = codec.encode("Remember the passkey hidden in these field notes.\n")
    middle = encode(f"\nThe passkey is {key}.\n")
    tail = encode("\nWhat is the passkey? Reply with just the digits.")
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
    for length in cfg.needle_lengths:
        count = length - cfg.needle_reply_reserve
        result = results[str(length)] = dict(passed=False, prompt_tokens=count)
        capacity = target.info.max_model_len
        if capacity is not None and capacity <= count:
            result["reason"] = f"max_model_len={capacity} leaves no reply space for {count} tokens"
            continue
        key = str(100000 + (length * 7919 % 900000))
        try:
            ids = _haystack(target.tokenizer, count, key)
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


def _python_ok(text):
    # Compare syntax trees without executing a model's response.
    return ast.dump(ast.parse(text)) == ast.dump(ast.parse("def inc(x): return x + 1"))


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


def _smoke(target, outputs):
    results = {}
    for name, (prompt, validate) in _SMOKE.items():
        row, = target.run([target.tokenizer.encode(prompt)], 64, scores=False)
        outputs.append(row)
        try:
            results[name] = row.valid and validate(row.text.strip())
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


def _isolation(target, cfg):
    encode = target.tokenizer.encode
    probe = encode("Reply only with CLEAN.")
    limit = 16
    clean, = target.run([probe], limit)
    bad = clean.nonfinite
    leaks = 0
    stable = clean.valid
    wiped = True
    metrics = _Comparison()
    cases = []
    for size in cfg.batch_isolation_batches:
        for shared in (False, True):
            tags = [f"Z{len(cases):02d}R{i:03d}" for i in range(size)]
            prefixes = ("Quote", "Print", "Copy", "Spell")
            prompts = []
            for i, tag in enumerate(tags):
                prefix = ("Shared notebook entry. Repeat only this identifier" if shared
                          else f"{prefixes[i % len(prefixes)]} the label for item {i}")
                prompts.append(encode(f"{prefix}: {tag}"))
            solo = [target.run([p], limit)[0] for p in prompts]
            batch = target.run(prompts, limit)
            if target.reset_fn is not None:
                target.reset_fn()
            after, = target.run([probe], limit)
            for i, (row, ref) in enumerate(zip(batch, solo, strict=True)):
                bad += row.nonfinite + ref.nonfinite
                leaks += sum(tag in row.text or tag in ref.text
                             for j, tag in enumerate(tags) if j != i)
                stable &= row.valid and ref.valid and row.text == ref.text and row.ids == ref.ids
                metrics.compare(row, ref, per_token=True)
            post_leaks = sum(tag in after.text for tag in tags)
            leaks += post_leaks
            bad += after.nonfinite
            post_kl = metrics.compare(after, clean, per_token=True)
            wipe_ok = (after.valid and after.text == clean.text and after.ids == clean.ids
                       and not post_leaks
                       and (post_kl is None or post_kl <= cfg.batch_isolation_max_kl_mbpb))
            wiped &= wipe_ok
            cases.append(dict(batch=size, shared_prefix=shared, wipe_passed=wipe_ok))
    passed = (stable and wiped and not leaks and not bad
              and (metrics.peak is None or metrics.peak <= cfg.batch_isolation_max_kl_mbpb))
    return dict(passed=passed, sibling_leak_count=leaks, nonfinite_count=bad,
                kl_available=metrics.available, max_kl_mbpb=metrics.peak if metrics.available else None,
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
    smoke = check(_smoke, target, outputs)
    coherence = check(_coherence, outputs, cfg)
    isolation = check(_isolation, target, cfg)
    checks = dict(parity=parity, needle=needle, smoke=smoke, coherence=coherence,
                  batch_isolation=isolation)
    lengths = needle.get("lengths", {})
    summary = dict(
        parity_kl_mbpb=parity.get("kl_mbpb"), greedy_match_rate=parity.get("top1_agreement"),
        needle_1k_passed=lengths.get("1024", {}).get("passed", False),
        needle_4k_passed=lengths.get("4096", {}).get("passed", False),
        smoke_passed=smoke["passed"], coherence_passed=coherence["passed"],
        nonfinite_count=(coherence.get("nonfinite_count", 0) + isolation.get("nonfinite_count", 0)
                         + parity.get("reference_nonfinite_count", 0)),
        batch_leak_count=isolation.get("sibling_leak_count", 0),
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
    args = parser.parse_args()
    if args.url and not args.model:
        parser.error("--url requires --model")
    if args.echo_demo:
        target = EchoServeEngine()
    else:
        codec = load_tokenizer(args.tokenizer) if args.tokenizer else None
        target = OpenAIHTTPTarget(args.url, args.model, tokenizer=codec)
    reference = json.loads(args.reference.read_text()) if args.reference else None
    receipt = run_quality_sanity(target, reference=reference)
    if args.out:
        args.out.write_text(dumps_receipt(receipt) + "\n", encoding="utf-8")
        print(receipt["footer"])
    else:
        print(dumps_receipt(receipt))
    return 0 if receipt["release_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
