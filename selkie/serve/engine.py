"""One generation loop for local autoregressive decoders and the test backend."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import platform
import threading
import time
from typing import Generator, Iterator, Protocol, Sequence

import numpy as np

from .tokenizer import EchoTokenizer, StreamDecoder, Tokenizer, load_tokenizer


class EngineError(RuntimeError):
    """The selected engine could not complete generation."""


class BackendUnavailableError(EngineError):
    """Hardware, runtime or checkpoint is unavailable or unsupported."""

    def __init__(self, message: str, *, backend: str | None = None, requirement: str | None = None,
                 hint: str | None = None, detected: str | None = None, details: Sequence[str] = ()):
        super().__init__(message)
        self.backend = backend
        self.requirement = requirement
        self.hint = hint
        self.detected = detected
        self.details = tuple(line for line in details if line.strip())

    def format_user_message(self) -> str:
        lines = [str(self)]
        for label, value in (("Backend", self.backend), ("Detected", self.detected),
                             ("Requirement", self.requirement)):
            if value:
                lines.append(f"{label}: {value}")
        if self.details:
            lines.append("Details:")
            lines.extend(f"  - {line}" for line in self.details)
        if self.hint:
            lines.append(f"Hint: {self.hint}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return dict(message=str(self), type="backend_unavailable", backend=self.backend,
                    requirement=self.requirement, detected=self.detected, hint=self.hint,
                    details=list(self.details))


class BackendChecks:
    """Attach backend and host context to failures during local model loading."""

    def __init__(self, backend, label, detected=None):
        self.backend = backend
        self.label = label
        self.detected = detected or f"{platform.system()} {platform.machine()}"

    def error(self, message, requirement, hint, *, details=()):
        return BackendUnavailableError(f"{self.label} {message}", backend=self.backend,
                                       requirement=requirement, detected=self.detected,
                                       hint=hint, details=details)

    @contextmanager
    def require(self, message, requirement, hint):
        try:
            yield
        except BackendUnavailableError:
            raise
        except Exception as exc:
            detail = " ".join(str(exc).split())[:512]
            raise self.error(message, requirement, hint, details=(detail,)) from exc

    def config(self, directory, **options):
        path = directory / "config.json"
        with self.require(f"cannot read {path}", "config.json",
                          "Use a local Hugging Face checkpoint with a valid config.json."):
            config = json.loads(path.read_bytes(), **options)
            if not isinstance(config, dict):
                raise ValueError("Expected a JSON object")
            return config

    def tokenizer(self, directory):
        path = directory / "tokenizer.json"
        hint = "Restore the matching tokenizer.json in the checkpoint directory."
        try:
            return load_tokenizer(directory)
        except FileNotFoundError as exc:
            raise self.error(f"cannot find {path}", "tokenizer.json", hint) from exc
        except (ValueError, OSError) as exc:
            raise self.error(f"cannot load {path}", "tokenizer.json", hint, details=(str(exc),)) from exc

    def vocabulary(self, tokenizer, size):
        if not 0 < tokenizer.vocab_size <= size:
            raise self.error("tokenizer vocabulary does not fit the checkpoint embeddings",
                             "matching tokenizer.json", "Use the tokenizer from the same checkpoint.")

    def model_len(self, length, limit):
        if type(length) is not int or length < 1:
            raise self.error(f"cannot use --max-model-len {length}", "a positive integer max_model_len",
                             "Pass a positive integer to --max-model-len.")
        if limit is None:
            return
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive integer context limit in config.json")
        if length > limit:
            raise self.error(f"cannot use --max-model-len {length}", f"max_model_len between 1 and {limit}",
                             f"Use --max-model-len {limit} or a smaller positive integer.")


@dataclass(frozen=True)
class EngineInfo:
    model_name: str
    model_path: str
    backend: str
    quant: str
    max_model_len: int
    vocab_size: int
    eos_token_ids: tuple[int, ...]
    created: int = field(default_factory=lambda: int(time.time()))


@dataclass(frozen=True)
class GenerationRequest:
    prompt_ids: Sequence[int]
    max_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    stop_token_ids: Sequence[int] = ()
    stop_strings: Sequence[str] = ()
    seed: int | None = None
    ignore_eos: bool = False
    stream: bool = False


@dataclass(frozen=True)
class TokenEvent:
    token_id: int | None
    text_delta: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float | None = None
    tpot_ms: float | None = None


class ServeEngine(Protocol):
    info: EngineInfo
    tokenizer: Tokenizer

    def generate(self, request: GenerationRequest,
                 cancel_event: threading.Event | None = None) -> Iterator[TokenEvent]: ...

    def close(self) -> None: ...


def _validate_sampling(temperature, top_p, top_k):
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")


def _radix_order(keys):
    # Stable 16-bit radix passes, least significant first.
    digits = keys.view(np.uint16).reshape(keys.size, -1).T
    return np.lexsort(digits if np.little_endian else digits[::-1])


def _ordered_head(weights):
    if weights.size < 256:
        order = np.argsort(-weights, kind="stable")
        return order, weights[order]

    # Nonnegative doubles sort in unsigned bit order. Try two radix passes
    # over the most significant varying bits. Equal probabilities always
    # have equal keys. Any collision that disturbed the exact order shows
    # up as an adjacent increase, in which case sort on all 64 bits.
    bits = weights.view(np.uint64)
    offsets = bits.max() - bits  # Descending without reversing ties.
    offsets >>= max(0, int(offsets.max()).bit_length() - 32)
    order = _radix_order(offsets.astype(np.uint32))
    ordered = weights[order]
    if (ordered[1:] > ordered[:-1]).any():
        order = _radix_order(~bits)
        ordered = weights[order]
    return order, ordered


def _nucleus(probs, top_p):
    """Return stable indices and probabilities through the first crossing."""
    if probs.size >= 4096 and probs.dtype == np.float64:
        # Estimate the discardable tail from a small strided sample. Leave
        # 15% margin and cap the threshold at the mean for very peaked rows.
        # This estimate only determines how many candidates we try sorting.
        stride = 128
        sample = np.sort(probs[::stride])
        tail = 1. - float(top_p)
        boundary = np.searchsorted(sample.cumsum(), .85 * tail / stride)
        cutoff = 1. / probs.size
        if boundary < sample.size:
            cutoff = min(cutoff, sample[boundary])
        head = np.flatnonzero(probs >= cutoff)
        weights = probs[head]
        if weights.sum() < top_p:
            # Even if every excluded entry were at this threshold, their
            # total mass could not exceed the tail budget in exact arithmetic.
            head = np.flatnonzero(probs >= tail / probs.size)
            weights = probs[head]
        if 0 < head.size < probs.size:
            # >= admits complete ties and flatnonzero keeps their input order.
            order, ordered = _ordered_head(weights)
            crossing = np.searchsorted(ordered.cumsum(), top_p)
            if crossing < order.size:
                return head[order[:crossing + 1]], ordered[:crossing + 1]
            # Only the ordered FP64 cumsum can certify the crossing.
    order = np.argsort(-probs, kind="stable")
    ordered = probs[order]
    stop = np.searchsorted(ordered.cumsum(), top_p) + 1
    return order[:stop], ordered[:stop]


def _distribution(values, temperature, top_p, top_k):
    ids = None
    if 0 < top_k < values.size:
        ids = np.argpartition(values, -top_k)[-top_k:]
        values = values[ids]
    with np.errstate(over="ignore", under="ignore"):
        if values.dtype == np.float32:
            # All FP32 values are exactly representable in FP64. Widen
            # during subtraction instead of writing a separate cast buffer.
            probs = np.subtract(values, values.max(), dtype=np.float64)
        else:
            probs = values.astype(np.float64)
            probs -= probs.max()
        if type(temperature) not in (int, float) or temperature != 1:
            # Preserve NumPy's promotion rules for extended precision scalars.
            probs = probs / temperature
        np.exp(probs, out=probs)
    probs /= probs.sum()
    if top_p < 1:
        keep, probs = _nucleus(probs, top_p)
        ids = keep if ids is None else ids[keep]
        probs /= probs.sum()
    return ids, probs


def sample_next_token(logits: np.ndarray, *, temperature: float = 0.0, top_p: float = 1.0,
                      top_k: int = 0, rng: np.random.Generator | None = None) -> int:
    """Sample a single row, retaining the token that crosses the nucleus threshold."""
    _validate_sampling(temperature, top_p, top_k)
    values = np.asarray(logits)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("logits must be a nonempty vector of finite values")
    if temperature == 0 or top_k == 1:
        return int(values.argmax())
    ids, probs = _distribution(values, temperature, top_p, top_k)
    rng = np.random.default_rng() if rng is None else rng
    index = rng.choice(probs.size, p=probs)
    return int(index if ids is None else ids[index])


class _StopBuffer:
    """Only hold a suffix that might still become a stop string."""
    def __init__(self, stops):
        self.stops = tuple(stops)
        if any(not stop for stop in self.stops):
            raise ValueError("Stop strings must be nonempty")
        self.pending = ""

    def push(self, delta, final):
        text = self.pending + delta
        cut = len(text)
        for stop in self.stops:
            match = text.find(stop)
            if match >= 0:
                cut = min(cut, match)
        if cut < len(text):
            return text[:cut], True
        if not final:
            for stop in self.stops:
                start = max(0, len(text) - len(stop) + 1)
                pos = text.find(stop[0], start, cut)
                while pos >= 0:
                    if stop.startswith(text[pos:]):
                        cut = pos
                        break
                    pos = text.find(stop[0], pos + 1, cut)
        self.pending = text[cut:]
        return text[:cut], False


class LogitsEngine:
    """A backend owns one episode from first next() through generator close().

    Optionally implement step_greedy_token(prompt_ids, cancel_event) as a
    Generator[int, int, None] with the same protocol as _logits. On send(None)
    prefill the prompt and yield the lowest argmax ID over the tokenizer
    vocabulary. Subsequent sends supply the previous token. Check cancellation
    during long operations and release episode resources in a finally block.
    """
    _default_seed = None

    def __init__(self, tokenizer, model_path, *, backend, quant, max_model_len,
                 served_model_name=None, execution_policy=None):
        if execution_policy is not None:
            self.execution_policy = execution_policy
        self.tokenizer = tokenizer
        name = served_model_name or Path(model_path).name or Path(model_path).resolve().name
        self.info = EngineInfo(name, str(model_path),
                               backend, quant, max_model_len, tokenizer.vocab_size,
                               tokenizer.eos_token_ids)

    def _logits(self, prompt_ids, cancel_event) -> Generator[np.ndarray, int, None]:
        raise NotImplementedError

    def close(self):
        pass

    def generate(self, request: GenerationRequest, cancel_event=None) -> Iterator[TokenEvent]:
        cancel = cancel_event or threading.Event()
        prompt = request.prompt_ids
        if len(prompt) == 0 and request.max_tokens:
            first = self.tokenizer.bos_token_id
            if first is None and self.info.eos_token_ids:
                first = self.info.eos_token_ids[0]
            if first is None:
                raise ValueError("Empty prompt requires a BOS or EOS token")
            prompt = [first]
        count = len(prompt)
        if count > self.info.max_model_len or request.max_tokens < 0:
            raise ValueError("Invalid prompt or generation length")
        limit = min(request.max_tokens, self.info.max_model_len - count)
        if cancel.is_set():
            return
        if limit == 0:
            yield TokenEvent(None, "", "length", count, 0)
            return
        _validate_sampling(request.temperature, request.top_p, request.top_k)
        greedy = request.temperature == 0 or request.top_k == 1
        burst = getattr(self, "_greedy_stream", None) if greedy and not request.stop_strings else None
        use_burst = callable(burst)
        step = getattr(self, "step_greedy_token", None) if greedy and not use_burst else None
        on_device = callable(step)
        stops = set(request.stop_token_ids)
        if not request.ignore_eos:
            stops.update(self.info.eos_token_ids)
        buffer = _StopBuffer(request.stop_strings)
        decoder = StreamDecoder(self.tokenizer, prompt_ids=request.prompt_ids)
        seed = self._default_seed if request.seed is None else request.seed
        if seed is not None:
            seed %= 1 << 64
        rng = None if greedy else np.random.default_rng(seed)
        start = time.perf_counter()
        token = None
        if use_burst:
            stream = burst(prompt, max_tokens=limit, stop_token_ids=tuple(stops), cancel_event=cancel)
        elif on_device:
            stream = step(prompt, cancel)
        else:
            stream = self._logits(prompt, cancel)
        with closing(stream) as episode:
            for number in range(1, limit + 1):
                if cancel.is_set():
                    return
                try:
                    result = next(episode) if use_burst else episode.send(token)
                except StopIteration as exc:
                    if cancel.is_set():
                        return
                    raise EngineError("Decoder ended without a token" if (use_burst or on_device)
                                      else "Decoder ended without logits") from exc
                if cancel.is_set():
                    return
                if use_burst or on_device:
                    if type(result) is not int or not 0 <= result < self.info.vocab_size:
                        raise EngineError("Decoder returned an invalid greedy token")
                    token = result
                else:
                    token = sample_next_token(result[:self.info.vocab_size], temperature=request.temperature,
                                              top_p=request.top_p, top_k=request.top_k, rng=rng)
                elapsed = (time.perf_counter() - start) * 1000
                if number == 1:
                    ttft = elapsed
                reason = "length" if number == limit else None
                if token in stops:
                    reason, delta = "stop", ""
                else:
                    delta = decoder.push(token)
                if reason:
                    delta += decoder.flush()
                text, matched = buffer.push(delta, final=bool(reason))
                if matched:
                    reason = "stop"
                yield TokenEvent(token, text, reason, count, number, ttft,
                                 (elapsed - ttft) / (number - 1) if number > 1 else None)
                if reason:
                    return


class EchoServeEngine(LogitsEngine):
    """Explicit CPU test fixture. Repeat a short reply past EOS when requested."""
    _default_seed = 0

    def __init__(self, model="echo", *, max_model_len=4096, served_model_name=None):
        super().__init__(EchoTokenizer(), model, backend="echo", quant="none",
                         max_model_len=max_model_len, served_model_name=served_model_name)

    def _logits(self, prompt_ids, cancel_event):
        reply = b"Echo: " + self.tokenizer.decode(prompt_ids).encode()
        while not cancel_event.is_set():
            for token in (*reply, self.info.eos_token_ids[0]):
                logits = np.full(self.info.vocab_size, -1000.0)
                logits[token] = 0
                if 97 <= token <= 122:
                    logits[token - 32] = -8.0
                yield logits
