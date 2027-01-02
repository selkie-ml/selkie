"""OpenAI-compatible HTTP and server-sent events for a single local model."""
from __future__ import annotations

import errno
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import shlex
import signal
import threading
import time
from urllib.parse import urlsplit
import uuid

from .engine import BackendUnavailableError, GenerationRequest, ServeEngine

_MAX_BODY = 16 << 20
_ROUTES = {"/health": "GET", "/v1/models": "GET", "/v1/chat/completions": "POST",
           "/v1/completions": "POST"}


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


class _RequestError(ValueError):
    def __init__(self, message, param=None, *, status=400, code=None):
        super().__init__(message)
        self.param, self.status, self.code = param, status, code

    def envelope(self):
        kind = {401: "authentication_error", 500: "server_error"}.get(
            self.status, "invalid_request_error")
        return {"error": {"message": str(self), "type": kind, "param": self.param,
                          "code": self.code}}


def _options(body, *, chat=False):
    body = {key: value for key, value in body.items() if value is not None}

    def integer(name, default):
        value = body.get(name, default)
        if type(value) is not int or (name != "seed" and value < 0):
            raise _RequestError(f"Invalid integer for {name}", name)
        return value

    def number(name):
        value = body.get(name, 1.0)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise _RequestError(f"{name} must be a finite number", name)
        return float(value)

    if integer("n", 1) != 1:
        raise _RequestError("Only n=1 is supported", "n")
    limit = integer("max_completion_tokens", integer("max_tokens", 512 if chat else 16))
    temperature, top_p = number("temperature"), number("top_p")
    if temperature < 0:
        raise _RequestError("temperature must be non-negative", "temperature")
    if not 0 < top_p <= 1:
        raise _RequestError("top_p must be in (0, 1]", "top_p")
    stops = body.get("stop")
    if stops is None:
        stops = []
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or any(not isinstance(s, str) or not s for s in stops):
        raise _RequestError("Expected nonempty stop strings", "stop")
    for name in ("stream", "ignore_eos", "echo"):
        if type(body.get(name, False)) is not bool:
            raise _RequestError(f"{name} must be a boolean", name)
    options = body.get("stream_options", {})
    if not isinstance(options, dict) or type(options.get("include_usage")) not in (bool, type(None)):
        raise _RequestError("Expected a boolean stream_options.include_usage", "stream_options")
    seed = None if body.get("seed") is None else integer("seed", 0)
    return dict(max_tokens=limit, temperature=temperature, top_p=top_p, top_k=integer("top_k", 0),
                stop_strings=tuple(stops), seed=seed, stream=body.get("stream", False),
                ignore_eos=body.get("ignore_eos", False)), options.get("include_usage") is True


def _prompts(body, tokenizer, chat):
    if chat:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise _RequestError("Expected a nonempty list of messages", "messages")
        normalized = []
        for msg in messages:
            if (not isinstance(msg, dict) or not isinstance(msg.get("role"), str)
                    or not msg["role"].strip()
                    or ("content" not in msg and "tool_calls" not in msg)):
                raise _RequestError("Each message requires a role and content", "messages")
            content = msg.get("content")
            if content is None:
                content = ""
            elif isinstance(content, list):
                if any(not isinstance(part, dict) or part.get("type") != "text"
                       or not isinstance(part.get("text"), str) for part in content):
                    raise _RequestError("Expected text parts with string text", "messages")
                content = "".join(part["text"] for part in content)
            elif not isinstance(content, str):
                raise _RequestError("Message content must be a string, list of text parts, or null", "messages")
            try:
                content.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise _RequestError("Input contains invalid Unicode surrogate code points", "messages") from exc
            normalized.append(dict(msg, content=content))
        text = tokenizer.apply_chat_template(normalized, add_generation_prompt=True)
        yield tokenizer.encode(text, add_special_tokens=False), ""
        return

    prompt = body.get("prompt")
    echo = body.get("echo", False)
    if isinstance(prompt, str):
        prompt = [prompt]
    if isinstance(prompt, list) and prompt:
        if all(isinstance(p, str) for p in prompt):
            for text in prompt:
                try:
                    text.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise _RequestError("Input contains invalid Unicode surrogate code points", "prompt") from exc
                yield tokenizer.encode(text), text if echo else ""
            return
        if all(type(i) is int and 0 <= i < tokenizer.vocab_size for i in prompt):
            yield prompt, tokenizer.decode(prompt) if echo else ""
            return
    raise _RequestError("Expected text, a list of texts or valid token IDs", "prompt")


def _parse(body, engine, chat):
    info = engine.info
    if not isinstance(body, dict):
        raise _RequestError("Expected a JSON object")
    if not isinstance(body.get("model"), str) or not body["model"]:
        raise _RequestError("Expected a model name", "model")
    if body["model"] != info.model_name:
        raise _RequestError("Model is not served here", "model", status=404, code="model_not_found")
    options, usage = _options(body, chat=chat)
    requested = options.pop("max_tokens")
    requests = []
    for ids, prefix in _prompts(body, engine.tokenizer, chat):
        if len(ids) > info.max_model_len or (len(ids) == info.max_model_len and requested > 0):
            raise _RequestError(f"Prompt length {len(ids)} leaves no room within max_model_len={info.max_model_len}",
                                "messages" if chat else "prompt")
        if (not ids and requested and engine.tokenizer.bos_token_id is None
                and not info.eos_token_ids):
            raise _RequestError("This model requires a nonempty prompt", "prompt")
        limit = min(requested, info.max_model_len - len(ids))
        requests.append((GenerationRequest(ids, limit, **options), prefix))
    return requests, usage


class _ClientDisconnect(Exception):
    """Raised when reading from or writing to the client socket fails."""


def _is_disconnect(exc: OSError) -> bool:
    return isinstance(exc, (ConnectionError, TimeoutError)) or exc.errno == errno.ENOTCONN


def _validate_cors_origin(origin: str | None) -> str | None:
    if origin is None:
        return None
    if type(origin) is not str or not origin or not origin.isascii() or not origin.isprintable():
        raise ValueError("Invalid CORS origin")
    if origin == "*":
        return origin
    if any(c.isspace() or c == "," for c in origin):
        raise ValueError("Invalid CORS origin")
    parsed = urlsplit(origin)
    if (parsed.scheme not in ("http", "https") or not parsed.netloc
            or parsed.username is not None or parsed.password is not None
            or parsed.path or parsed.query or parsed.fragment):
        raise ValueError("Invalid CORS origin")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("Invalid CORS origin") from exc
    return origin


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, engine, api_key, cors_origin: str | None = None):
        self.cors_origin = _validate_cors_origin(cors_origin)
        self.engine = engine
        self.api_key = api_key
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.active = None
        super().__init__(address, _Handler)

    def server_close(self):
        self.stopping.set()
        active = self.active
        if active is not None:
            active.set()
        super().server_close()
        # Wait for episode cleanup before run_server releases the weights.
        with self.lock:
            pass


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, format, *args):
        # Never persist user input in access logs.
        pass

    def send_error(self, code, message=None, explain=None):
        # BaseHTTPRequestHandler uses 501 for verbs without a do_* method.
        if code == 501:
            return self._handle()
        return super().send_error(code, message, explain)

    def _headers(self, status, content_type, length=None, allow=None):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if self.server.cors_origin:
                self.send_header("Access-Control-Allow-Origin", self.server.cors_origin)
            self.send_header("Connection", "close")
            self.close_connection = True
            if allow:
                self.send_header("Allow", allow)
            if length is not None:
                self.send_header("Content-Length", str(length))
            else:
                self.send_header("Cache-Control", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
            if status == 204 and self.server.cors_origin:
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Authorization, Content-Type, X-Stainless-Lang, "
                    "X-Stainless-Package-Version, X-Stainless-OS, X-Stainless-Arch, "
                    "X-Stainless-Runtime, X-Stainless-Runtime-Version, X-Stainless-Retry-Count, "
                    "X-Stainless-Timeout, X-Stainless-Helper-Method",
                )
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
            self.end_headers()
        except OSError as exc:
            if _is_disconnect(exc):
                raise _ClientDisconnect from exc
            raise

    def _json(self, status, obj, allow=None):
        data = json.dumps(obj, allow_nan=False).encode()
        self._headers(status, "application/json", len(data), allow)
        if self.command != "HEAD":
            try:
                self.wfile.write(data)
            except OSError as exc:
                if _is_disconnect(exc):
                    raise _ClientDisconnect from exc
                raise

    def _sse(self, obj):
        data = "[DONE]" if obj is None else json.dumps(obj, allow_nan=False)
        try:
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
        except OSError as exc:
            if _is_disconnect(exc):
                raise _ClientDisconnect from exc
            raise

    def _body(self):
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isdecimal() or "Transfer-Encoding" in self.headers:
            raise _RequestError("Expected one Content-Length header")
        size = int(lengths[0])
        if size > _MAX_BODY:
            raise _RequestError("Request body exceeds 16 MiB", status=413)
        try:
            raw = self.rfile.read(size)
        except OSError as exc:
            if _is_disconnect(exc):
                raise _ClientDisconnect from exc
            raise
        if len(raw) != size:
            raise _RequestError("Incomplete request body")
        try:
            return json.loads(raw.decode("utf-8"), parse_constant=_invalid_constant)
        except (ValueError, RecursionError) as exc:
            raise _RequestError("Invalid JSON body") from exc

    def _route(self):
        path = self.path.partition("?")[0]
        if self.command == "OPTIONS":
            self._headers(204, "text/plain", 0)
            return
        key = self.server.api_key
        if key is not None and path.startswith("/v1/"):
            auth = self.headers.get("Authorization", "")
            if not hmac.compare_digest(auth.encode(), f"Bearer {key}".encode()):
                raise _RequestError("Invalid API key", status=401, code="invalid_api_key")
        method = _ROUTES.get(path)
        if not method:
            raise _RequestError("Unknown endpoint", status=404)
        if self.command != method and not (self.command == "HEAD" and method == "GET"):
            error = _RequestError("Method not allowed", status=405)
            allow = "GET, HEAD, OPTIONS" if method == "GET" else method + ", OPTIONS"
            return self._json(405, error.envelope(), allow)

        engine = self.server.engine
        info = engine.info
        if path == "/health":
            return self._json(200, dict(status="ok", backend=info.backend, model=info.model_name,
                                        max_model_len=info.max_model_len))
        if path == "/v1/models":
            model = dict(id=info.model_name, object="model", created=info.created, owned_by="selkie")
            return self._json(200, dict(object="list", data=[model]))
        chat = path == "/v1/chat/completions"
        try:
            requests, usage = _parse(self._body(), engine, chat)
        except _RequestError:
            raise
        except (ValueError, OverflowError) as exc:
            raise _RequestError(str(exc), "messages" if chat else "prompt") from exc
        self._complete(chat, requests, usage)

    def _generate(self, request, emit):
        with self.server.lock:
            self.server.active = self.cancel
            try:
                if self.server.stopping.is_set():
                    return
                events = self.server.engine.generate(request, cancel_event=self.cancel)
                try:
                    for event in events:
                        if self.cancel.is_set():
                            return
                        if event.text_delta:
                            emit(event.text_delta)
                        if event.finish_reason:
                            return event
                except _ClientDisconnect:
                    self.cancel.set()
                    raise
                finally:
                    if hasattr(events, "close"):
                        events.close()
            finally:
                self.server.active = None

    def _complete(self, chat, requests, include_usage):
        stream = requests[0][0].stream
        kind = "chat.completion" if chat else "text_completion"
        meta = dict(id=("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex,
                    object=kind + (".chunk" if chat and stream else ""),
                    model=self.server.engine.info.model_name, created=int(time.time()))
        if stream:
            self.streaming = True
            self._headers(200, "text/event-stream")
        choices = []
        prompt_total = generated_total = 0
        for index, (request, prefix) in enumerate(requests):
            def chunk(text, reason=None, role=False):
                choice = dict(index=index, finish_reason=reason)
                if chat:
                    choice["delta"] = {} if reason else {"content": text}
                    if role:
                        choice["delta"]["role"] = "assistant"
                else:
                    choice.update(text=text, logprobs=None)
                self._sse(dict(meta, choices=[choice]))

            if stream and (chat or prefix):
                chunk(prefix, role=chat)
            parts = [prefix]
            final = self._generate(request, chunk if stream else parts.append)
            if final is None:
                if self.cancel.is_set() or self.server.stopping.is_set():
                    return
                raise RuntimeError("Generation ended prematurely")
            prompt_total += final.prompt_tokens
            generated_total += final.completion_tokens
            if stream:
                chunk("", final.finish_reason)
            else:
                text = "".join(parts)
                choice = dict(index=index, finish_reason=final.finish_reason)
                if chat:
                    choice["message"] = dict(role="assistant", content=text)
                else:
                    choice.update(text=text, logprobs=None)
                choices.append(choice)
        usage = dict(prompt_tokens=prompt_total, completion_tokens=generated_total,
                     total_tokens=prompt_total + generated_total)
        if stream:
            if include_usage:
                self._sse(dict(meta, choices=[], usage=usage))
            self._sse(None)
        else:
            self._json(200, dict(meta, choices=choices, usage=usage))

    def _send_error(self, status, envelope):
        if self.streaming:
            self._sse(envelope)
            self._sse(None)
        else:
            self._json(status, envelope)

    def _handle(self):
        self.cancel = threading.Event()
        self.streaming = False
        try:
            try:
                self._route()
            except _RequestError as exc:
                self._send_error(exc.status, exc.envelope())
            except ValueError as exc:
                self._send_error(400, _RequestError(str(exc)).envelope())
            except BackendUnavailableError as exc:
                error = dict(message=str(exc), type="backend_unavailable", param=None,
                             code="backend_unavailable")
                for key in ("hint", "backend", "requirement"):
                    value = getattr(exc, key)
                    if value is not None:
                        error[key] = value
                self._send_error(503, {"error": error})
            except _ClientDisconnect:
                raise
            except Exception as exc:
                detail = " ".join(str(exc).split())
                if len(detail) > 1024:
                    detail = detail[:1021] + "..."
                message = (f"Generation failed: {detail}"
                           if detail else f"Generation failed ({type(exc).__name__})")
                self._send_error(500, _RequestError(message, status=500).envelope())
        except _ClientDisconnect:
            self.cancel.set()

    do_GET = do_HEAD = do_POST = do_OPTIONS = _handle


def create_server(engine: ServeEngine, host="127.0.0.1", port=8000, api_key=None,
                  cors_origin: str | None = None):
    """Bind an HTTP server. The caller owns the engine."""
    return _Server((host, port), engine, api_key, cors_origin)


def run_server(engine: ServeEngine, host="127.0.0.1", port=8000, api_key=None, *, json_output=False,
               cors_origin: str | None = None):
    previous = {}
    try:
        with create_server(engine, host, port, api_key, cors_origin) as server:
            def stop(signum, frame):
                # shutdown waits for serve_forever and must run on another thread.
                threading.Thread(target=server.shutdown, daemon=True).start()

            if threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGINT, signal.SIGTERM):
                    previous[sig] = signal.signal(sig, stop)
            info = engine.info
            port = server.server_port
            banner = dict(host=host, port=port, backend=info.backend, model=info.model_name,
                          max_model_len=info.max_model_len)
            if json_output:
                print(json.dumps(banner), flush=True)
            else:
                print(f"Serving {info.model_name} on http://{host}:{port} "
                      f"({info.backend}, max_model_len={info.max_model_len})")
                payload = json.dumps(dict(model=info.model_name, prompt="Hello", max_tokens=16))
                auth = ' -H "Authorization: Bearer $API_KEY"' if api_key is not None else ""
                print(f"curl http://{host}:{port}/v1/completions{auth} "
                      f"-H 'Content-Type: application/json' -d {shlex.quote(payload)}", flush=True)
            server.serve_forever()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        engine.close()
