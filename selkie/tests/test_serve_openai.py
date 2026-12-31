"""Local serving contracts. No checkpoint downloads or accelerator required."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import os
import socket
import threading
import time

import numpy as np
import pytest

import selkie
from selkie import cli, hw_detect
from selkie.backends.cuda_cute import serve_adapter as cuda
from selkie.backends.metal4 import serve_adapter as metal
from selkie.backends.rocm_hip import serve_adapter as hip
from selkie.serve import (
    BackendUnavailableError, EchoServeEngine, EchoTokenizer, GenerationRequest, StreamDecoder,
    Tokenizer, apply_chat_template, create_server, load_tokenizer, sample_next_token, server,
)


def _write(root, name, data):
    (root / name).write_text(json.dumps(data), encoding="utf-8")


def test_byte_bpe(tmp_path):
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    vocab = {chr(i): i for i in visible}
    vocab.update({chr(256 + j): i for j, i in enumerate(b for b in range(256) if b not in visible)})
    vocab.update({"he": 256, "hel": 257, "hell": 258, "hello": 259})
    data = dict(model=dict(type="BPE", vocab=vocab, merges=["h e", ["he", "l"], "hel l", "hell o"]),
                pre_tokenizer=dict(type="ByteLevel", add_prefix_space=False),
                decoder=dict(type="ByteLevel"),
                added_tokens=[dict(id=i, content=s, special=i != 261)
                              for i, s in enumerate(("<a>", "<a>b", "<bos>", "<pad>", "<eos>"), 260)])
    _write(tmp_path, "tokenizer.json", data)
    _write(tmp_path, "tokenizer_config.json",
           dict(bos_token=dict(content="<bos>"), pad_token="<pad>", eos_token="<eos>",
                chat_template="<|im_start|>"))
    _write(tmp_path, "config.json", {"eos_token_id": [264, 260]})
    tok = load_tokenizer(tmp_path)
    assert tok.bos_token_id == 262 and tok.pad_token_id == 263
    assert tok.eos_token_ids == (264, 260) and tok.vocab_size == 265
    assert tok.encode("hello<a>b<a>") == [262, 259, 261, 260]
    assert tok.decode([262, 259, 261, 260]) == "hello<a>b"
    assert tok.decode([262, 259, 261, 260], False) == "<bos>hello<a>b<a>"
    text = "hello, 123!  café\n中文 🚀\t"
    assert tok.decode(tok.encode(text)) == text
    assert tok.apply_chat_template([dict(role="user", content="hi")]).startswith("<|im_start|>user")


@pytest.mark.parametrize("kind", ["BPE", "Unigram"])
def test_metaspace_utf8_fallback(tmp_path, kind):
    words = ["▁", "a", "▁a"] + [f"<0x{i:02X}>" for i in range(256)]
    model = dict(type=kind, byte_fallback=True)
    if kind == "BPE":
        model.update(vocab={s: i for i, s in enumerate(words)}, merges=["▁ a"])
    else:
        model.update(vocab=[[word, -1] for word in words])
    meta = dict(type="Metaspace", replacement="▁", prepend_scheme="always")
    _write(tmp_path, "tokenizer.json", dict(model=model, pre_tokenizer=meta, decoder=meta))
    tok = load_tokenizer(tmp_path)
    text = "a a🚀"
    assert tok.encode(text) == [2, 2, *(b + 3 for b in "🚀".encode())]
    assert tok.decode(tok.encode(text)) == text
    stream = StreamDecoder(tok)
    assert [stream.push(i) for i in tok.encode(text)] == ["a", " a", "", "", "", "🚀"]
    assert stream.flush() == ""


def test_wordpiece():
    tok = Tokenizer({"model": {"type": "WordPiece", "unk_token": "[UNK]",
                                "vocab": {"[UNK]": 0, "do": 1, "##ing": 2, "!": 3}},
                     "normalizer": {"type": "Lowercase"}})
    assert tok.encode("Doing do!") == [1, 2, 1, 3]
    assert tok.decode([1, 2, 1, 3]) == "doing do!"
    assert tok.encode("done") == [0]


@pytest.mark.parametrize("char", ["é", "中", "🚀"])
def test_utf8_stream(char):
    tok = EchoTokenizer()
    ids = tok.encode(char)
    stream = StreamDecoder(tok)
    assert [stream.push(i) for i in ids] == [""] * (len(ids) - 1) + [char]
    assert stream.push(256) == stream.flush() == ""
    assert StreamDecoder(tok, False).push(256) == "<|eos|>"


def test_templates():
    turns = [dict(role="user", content=[dict(type="text", text="a"), dict(type="text", text="b")]),
             dict(role="assistant", content="c")]
    assert EchoTokenizer().apply_chat_template(turns) == (
        "<|im_start|>user\nab<|im_end|>\n<|im_start|>assistant\nc<|im_end|>\n<|im_start|>assistant\n")
    assert apply_chat_template(turns[:1], chat_template="llama3") == (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nab<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n")
    assert apply_chat_template(turns, False, chat_template="gemma") == (
        "<bos><start_of_turn>user\nab<end_of_turn>\n<start_of_turn>model\nc<end_of_turn>\n")
    assert apply_chat_template(turns) == "User: ab\nAssistant: c\nAssistant:"
    for marker in ("<|start_header_id|>", "<start_of_turn>", "<|im_start|>"):
        tok = Tokenizer(dict(model=dict(type="BPE", vocab={marker: 0})))
        assert marker in tok.apply_chat_template(turns)


def test_tokenizer_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="tokenizer.json"):
        load_tokenizer(tmp_path)
    for text in ("{", "[]", "{}", '{"model":{"type":"BPE","vocab":[]}}'):
        (tmp_path / "tokenizer.json").write_text(text)
        with pytest.raises(ValueError, match="Malformed tokenizer"):
            load_tokenizer(tmp_path)


def test_sampler():
    values = np.array([10000, 10001, 10002, 9999])
    assert sample_next_token(values) == 2

    def draw(**params):
        rng = np.random.default_rng(33)
        return [sample_next_token(values, temperature=1, rng=rng, **params) for _ in range(80)]

    assert draw() == draw()
    assert set(draw(top_k=2)) == {1, 2}
    assert set(draw(top_p=0.5)) == {2}
    assert set(draw(top_p=0.8)) == {1, 2}
    assert set(draw(top_k=2, top_p=0.7)) == {2}
    for params in (dict(top_k=-1), dict(top_k=1.2), dict(top_p=0), dict(top_p=2),
                   dict(temperature=-1), dict(temperature=float("nan"))):
        with pytest.raises(ValueError):
            sample_next_token(values, **params)
    for bad in ([], [0, np.inf], [np.nan], [-np.inf]):
        with pytest.raises(ValueError):
            sample_next_token(np.array(bad))


def test_stop_and_cancellation():
    engine = EchoServeEngine()
    cancel = threading.Event()
    events = engine.generate(GenerationRequest([65], 20), cancel)
    assert next(events).text_delta == "E"
    cancel.set()
    assert list(events) == []
    for stops, limit, text, reason in [
        (["cho:", "ho"], 10, "Ec", "stop"), (["choz"], 4, "Echo", "length"),
        (["A!"], 12, "Echo: A", "stop"), (["Echo"], 4, "", "stop"),
    ]:
        events = list(engine.generate(GenerationRequest([65], limit, temperature=0, stop_strings=stops)))
        assert "".join(event.text_delta for event in events) == text
        assert events[-1].finish_reason == reason
    stopped = list(engine.generate(GenerationRequest([65], 10, stop_token_ids=(99,))))
    assert stopped[-1].finish_reason == "stop" and stopped[-1].completion_tokens == 2


CHAT = "/v1/chat/completions"
TEXT = "/v1/completions"
MESSAGES = [dict(role="user", content="hello")]
BODY = dict(model="test", prompt="Hi", temperature=0)


class _Pipe:
    """Duplex test transport for sandboxes without socket send or bind."""
    def __init__(self, reader, writer):
        self.reader = os.fdopen(reader, "rb")
        self.writer = os.fdopen(writer, "wb", buffering=0)

    def makefile(self, mode, buffering=-1):
        return os.fdopen(os.dup(self.reader.fileno()), mode, buffering)

    def sendall(self, data):
        self.writer.write(data)

    def close(self):
        self.reader.close()
        self.writer.close()

    def shutdown(self, how):
        self.writer.close()

    def settimeout(self, timeout):
        pass


class _Client:
    def __init__(self, httpd, paired):
        self.server, self.paired = httpd, paired

    def connect(self):
        conn = HTTPConnection(*self.server.server_address, timeout=5)
        if self.paired:
            request, writer = os.pipe()
            response, reply = os.pipe()
            conn.sock, peer = _Pipe(response, writer), _Pipe(request, reply)
            self.server.process_request(peer, ("localhost", 0))
        return conn

    def __call__(self, path, body=None, *, method=None, headers=None, status=200):
        conn = self.connect()
        try:
            if body is not None and not isinstance(body, bytes):
                body = json.dumps(body).encode()
            conn.request(method or ("GET" if body is None else "POST"), path, body, headers or {})
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == status, raw
            assert resp.headers["Access-Control-Allow-Origin"] == "*"
            if resp.headers.get_content_type() == "text/event-stream":
                assert resp.headers["Cache-Control"] == "no-cache"
                assert resp.headers["X-Accel-Buffering"] == "no"
                assert resp.headers["Connection"] == "close"
                chunks = raw.decode().split("\n\n")
                assert chunks[-2:] == ["data: [DONE]", ""]
                assert all(chunk.startswith("data: ") for chunk in chunks[:-2])
                return [json.loads(chunk[6:]) for chunk in chunks[:-2]]
            if status == 204:
                assert not raw
                return resp.headers
            if status == 405:
                assert "OPTIONS" in resp.headers["Allow"]
            obj = json.loads(raw)
            if status >= 400:
                assert set(obj["error"]) == {"message", "type", "param", "code"}
            return obj
        finally:
            conn.close()


@contextmanager
def _running(engine=None, api_key=None):
    engine = engine or EchoServeEngine("test", max_model_len=128)
    try:
        httpd = create_server(engine, port=0, api_key=api_key)
    except PermissionError:
        # Some sandboxes deny bind and AF_INET. Exercise the same threaded
        # dispatch and HTTP wire protocol over a pair of local pipes.
        class PairedServer(server._Server):
            address_family = socket.AF_UNIX

            def server_bind(self):
                pass

            def server_activate(self):
                pass

        httpd = PairedServer(("localhost", 0), engine, api_key)
        with httpd:
            yield _Client(httpd, True)
    else:
        with httpd:
            thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
            thread.start()
            try:
                yield _Client(httpd, False)
            finally:
                httpd.shutdown()
                thread.join()


@pytest.fixture
def client():
    with _running() as instance:
        yield instance


def test_routes_and_auth():
    with _running(api_key="secret") as client:
        assert client("/health") == dict(status="ok", backend="echo", model="test", max_model_len=128)
        headers = client(CHAT, method="OPTIONS", status=204)
        assert headers["Access-Control-Allow-Headers"] == "Authorization, Content-Type"
        assert headers["Access-Control-Allow-Methods"] == "GET, POST, OPTIONS"
        assert client("/v1/models", status=401)["error"]["type"] == "authentication_error"
        client(TEXT, BODY, headers={"Authorization": "Bearer wrong"}, status=401)
        auth = {"Authorization": "Bearer secret"}
        models = client("/v1/models", headers=auth)
        assert models == dict(object="list", data=[dict(id="test", object="model",
                              created=client.server.engine.info.created, owned_by="selkie")])
        assert client(TEXT, BODY, headers=auth)["model"] == "test"


def test_chat(client):
    body = dict(model="test", messages=MESSAGES, max_completion_tokens=4, temperature=0)
    obj = client(CHAT, body)
    assert obj["object"] == "chat.completion" and obj["id"].startswith("chatcmpl-")
    assert obj["choices"] == [dict(index=0, message=dict(role="assistant", content="Echo"),
                                   finish_reason="length")]
    tok = client.server.engine.tokenizer
    size = len(tok.encode(tok.apply_chat_template(MESSAGES), add_special_tokens=False))
    assert obj["usage"] == dict(prompt_tokens=size, completion_tokens=4, total_tokens=size + 4)
    body.update(seed=17, max_completion_tokens=28, temperature=8, top_p=0.95, top_k=2)
    assert client(CHAT, body)["choices"] == client(CHAT, body)["choices"]


def test_chat_sse_stop(client):
    body = dict(model="test", messages=MESSAGES, max_tokens=16, stop="ho:", temperature=0,
                stream=True, stream_options={"include_usage": True})
    chunks = client(CHAT, body)
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert len({c["id"] for c in chunks}) == 1
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["completion_tokens"] == 5
    choices = [c["choices"][0] for c in chunks[:-1]]
    assert [c["delta"] for c in choices] == [dict(role="assistant", content=""),
                                            dict(content="E"), dict(content="c"), {}]
    assert choices[-1]["finish_reason"] == "stop"
    assert all(c["finish_reason"] is None for c in choices[:-1])
    body.update(stream=False, stop=["ho:", "world"])
    assert client(CHAT, body)["choices"][0]["message"]["content"] == "Ec"


def test_text(client):
    obj = client(TEXT, dict(BODY, max_tokens=20))
    assert obj["id"].startswith("cmpl-") and obj["object"] == "text_completion"
    assert obj["choices"] == [dict(index=0, text="Echo: Hi", finish_reason="stop", logprobs=None)]
    assert obj["usage"] == dict(prompt_tokens=2, completion_tokens=9, total_tokens=11)
    ids = client(TEXT, dict(BODY, prompt=[72, 105], max_tokens=20))
    assert ids["choices"] == obj["choices"]
    batch = client(TEXT, dict(BODY, prompt=["a", "bc"], max_tokens=3, echo=True))
    assert [(c["index"], c["text"]) for c in batch["choices"]] == [(0, "aEch"), (1, "bcEch")]
    assert batch["usage"] == dict(prompt_tokens=3, completion_tokens=6, total_tokens=9)
    assert client(TEXT, dict(BODY, max_tokens=0))["usage"]["completion_tokens"] == 0
    assert client(TEXT, dict(BODY, prompt="x" * 126))["usage"]["total_tokens"] == 128


def test_text_sse(client):
    opts = dict(BODY, max_tokens=12, ignore_eos=True, stream=True, stream_options={"include_usage": True})
    chunks = client(TEXT, opts)
    assert all(c["object"] == "text_completion" for c in chunks)
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == dict(prompt_tokens=2, completion_tokens=12, total_tokens=14)
    choices = [c["choices"][0] for c in chunks[:-1]]
    assert "".join(c["text"] for c in choices) == "Echo: HiEch"
    assert choices[-1] == dict(text="", index=0, finish_reason="length", logprobs=None)
    chunks = client(TEXT, dict(BODY, stream=True, prompt=["a", "b"], echo=True, max_tokens=1))
    assert [(c["choices"][0]["index"], c["choices"][0]["text"]) for c in chunks] == [
        (0, "a"), (0, "E"), (0, ""), (1, "b"), (1, "E"), (1, "")]


@pytest.mark.parametrize("change", [
    dict(n=2), dict(n=True), dict(max_tokens=-1), dict(max_completion_tokens=1.5),
    dict(top_k=-1), dict(temperature=-1), dict(top_p=0), dict(seed=True), dict(stop=[""]),
    dict(stream="true"), dict(stream_options={"include_usage": 1}), dict(ignore_eos=0),
    dict(prompt=[-1]), dict(prompt=[True]), dict(prompt=[2, "x"]), dict(prompt="a" * 129),
])
def test_invalid_parameters(client, change):
    client(TEXT, dict(BODY, **change), status=400)


def test_errors(client):
    for path, body in [(TEXT, b"{"), (TEXT, []), (TEXT, {"model": "test"}), (TEXT, {"prompt": "abc"}),
                       (CHAT, BODY), (CHAT, dict(BODY, messages=[])),
                       (CHAT, dict(BODY, messages=[dict(role="user", content=None)]))]:
        client(path, body, status=400)
    err = client(TEXT, dict(BODY, model="other"), status=404)
    assert err["error"]["code"] == "model_not_found"
    client("/missing", status=404)
    client("/health", method="PUT", status=405)
    client(TEXT, status=405)
    client(TEXT, b"", headers={"Content-Length": str(17 << 20)}, status=413)


def test_serialization():
    class Guarded(EchoServeEngine):
        busy = False

        def generate(self, request, cancel_event=None):
            assert not self.busy
            self.busy = True
            try:
                time.sleep(0.005)
                yield from super().generate(request, cancel_event)
            finally:
                self.busy = False

    with _running(Guarded("test")) as client, ThreadPoolExecutor(6) as pool:
        def ask(i):
            return client(TEXT, dict(BODY, prompt=str(i)))["choices"][0]["text"]
        assert list(pool.map(ask, range(10))) == [f"Echo: {i}" for i in range(10)]


def test_disconnect():
    ready, resume, finished = threading.Event(), threading.Event(), threading.Event()

    class Paused(EchoServeEngine):
        def generate(self, request, cancel_event=None):
            self.cancel = cancel_event
            ready.set()
            try:
                assert resume.wait(3)
                yield from super().generate(request, cancel_event)
            finally:
                finished.set()

    engine = Paused("test")
    with _running(engine) as client:
        conn = client.connect()
        conn.request("POST", CHAT, json.dumps(dict(model="test", messages=MESSAGES, stream=True)))
        resp = conn.getresponse()
        assert ready.wait(3)
        resp.close()
        conn.close()
        resume.set()
        assert finished.wait(3) and engine.cancel.is_set()


def test_cli(monkeypatch):
    seen = {}

    def run(engine, **options):
        seen.update(options)
        seen["info"] = engine.info

    monkeypatch.setattr(server, "run_server", run)
    assert cli.main(["serve", "local", "--backend", "echo", "--served-model-name", "served",
                     "--max-model-len", "32", "--api-key", "key", "--port", "0"]) == 0
    info = seen.pop("info")
    assert (info.model_name, info.backend, info.max_model_len) == ("served", "echo", 32)
    assert seen == dict(host="127.0.0.1", port=0, api_key="key", json_output=False)
    assert cli.main(["serve", "local", "--backend", "echo", "--max-model-len", "0"]) == 1


@pytest.mark.parametrize("adapter,name,platform", [
    (metal, "metal4", "apple_silicon"), (hip, "rocm_hip", "amd_rocm"),
    (cuda, "cuda_cute", "nvidia_cuda"),
])
def test_adapter_and_dispatch(adapter, name, platform, tmp_path, monkeypatch):
    with pytest.raises(BackendUnavailableError, match="Metal 4|ROCm HIP|CUDA"):
        adapter.create_serve_engine(tmp_path)
    monkeypatch.setattr(hw_detect, "detect_hardware", lambda: hw_detect.HardwareProbeResult(platform=platform))
    monkeypatch.setattr(adapter, "create_serve_engine", lambda path, **kw: (path, kw))
    args = dict(quant="bf16", max_model_len=1024, served_model_name="served")
    assert selkie._resolve_serve_engine("local", **args) == ("local", args)
    assert selkie._resolve_serve_engine("local", backend=name, **args) == ("local", args)


def test_no_implicit_echo(monkeypatch):
    monkeypatch.setattr(hw_detect, "detect_hardware",
                        lambda: hw_detect.HardwareProbeResult(platform="host_cpu", vendor="amd"))
    with pytest.raises(BackendUnavailableError, match="--backend echo"):
        selkie._resolve_serve_engine("echo")


def test_startup_and_close(monkeypatch, capsys):
    closed = []
    engine = EchoServeEngine("test")
    monkeypatch.setattr(engine, "close", lambda: closed.append(True))

    class Stub:
        server_port = 12345

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def serve_forever(self):
            raise OSError("server unavailable")

    monkeypatch.setattr(server, "create_server", lambda *args: Stub())
    with pytest.raises(OSError, match="server unavailable"):
        server.run_server(engine, port=0, api_key="keep-private")
    banner = capsys.readouterr().out
    assert "127.0.0.1:12345" in banner and "curl" in banner and "keep-private" not in banner
    assert closed == [True]


def test_metal_episodes():
    episodes = []

    class Episode:
        closed = False

        def close(self):
            self.closed = True

    class Native:
        logits = np.zeros((1, 1, 259), dtype=np.float32)
        logits[0, 0, 65] = 1
        steps = []

        def open_episode(self, max_len):
            assert max_len == 64
            episodes.append(Episode())
            return episodes[-1]

        def prefill(self, episode, ids, *, init_mtp, capture_logits):
            assert not init_mtp and not episode.closed
            self.steps.append((len(ids), capture_logits))
            return self

        def step_ar(self, episode, token, *, capture_logits):
            assert capture_logits and token == 65 and not episode.closed
            return self

    native = Native()
    engine = metal._MetalEngine(EchoTokenizer(), "test", native, quant="bf16", max_model_len=64)
    request = GenerationRequest([65] * 10, 3, temperature=0)
    assert "".join(e.text_delta for e in engine.generate(request)) == "AAA"
    stream = engine.generate(request)
    next(stream)
    stream.close()
    cancel = threading.Event()
    stream = engine.generate(request, cancel)
    next(stream)
    cancel.set()
    assert list(stream) == []
    assert len(episodes) == 3 and all(ep.closed for ep in episodes)
    assert native.steps == [(8, False), (2, True)] * 3
    engine.close()


def test_checkpoint_selection(tmp_path):
    config = dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36,
                  num_attention_heads=32, num_key_value_heads=8, intermediate_size=12288,
                  rms_norm_eps=1e-6, vocab_size=151936)
    _write(tmp_path, "config.json", config)
    assert hip._checkpoint_shape(tmp_path, 128).layers == 36
    layout = cuda._layout(config)
    assert layout.shapes["model.layers.0.self_attn.k_proj.weight"] == (1024, 4096)
    assert layout.shapes["model.layers.0.self_attn.q_norm.weight"] == (128,)
    assert layout.shapes["lm_head.weight"] == (151936, 4096)
    with pytest.raises(ValueError, match="full attention"):
        cuda._layout(dict(config, use_sliding_window=True))
    _write(tmp_path, "config.json", dict(config, model_type="unsupported"))
    with pytest.raises(ValueError, match="checkpoint"):
        hip._checkpoint_shape(tmp_path, 128)


def test_http_500_surfaces_actionable_detail():
    class Failing(EchoServeEngine):
        def __init__(self, msg):
            super().__init__("test")
            self._msg = msg

        def generate(self, request, cancel_event=None):
            raise RuntimeError(self._msg)

    with _running(Failing("MSL 4.1 compilation failed:\n  language version unsupported")) as client:
        err = client(TEXT, BODY, status=500)
        assert err["error"]["type"] == "server_error"
        assert "MSL 4.1 compilation failed: language version unsupported" in err["error"]["message"]
        conn = client.connect()
        try:
            conn.request("POST", CHAT, json.dumps(dict(model="test", messages=MESSAGES, stream=True)))
            raw = conn.getresponse().read().decode()
            assert "MSL 4.1 compilation failed: language version unsupported" in raw
            assert "data: [DONE]" in raw
        finally:
            conn.close()

    with _running(Failing("x" * 2000)) as client:
        msg = client(TEXT, BODY, status=500)["error"]["message"]
        assert msg.startswith("Generation failed: ") and msg.endswith("...")
        assert len(msg) <= len("Generation failed: ") + 1024
