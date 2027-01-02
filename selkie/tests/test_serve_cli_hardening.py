"""Hardware-free regressions for the v0.5.1 serving and dispatch fixes."""
from contextlib import ExitStack, closing, nullcontext
import ctypes as ct
import errno
import inspect
import json
from pathlib import Path
import struct
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import selkie
from selkie import cli
from selkie.backends.cuda_cute import pure_gguf as gg, pure_moe, pure_wave48, serve_adapter as cuda
from selkie.backends.rocm_hip import real_model as real, serve_adapter as hip, stage_open
from selkie.lower.batch_regime_solver import calibrated_backend_caps, gfx942_caps, sm89_caps
from selkie.lower.w71c_binding import W71BindingConfig
from selkie.serve import EchoServeEngine, EchoTokenizer, GenerationRequest, hf_hub, hf_loader, server
from selkie.serve.engine import LogitsEngine
from selkie.tests._http_helpers import running
from selkie.tests.test_cuda_serve_pass4 import _compile
from selkie.tests.test_w71c_binding import MOE, _session, _weights


TEXT = "/v1/completions"
CHAT = "/v1/chat/completions"
BODY = dict(model="test", prompt="hello")


@pytest.mark.parametrize("origin", [None, "https://app.local", "*"])
def test_cors(origin):
    with running(cors_origin=origin) as client:
        client("/health")
        headers = client(CHAT, method="OPTIONS", status=204)
        assert headers.get("Access-Control-Allow-Origin") == origin
        assert ("Access-Control-Allow-Methods" in headers) == bool(origin)
        assert ("Access-Control-Allow-Headers" in headers) == bool(origin)


@pytest.mark.parametrize("bad", ["", "   ", "https://a.local, https://b.local",
                                 "https://a.local/path", "https://a.local\r\nX-Bad: 1", "ftp://a.local"])
def test_cors_rejects_invalid_origins(bad):
    with pytest.raises(ValueError, match="Invalid CORS origin"):
        server.create_server(EchoServeEngine("test"), host="127.0.0.1", port=0, cors_origin=bad)


def test_null_options_and_defaults():
    fields = ("max_tokens max_completion_tokens temperature top_p top_k n stream ignore_eos "
              "echo stop seed stream_options").split()
    with running() as client:
        body = dict(BODY, **dict.fromkeys(fields))
        assert client(TEXT, body)["choices"] == client(TEXT, BODY)["choices"]
        chunks = client(TEXT, dict(body, stream=True, stream_options={"include_usage": None}))
        assert all("usage" not in chunk for chunk in chunks)
        assert client(TEXT, dict(body, max_tokens=0))["usage"]["completion_tokens"] == 0


@pytest.mark.parametrize("context", [1024, 64])
def test_context_and_chat_parts(context):
    engine = EchoServeEngine("test", max_model_len=context)
    engine.tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    engine.generate = Mock(wraps=engine.generate)
    messages = [dict(role="assistant", content=None),
                dict(role="user", content=[dict(type="text", text=t) for t in ("hi", "!")])]
    with running(engine) as client:
        client(CHAT, dict(model="test", messages=messages, max_completion_tokens=None))
        request = engine.generate.call_args.args[0]
        assert request.prompt_ids == list(b"hi!")
        assert request.max_tokens == min(512, context - 3)
        client(TEXT, BODY)
        assert engine.generate.call_args.args[0].max_tokens == 16
        for size in (context, context + 1):
            text = "x" * size
            for route, param, value in ((TEXT, "prompt", text), (CHAT, "messages", [dict(role="user", content=text)])):
                error = client(route, {"model": "test", param: value}, status=400)["error"]
                assert error["param"] == param and "leaves no room" in error["message"]
        # Exact capacity with max_tokens=0 is valid; over capacity still rejects.
        exact = client(TEXT, {"model": "test", "prompt": "x" * context, "max_tokens": 0})
        assert exact["usage"]["completion_tokens"] == 0
        assert client(TEXT, {"model": "test", "prompt": "x" * (context + 1), "max_tokens": 0}, status=400)["error"]["param"] == "prompt"
        for content in ([{"type": "image_url"}], [{"type": "text", "text": 3}], [None], {}):
            body = dict(model="test", messages=[dict(role="user", content=content)])
            assert client(CHAT, body, status=400)["error"]["param"] == "messages"


@pytest.mark.parametrize("cause", ["cancel", "shutdown", "unexpected"])
def test_generation_without_final_event(cause):
    handler = object.__new__(server._Handler)
    handler.server = SimpleNamespace(engine=EchoServeEngine(), stopping=threading.Event(),
                                     lock=threading.Lock())
    handler.cancel = threading.Event()

    def generate(request, cancel_event):
        if cause == "cancel":
            cancel_event.set()
        if cause == "shutdown":
            handler.server.stopping.set()
        return iter(())

    handler.server.engine.generate = generate
    handler._json = Mock()
    requests = [(GenerationRequest([65], 1), "")]
    if cause == "unexpected":
        with pytest.raises(RuntimeError, match="Generation ended prematurely"):
            handler._complete(False, requests, False)
    else:
        handler._complete(False, requests, False)
    handler._json.assert_not_called()


@pytest.mark.parametrize("exc_cls", [RuntimeError, ConnectionError, TimeoutError])
def test_midstream_failure_and_disconnect(exc_cls):
    engine = EchoServeEngine("test")
    original = engine.generate

    def fail(request, cancel_event):
        yield next(original(request, cancel_event))
        raise exc_cls("engine stopped")

    engine.generate = fail
    with running(engine) as client:
        first, error = client(TEXT, dict(BODY, stream=True))  # Client also checks [DONE].
        assert first["choices"][0]["text"] == "E"
        assert error["error"]["type"] == "server_error"
        assert "engine stopped" in error["error"]["message"]

    handler = object.__new__(server._Handler)
    handler.server = SimpleNamespace(engine=engine, cors_origin=None)
    handler.send_response = Mock(side_effect=BrokenPipeError)
    handler._sse = Mock()
    handler._route = lambda: handler._complete(False, [(GenerationRequest([65], 1, stream=True), "")], False)
    handler._handle()
    assert handler.streaming and handler.cancel.is_set()
    handler._sse.assert_not_called()

    # BSD/macOS peer reset during SSE flush can raise OSError(ENOTCONN).
    enotconn_handler = object.__new__(server._Handler)
    enotconn_handler.wfile = SimpleNamespace(
        write=Mock(),
        flush=Mock(side_effect=OSError(errno.ENOTCONN, "Socket is not connected")),
    )
    with pytest.raises(server._ClientDisconnect):
        enotconn_handler._sse({"choices": []})


@pytest.mark.parametrize("alias,canonical,quant", [
    ("cuda", "cuda_cute", "fp8"), ("metal", "metal4", "fp8_e4m3fn"),
    ("rocm", "rocm_hip", "q4_g128"), ("hip", "rocm_hip", "gptq"),
    ("cpu", "cpu_sme", "compressed_tensors"), ("tpu", "tpu_pallas", "f32"),
])
def test_local_alias_and_strict_adapter(tmp_path, monkeypatch, alias, canonical, quant):
    monkeypatch.chdir(tmp_path)
    Path("org/repo").mkdir(parents=True)
    monkeypatch.setattr(hf_hub, "is_hf_repo_id", Mock(side_effect=AssertionError))
    monkeypatch.setattr(hf_hub, "resolve_or_download_hf_repo", Mock(side_effect=AssertionError))
    calls = []

    def create(model, *, quant, max_model_len, served_model_name):
        calls.append((model, quant))
        return EchoServeEngine(model)

    adapter = SimpleNamespace(create_serve_engine=create)
    load = Mock(return_value=adapter)
    monkeypatch.setattr(selkie, "import_module", load)
    run = Mock(return_value=None)
    monkeypatch.setattr(server, "run_server", run)
    args = ["--backend", alias, "--quant", quant]
    assert cli.main(["serve", "org/repo", *args, "--execution-policy", "exact",
                     "--cors-origin", "https://app.local"]) == 0
    assert run.call_args.args[0].execution_policy == "exact"
    assert run.call_args.kwargs["cors_origin"] == "https://app.local"
    assert cli.main(["run", "org/repo", "hi", *args]) == 0
    assert calls == [("org/repo", quant)] * 2
    selkie._resolve_serve_engine("org/repo", backend=alias)
    assert [call.args[0] for call in load.call_args_list] == [f".backends.{canonical}.serve_adapter"] * 3
    hf_hub.resolve_or_download_hf_repo.assert_not_called()


def test_policy_forwarding(tmp_path, monkeypatch):
    # CPU and TPU adapters pass engine options through to the shared constructor.
    create = Mock(side_effect=lambda path, **kw: LogitsEngine(EchoTokenizer(), path, backend="cuda_cute", **kw))
    monkeypatch.setattr(cuda, "create_serve_engine", create)
    engine = selkie._resolve_serve_engine(tmp_path, backend="cuda", execution_policy="fast")
    assert engine.execution_policy == create.call_args.kwargs["execution_policy"] == "fast"
    with pytest.raises(ValueError, match="invalid execution policy"):
        selkie._resolve_serve_engine(tmp_path, backend="cuda", execution_policy="invalid")
    create.assert_called_once()


def test_doctor_skips_large_files_and_prunes_directories(tmp_path, monkeypatch):
    root = tmp_path / "selkie"
    root.mkdir()
    for name in (".venv", "venv", ".git", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"):
        (root / name).mkdir()
        (root / name / "bad.py").touch()
    for suffix in "safetensors gguf pt pth bin onnx npz npy so dylib dll cubin hsaco metallib".split():
        (root / f"weights.{suffix}").touch()
    with (root / "large.txt").open("wb") as file:
        file.truncate((2 << 20) + 1)
    (root / "ok.py").touch()
    read = Path.read_bytes

    def checked(path):
        assert path == root / "ok.py"
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", checked)
    assert not any(cli._source_checks(root).values())


def test_full_attention():
    hf_loader.require_full_attention(dict(use_sliding_window=False, sliding_window=4096))
    for config in (dict(use_sliding_window=True, sliding_window=4096), dict(sliding_window=4096),
                   dict(use_sliding_window=False, layer_types=["full_attention", "sliding_attention"])):
        with pytest.raises(ValueError, match="full attention"):
            hf_loader.require_full_attention(config)
    for bad in (1, "true", "false"):
        with pytest.raises(ValueError, match="boolean use_sliding_window"):
            hf_loader.require_full_attention(dict(use_sliding_window=bad, sliding_window=4096))


def test_neutral_chatml_fallback(tmp_path):
    vocab = {token: i for i, token in enumerate(("<|im_start|>", "<|im_end|>", "<think>", "</think>"))}
    (tmp_path / "tokenizer.json").write_text(json.dumps(dict(model=dict(type="BPE", vocab=vocab))))
    (tmp_path / "chat_template.jinja").write_text("{% do items.append(1) %}<think></think>")
    tok = hf_loader.load_checkpoint_tokenizer(tmp_path, hf_loader.BackendChecks("cuda_cute", "CUDA"))
    assert tok.chat_template == "chatml"
    assert tok.apply_chat_template([dict(role="user", content="hi")]).endswith("<|im_start|>assistant\n")


def _ggml_block(fmt, index):
    """Pack known logical codes in GGML order, independent of both decoders."""
    d, m = (-0.125, 2.5) if index % 2 else (0.375, -1.25)
    high = (0, 0xffffffff, 0x9021ac47, 0x41368bad)[index]
    if fmt != "gguf_q5_k":
        raw = struct.pack("<e", d)
        if fmt != "gguf_q5_0":
            raw += struct.pack("<e", m)
        if fmt != "gguf_q4_1":
            raw += struct.pack("<I", high)
        else:
            high = 0
        q = [(i * 7 + index) % 16 + 16 * ((high >> i) & 1) for i in range(32)]
        raw += bytes((q[i] & 15) | ((q[i + 16] & 15) << 4) for i in range(16))
        values = [d * (v - 16) if fmt == "gguf_q5_0" else d * v + m for v in q]
        return raw, values

    scales = [1, 63, 32, 13, 47, 19, 62, 9]
    mins = [63, 0, 31, 42, 17, 39, 6, 60]
    metadata = bytearray(12)
    for i in range(4):
        metadata[i] = scales[i] | ((scales[4+i] // 16) << 6)
        metadata[4+i] = mins[i] | ((mins[4+i] // 16) << 6)
        metadata[8+i] = (scales[4+i] % 16) | ((mins[4+i] % 16) << 4)
    qh, qs, values = bytearray(32), bytearray(128), []
    for g in range(8):
        for lane in range(32):
            code = (lane * 3 + g) % 16 + 16 * ((high >> ((lane + g) % 32)) & 1)
            qh[lane] |= (code // 16) << g
            qs[32 * (g // 2) + lane] |= (code % 16) << (4 * (g % 2))
            values.append(d * scales[g] * code - m * mins[g])
    return struct.pack("<ee", d, m) + metadata + qh + qs, values


@pytest.fixture(params=["gguf_q4_1", "gguf_q5_0", "gguf_q5_1", "gguf_q5_k"])
def ggml(request):
    fmt = request.param
    blocks, values = zip(*(_ggml_block(fmt, i) for i in range(4)))
    raw = np.frombuffer(b"".join(blocks), np.uint8).reshape(2, -1)
    return fmt, raw, np.array(values, dtype=np.float32).reshape(2, -1)


def test_ggml_host_and_panel(ggml):
    fmt, raw, expected = ggml
    assert f"fmt=={gg._FORMATS.index(fmt)}" in gg._REPACK
    actual = gg.decode_gguf_blocks(raw, fmt)
    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))
    panels = gg.gguf_to_q4_g64_numpy(np.tile(raw, (2, 1)), fmt)
    reference = gg.native._pack_panel(np.tile(expected, (2, 1)))
    for a, b in zip(panels, reference, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="layout"):
        gg.decode_gguf_blocks(raw[:, :-1], fmt)


@pytest.fixture(scope="module")
def cuda_decode(tmp_path_factory):
    # Exercise the actual device function with host equivalents of the CUDA intrinsics.
    source = """
    #include <cstddef>
    #define __device__
    using __half=_Float16;
    using __nv_bfloat16=unsigned short;
    float __half2float(__half x) { return x; }
    float __fmul_rn(float x,float y) { return x*y; }
    float __fsub_rn(float x,float y) { return x-y; }
    """ + gg._REPACK[gg._REPACK.index("using U="):gg._REPACK.index('extern "C"')] + """
    extern "C" void unpack(const U* raw, int fmt, float* out, int count) {
        for(int i=0;i<count;++i) out[i]=decode(raw,fmt,i);
    }
    """
    unpack = _compile(tmp_path_factory.mktemp("ggml") / "decode.so", source).unpack
    unpack.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int]
    unpack.restype = None
    return unpack


def test_ggml_cuda_decode(ggml, cuda_decode):
    fmt, raw, expected = ggml
    actual = np.empty_like(expected)
    cuda_decode(raw.ctypes.data, gg._FORMATS.index(fmt), actual.ctypes.data, actual.size)
    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))


def test_only_split_router():
    assert {"moe_router_logits", "moe_router_topk"} <= pure_moe.KERNELS.keys()
    assert "moe_router_logits_topk" not in pure_moe.KERNELS
    assert "moe_router_logits_topk" not in pure_moe.source()
    assert "router_dots" not in pure_moe.source()


def test_rocm_defaults_and_rollback(tmp_path, monkeypatch):
    assert "Weights(driver, alloc, reader, shape, codec, 2, receipt)" in inspect.getsource(hip._create)
    assert W71BindingConfig().enabled is True
    monkeypatch.delenv("SELKIE_W71_BINDING", raising=False)
    monkeypatch.delenv("W71B_ATTN_MFMA", raising=False)
    monkeypatch.delenv("SELKIE_W71_FUSED_ROUTER", raising=False)
    assert "export SELKIE_W71_BINDING=1 W71B_ATTN_MFMA=0 SELKIE_W71_FUSED_ROUTER=0" in stage_open.script("dry", "pass4-cert")
    assert _session(MOE, 1)[0].w71_binding
    disabled = W71BindingConfig(enabled=False)
    assert not _session(MOE, 1, w71_config=disabled)[0].w71_binding
    monkeypatch.setenv("SELKIE_W71_BINDING", "1")
    assert _session(MOE, 1, w71_config=disabled)[0].w71_binding
    monkeypatch.setenv("SELKIE_W71_BINDING", "0")
    assert "export SELKIE_W71_BINDING=0 W71B_ATTN_MFMA=0 SELKIE_W71_FUSED_ROUTER=0" in stage_open.script("dry", "pass4-cert")
    assert not _session(MOE, 1)[0].w71_binding
    assert _session(MOE, 1, w71_binding=True)[0].w71_binding
    # Verify CLI --quant fp8 / fp8_e4m3fn routes through load_hf_model + from_hf_bundle on Linux.
    monkeypatch.setattr(hip.sys, "platform", "linux")
    sentinel = object()
    loaded = nullcontext(SimpleNamespace())
    load_mock = Mock(return_value=loaded)
    from_bundle = Mock(return_value=sentinel)
    monkeypatch.setattr(hf_loader, "load_hf_model", load_mock)
    monkeypatch.setattr(hip, "from_hf_bundle", from_bundle)
    for quant in ("fp8", "fp8_e4m3fn"):
        assert hip.create_serve_engine(tmp_path, quant=quant) is sentinel
    assert [c.kwargs["quant"] for c in load_mock.call_args_list] == ["fp8_e4m3fn", "fp8_e4m3fn"]


def test_calibration_ignores_invalid_and_cache_misses():
    base = gfx942_caps()
    assert calibrated_backend_caps(base) is base
    # Stock profile alone (cache miss) must be a strict no-op, preserving solver defaults.
    stock_profile = SimpleNamespace(dram_read_gbs=4000., issue_us=1.499, serial_drain_us=1.392)
    assert calibrated_backend_caps(base, calibrated_profile=stock_profile, calibration_fit=None) is base
    for value in (None, -1, 0, float("nan"), float("inf"), "12", True):
        fit = SimpleNamespace(bw_accepted=True, graphed_issue_accepted=True, drain_accepted=True,
                              dram_read_gbs=value, graphed_issue_us=value, serial_drain_us=value)
        assert calibrated_backend_caps(base, calibration_fit=fit) is base
    fit = SimpleNamespace(bw_accepted=False, dram_read_gbs=1000.,
                          graphed_issue_accepted=True, graphed_issue_us=1.25,
                          drain_accepted=True, drain_mode="graphed", drain_kind="total_step",
                          serial_drain_us=1.65)
    caps = calibrated_backend_caps(base, stock_profile, fit)
    assert caps.hbm_gbs == base.hbm_gbs
    assert caps.launch_us == pytest.approx(1.25)
    assert caps.barrier_us == pytest.approx(0.4)
    # Direct-mode drain must not overwrite graphed barrier_us.
    direct_fit = SimpleNamespace(bw_accepted=False, graphed_issue_accepted=False,
                                 drain_accepted=True, drain_mode="direct", serial_drain_us=3.0)
    assert calibrated_backend_caps(base, calibration_fit=direct_fit) is base


def test_cuda_split_k_keeps_calibrated_timings(monkeypatch):
    driver = SimpleNamespace(compute_major=8, compute_minor=9, sm_count=58)
    base = pure_wave48.cuda_backend_caps(driver, tmma=True)
    assert (base.launch_us, base.barrier_us) == (0.5, 0.3)
    driver.calibration_fit = SimpleNamespace(bw_accepted=False, graphed_issue_accepted=True,
                                             drain_accepted=True, graphed_issue_us=1.25,
                                             serial_drain_us=0.1)
    caps = pure_wave48.cuda_backend_caps(driver, tmma=True)
    solver = Mock(wraps=pure_wave48.BatchRegimeSolver)
    monkeypatch.setattr(pure_wave48, "BatchRegimeSolver", solver)
    pure_wave48.solve_dispatch("p48_l4", 4, "residual", 4096, 4096, caps=caps)
    actual = solver.call_args.args[0]
    assert (actual.launch_us, actual.barrier_us) == (1.25, 0.1)


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("mode", ["none", "auto", "miss", "cached", "explicit"])
def test_calibration_reaches_solver(monkeypatch, backend, mode):
    fit = SimpleNamespace(bw_accepted=True, graphed_issue_accepted=True, drain_accepted=True,
                          dram_read_gbs=920., graphed_issue_us=0.75, serial_drain_us=0.2)
    profile = None if mode in ("none", "auto") else SimpleNamespace(dram_read_gbs=713., issue_us=1.75)
    discovered = SimpleNamespace(tag="live")
    cache = Mock(return_value=fit if mode in ("cached", "auto") else None)
    adapter = cuda if backend == "cuda" else hip
    monkeypatch.setattr(adapter, f"load_cached_{backend}_calibration", cache)
    options = dict(calibrated_profile=profile, calibration_fit=fit if mode == "explicit" else None,
                   quant="q4_g64", max_model_len=1024)
    if backend == "cuda":
        from selkie.backends.cuda_cute import learn as cuda_learn
        if mode == "auto":
            monkeypatch.setattr(cuda_learn, "_live_identity", Mock(return_value=discovered))
        base = sm89_caps()
        driver = SimpleNamespace(compute_major=8, compute_minor=9, sm_count=58,
                                 lib=object() if mode == "auto" else None,
                                 lock=threading.Lock(), bind=Mock())
        with closing(cuda._CudaEngine(EchoTokenizer(), "test", driver, None, {}, ExitStack(), **options)):
            driver.bind.assert_not_called()
            caps = pure_wave48.cuda_backend_caps(driver)
    else:
        from selkie.backends.rocm_hip import learn as rocm_learn
        if mode == "auto":
            monkeypatch.setattr(rocm_learn, "_identity", Mock(return_value=discovered))
        base = gfx942_caps()
        driver = Mock()
        driver.info.return_value = {}
        driver.alloc.side_effect = lambda size: size << 16
        driver.verify_zero_u64.return_value = 0
        driver.w71b_capabilities.return_value = ()
        sessions = []
        session = real.Session

        def capture(*args, **kwargs):
            sessions.append(session(*args, **kwargs))
            return sessions[-1]

        monkeypatch.setattr(real, "Session", capture)
        with closing(hip._HipEngine(EchoTokenizer(), "test", driver, _weights(MOE), ExitStack(), **options)) as engine:
            with closing(engine._logits([1], threading.Event())) as logits:
                next(logits)
                caps = sessions[0]._regime_solver.caps
    if mode in ("none", "explicit"):
        cache.assert_not_called()
    elif mode == "auto":
        cache.assert_called_once_with(discovered)
    else:
        cache.assert_called_once_with(profile)
    expected = (920., 0.75, 0.2) if mode in ("auto", "cached", "explicit") else (base.hbm_gbs, base.launch_us, base.barrier_us)
    assert (caps.hbm_gbs, caps.launch_us, caps.barrier_us) == expected
