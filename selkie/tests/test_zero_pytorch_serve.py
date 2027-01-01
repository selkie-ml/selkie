"""Serving discovery, checkpoint, graph and cleanup contracts without an accelerator."""
import ast
from contextlib import ExitStack, closing
import ctypes as ct
from dataclasses import replace
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from threading import Event, RLock
from unittest.mock import Mock, patch

import numpy as np
import pytest

from selkie.backends.cuda_cute import pure_serve_engine as native, serve_adapter as cuda
from selkie.pack import pack_q4_g64, unpack_q4_g64


_BLOCKED = """
import sys
class Block:
    attempts = []
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] == 'torch':
            self.attempts.append(fullname)
            raise ModuleNotFoundError('torch blocked')
sys.meta_path.insert(0, Block())
assert 'torch' not in sys.modules
"""


def _blocked(code):
    subprocess.run([sys.executable, "-B", "-c", _BLOCKED + code +
                    "\nassert 'torch' not in sys.modules and not Block.attempts, Block.attempts"],
                   check=True, timeout=60)


def test_imports():
    _blocked("""
import selkie.backends.cuda_cute.serve_adapter
import selkie.backends.cuda_cute.pure_serve_engine
import selkie.backends.rocm_hip.serve_adapter
import selkie.backends.metal4.serve_adapter
import selkie.serve
""")


def test_no_framework_imports():
    from selkie.cli import _imports

    root = Path(__file__).resolve().parents[1]
    patterns = (
        "serve/**/*.py", "runtime/**/*.py", "counters.py", "backends/*/serve_adapter.py",
        "backends/*/counter*.py", "backends/cuda_cute/pure*.py", "backends/rocm_hip/*.py",
        "backends/metal4/hf_q4*.py", "backends/metal4/qwen4_plan.py",
        "backends/metal4_nax/qwen4_engine.py", "backends/metal_common/runtime.py",
    )
    for pattern in patterns:
        for path in root.glob(pattern):
            package = ".".join(path.parent.relative_to(root.parent).parts)
            for line, name in _imports(ast.parse(path.read_text()), package):
                assert name.partition(".")[0] not in {"torch", "mlx"}, (path, line, name)


class MockDriver:
    """Use real addresses, snapshot the graph and check every transfer and arena wipe."""
    compute_major, compute_minor, blas = 8, 9, None

    def __init__(self, stack):
        self.lock = RLock()
        self.stack = stack
        self.uploads, self.ops, self.replays, self.wipes = [], [], [], []
        self.captures = 0
        self.staged = 0

    def bind(self):
        pass

    def prepare(self, cfg, bf16):
        self.bf16 = bf16

    def load_kernels(self, cfg, bf16):
        self.bf16 = bf16

    def sync(self):
        assert self.staged == 1
        self.staged = 0

    def upload(self, a, staging=None):
        if staging is not None:
            assert not self.staged
            self.staged += 1
            src = self.alloc(a.nbytes, staging)
            ct.memmove(src, a.ctypes.data, a.nbytes)
            return src
        self.uploads.append(a.copy())
        return self.uploads[-1].ctypes.data

    def alloc(self, size, owner):
        buf = ct.create_string_buffer(b"\xa5"*size)
        owner.callback(lambda: ct.addressof(buf))
        return ct.addressof(buf)

    pinned = alloc
    write = read = staticmethod(ct.memmove)

    def wipe(self, p, size):
        assert any(ct.string_at(p, size))
        ct.memset(p, 0, size)
        assert not any(ct.string_at(p, size))
        self.wipes.append(size)

    def launch(self, name, blocks, threads, pointers, dims=()):
        assert blocks > 0 and threads > 0
        self.ops.append((name, pointers, dims))
        if name == "gemv" and pointers[3]:
            np.ctypeslib.as_array((ct.c_float*dims[0]).from_address(pointers[3]))[:] = np.arange(dims[0])

    def capture(self, record, owner):
        self.captures += 1
        before = len(self.ops)
        record()
        graph = self.ops[before:]
        assert graph[0][0] == "embed_lookup" and graph[-1][0] == "argmax"
        return graph

    def replay(self, graph):
        slot = graph[0][1][1]
        self.replays.append(struct.unpack("ii", ct.string_at(slot, 8)))
        assert all(ptrs[-1] == slot for name, ptrs, _ in graph if name == "rope_kv_append")


def _checkpoint(path, quant):
    config = dict(model_type="qwen3", num_hidden_layers=2, hidden_size=128, num_attention_heads=4,
                  num_key_value_heads=2, intermediate_size=128, vocab_size=32, rms_norm_eps=1e-6,
                  attention_bias=True, mlp_bias=True, tie_word_embeddings=True)
    if quant == "awq":
        config["quantization_config"] = dict(quant_method="awq", version="gemm", bits=4,
                                             group_size=128, zero_point=True)
    cfg = cuda._layout(config)
    (path / "config.json").write_text(json.dumps(config))
    data, header = bytearray(), {}
    for key, shape in cfg.shapes.items():
        dtype = "I32" if key.endswith((".qweight", ".qzeros")) else {
            "bf16": "BF16", "fp16": "F16", "awq": "F16", "q4": "F32"}[quant]
        start = len(data)
        data.extend(np.ones(shape, {"I32": "i4", "BF16": "u2", "F16": "f2", "F32": "f4"}[dtype]).tobytes())
        header[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    return cfg


def _exercise():
    from selkie.serve import EchoServeEngine, GenerationRequest, Tokenizer
    from selkie.tests.test_serve_openai import _running

    with tempfile.TemporaryDirectory() as tmp, patch.object(native, "Driver", MockDriver):
        path = Path(tmp)
        tokenizer = Tokenizer({"model": {"type": "BPE", "vocab": {str(i): i for i in range(32)}}},
                              {}, {"eos_token_id": 1})
        for quant in ("bf16", "fp16", "awq", "q4"):
            cfg = _checkpoint(path, quant)
            with closing(cuda.create_serve_engine(path, quant="auto" if quant == "awq" else quant,
                                                   max_model_len=16, tokenizer=tokenizer)) as engine:
                d = engine._driver
                assert d.uploads[0].dtype == (np.uint16 if d.bf16 else np.float16)
                assert engine._weights["lm_head.weight"] == engine._weights["model.embed_tokens.weight"]
                assert cfg.group_size == (128 if quant == "awq" else 0)
                with closing(engine._logits([1, 2, 3], Event(), 5)) as gen:
                    np.testing.assert_array_equal(next(gen), np.arange(32))
                    assert next(iter(engine._episodes)).capacity == 8
                    assert not d.captures
                    gen.send(4)
                    count = len(d.ops)
                    gen.send(5)
                    gen.send(6)
                    assert len(d.ops) == count and d.captures == 1
                    assert d.replays == [(4, 3), (5, 4), (6, 5)]
                    ops = [name for name, _, _ in d.ops]
                    assert ops.count("angles") == 2 and ops.count("rope_kv_append") == 4
                    assert ops.count("merge") == 2 and ops.count("attention") == 4
                    assert {"awq": "awq_panel_gemv", "q4": "panel_gemv"}.get(quant, "gemv") in ops
                    assert {"awq": "expand_awq_panel", "q4": "expand_panel"}.get(quant, "gemm") in ops
                    if quant == "awq":
                        assert not d.staged and ops.count("repack_awq") == 3*7*cfg.layers
                        assert ops.count("awq_panel_gemv") == ops.count("expand_awq_panel") == 7*cfg.layers
                assert len(d.wipes) == 1 and not engine._episodes
                cancel = Event()
                req = engine.generate(GenerationRequest([], 3, temperature=0), cancel)
                next(req)
                assert next(iter(engine._episodes)).capacity == 4
                cancel.set()
                assert not list(req) and len(d.wipes) == 2
                with patch.object(d, "launch", side_effect=RuntimeError("failed prefill")):
                    with pytest.raises(RuntimeError, match="failed prefill"):
                        next(engine._logits([2, 3], Event()))
                assert len(d.wipes) == 3 and not engine._episodes
                gen = engine._logits([2], Event())
                next(gen)
                engine.close()
                gen.close()
                assert len(d.wipes) == 4 and not engine._weights

    with _running(EchoServeEngine()) as client:
        body = dict(model="echo", prompt="hello", max_tokens=3, temperature=0)
        assert client("/v1/completions", body)["choices"][0]["text"] == "Ech"
        chunks = client("/v1/completions", dict(body, stream=True))
        assert "".join(chunk["choices"][0]["text"] for chunk in chunks) == "Ech"


def test_end_to_end_blocked():
    _blocked("from selkie.tests.test_zero_pytorch_serve import _exercise\n_exercise()")


@pytest.mark.parametrize("symbol", ["cuGraphInstantiateWithFlags", "cuGraphInstantiate"])
def test_graph_driver_abi(symbol):
    driver = object.__new__(native.Driver)
    driver.stream = ct.c_void_p(123)
    calls = []

    def handle(dst, *args):
        ct.cast(dst, ct.POINTER(ct.c_void_p))[0] = 0x123456789
        return 0

    names = ["cuStreamBeginCapture_v2", "cuStreamEndCapture", symbol, "cuGraphDestroy",
             "cuGraphLaunch", "cuGraphExecDestroy"]
    lib = driver.lib = Mock(spec=names)
    for name in names:
        getattr(lib, name).return_value = 0
    lib.cuStreamEndCapture.side_effect = lambda stream, dst: handle(dst)
    getattr(lib, symbol).side_effect = handle
    with ExitStack() as owner:
        graph = driver.capture(lambda: calls.append("record"), owner)
        assert graph.value == 0x123456789
        driver.replay(graph)
    assert calls == ["record"] and [c[0] for c in lib.mock_calls] == names
    args = getattr(lib, symbol).call_args.args
    if symbol == "cuGraphInstantiateWithFlags":
        _, source, flags = args
        assert source.value == graph.value and flags.value == 0
    else:
        _, source, err_node, log_buf, buf_size = args
        assert source.value == graph.value and err_node is None and log_buf is None and buf_size == 0


def test_sharded_llama_and_casts(tmp_path):
    cfg = cuda._layout(dict(model_type="llama", num_hidden_layers=1, hidden_size=16,
                            num_attention_heads=2, intermediate_size=32, vocab_size=16,
                            rms_norm_eps=1e-5, rope_theta=500000,
                            rope_scaling=dict(rope_type="llama3", factor=8, low_freq_factor=1,
                                              high_freq_factor=4, original_max_position_embeddings=8192)))
    index = {}
    for i, (tag, dtype) in enumerate((("F32", np.float32), ("F16", np.float16))):
        name = f"part-{i}.safetensors"
        header, data = {}, bytearray()
        for key, shape in list(cfg.shapes.items())[i::2]:
            index[key] = name
            start = len(data)
            data.extend(np.full(shape, 1.5, dtype).tobytes())
            header[key] = dict(dtype=tag, shape=shape, data_offsets=[start, len(data)])
        raw = json.dumps(header).encode()
        (tmp_path / name).write_bytes(struct.pack("<Q", len(raw)) + raw + data)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    with ExitStack() as stack:
        d = MockDriver(stack)
        weights = native.load_weights(d, tmp_path, cfg, True, False)
        assert weights["lm_head.weight"] != weights["model.embed_tokens.weight"]
        for a in d.uploads[:-1]:
            assert a.dtype == np.uint16 and np.all(native._cast(a, False) == 1.5)
        assert d.uploads[-1][0] == 1
        assert d.uploads[-1][-1] == pytest.approx(500000**(-.75)/8)
    halfway = np.array([0x3F808000, 0x3F818000, 0x7F800001], np.uint32).view(np.float32)
    np.testing.assert_array_equal(native._cast(halfway, True), [0x3F80, 0x3F82, 0x7FC0])


def test_awq_interleaving():
    # The packed bytes hold columns 0,2,4,6,1,3,5,7 in increasing shift order.
    words = np.array([[0x75316420, 0x8ace9bdf]], np.uint32).view(np.int32).repeat(256, 0)
    zeros = np.array([[0x11111111, 0x75316420], [0x75316420, 0x22222222]], np.int32)
    scales = np.arange(1, 33, dtype=np.float16).reshape(2, 16) / np.float16(32)
    cols = np.arange(8)
    q = np.r_[cols, 15-cols]
    z = np.stack((np.r_[np.ones(8), cols], np.r_[cols, np.full(8, 2)]))
    expected = ((q-z)*scales).repeat(128, 0)
    for s in (scales, native._cast(scales, True)):
        np.testing.assert_array_equal(native._dequant_awq(words, zeros, s), expected)


@pytest.mark.parametrize("group,k", [(128, 384), (512, 1024), (6, 48)])
def test_awq_panel_kernels(tmp_path, group, k):
    """Run the same kernel bodies on host lanes, finishing each warp with lane zero."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("host kernel check needs a C++ compiler")
    src = r"""
#include <cmath>
#define __global__
#define __device__
#define __forceinline__ inline
using B = _Float16;
struct uint4 { unsigned x,y,z,w; };
struct uint2 { unsigned x,y; };
uint4 make_uint4(unsigned x,unsigned y,unsigned z,unsigned w) { return {x,y,z,w}; }
float q4_digit(unsigned x,unsigned z) { return float(x&15u)-float(z); }
int idx, row;
int tid() { return idx; }
float sums[4];
float warp_sum(float v) {
    int r=row++%4;
    if(idx%32==31) sums[r]=0;
    return sums[r]+=v;
}
""" + native._AWQ_PANEL.replace("AWQ_SHIFTS", ",".join(map(str, native._AWQ_SHIFTS))) + r"""
extern "C" void run(unsigned* q, unsigned* z, unsigned* s, uint4* w, unsigned* zeros, uint2* scales,
                    uint4* out, uint4* x, B* y, int n, int k) {
    for(idx=0;idx<n*k/32;++idx) repack_awq(q,w,n,k/8,0);
    for(idx=0;idx<n*k/(4*AWQ_GROUP);++idx) {
        repack_awq(z,zeros,n,k/AWQ_GROUP,1);
        repack_awq(s,scales,n,k/AWQ_GROUP,2);
    }
    for(idx=0;idx<n*k/32;++idx) expand_awq_panel(w,zeros,scales,out,n,k);
    for(idx=n/4*32-1;idx>=0;--idx) awq_panel_gemv(x,w,zeros,scales,y,n,k);
}
"""
    path = tmp_path / "panel.so"
    subprocess.run([compiler, "-x", "c++", "-std=c++17", "-O2", "-fno-strict-aliasing",
                    f"-DAWQ_GROUP={group}", "-shared", "-fPIC", "-o", path, "-"],
                   input=src, text=True, check=True)
    run = ct.CDLL(str(path)).run
    run.argtypes = [ct.c_void_p]*9 + [ct.c_int]*2
    run.restype = None
    rng, n = np.random.default_rng(42), 24
    q = rng.integers(0, 2**32, (k, n//8), np.uint32)
    z = rng.integers(0, 2**32, (k//group, n//8), np.uint32)
    s = rng.integers(1, 16, (k//group, n)).astype(np.float16)/np.float16(32)
    w = np.empty((n//4, k//8, 4), np.uint32)
    zeros = np.empty((n//4, k//group, 4), np.uint8)
    scales = np.empty_like(zeros, dtype=np.float16)
    out = np.empty((n, k), np.float16)
    x = rng.integers(-3, 4, k).astype(np.float16)
    y = np.empty(n, np.float16)
    run(*(a.ctypes.data for a in (q,z,s,w,zeros,scales,out,x,y)), n, k)
    expected = native._dequant_awq(q, z, s).T
    def unpack(words):
        shifts = np.array([0, 16, 4, 20, 8, 24, 12, 28], dtype=np.uint32)
        return ((words[..., None] >> shifts) & 15).reshape(-1, n)

    codes = w.transpose(0, 2, 1).reshape(n, k//8)
    digits = (codes[..., None] >> np.arange(0, 32, 4, dtype=np.uint32)) & 15
    np.testing.assert_array_equal(digits.reshape(n, k), unpack(q).T)
    np.testing.assert_array_equal(zeros.transpose(1,0,2).reshape(-1, n), unpack(z))
    np.testing.assert_array_equal(scales.transpose(1,0,2).reshape(s.shape), s)
    np.testing.assert_array_equal(out, expected)
    np.testing.assert_array_equal(y, (expected @ x.astype(np.float32)).astype(np.float16))


def test_awq_fallback(tmp_path):
    assert not native._awq_panel(6, 128)
    cfg = _checkpoint(tmp_path, "awq")
    cfg = replace(cfg, group_size=3, shapes={"a.qweight": (15, 2)})
    with ExitStack() as stack:
        driver = MockDriver(stack)
        w = native._upload_awq(driver, cfg, "a.qweight", np.zeros((15, 2), np.int32))
        assert w == driver.uploads[-1].ctypes.data and not driver.ops
        weights = {"a.qweight": w, "a.qzeros": 1, "a.scales": 2}
        with closing(native.Episode(driver, cfg, weights, 8, 2, 16)) as ep:
            for t in (2, 1):
                ep._linear("a", 3, 4, t, 16, 15)
        assert [op[0] for op in driver.ops] == ["expand_awq", "gemm", "awq_gemv"]


def test_q4_panel():
    a = np.random.default_rng(12).normal(size=(12, 256)).astype(np.float16)
    codes, pairs = native._pack_panel(a)
    assert codes.shape == (3, 32, 4) and pairs.shape == (3, 4, 4)
    assert codes.flags.c_contiguous and pairs.flags.c_contiguous
    words = codes.transpose(0, 2, 1).reshape(12, -1)
    sb = pairs.transpose(0, 2, 1).copy().view(np.float16).reshape(12, 4, 2)
    np.testing.assert_array_equal(unpack_q4_g64(words, sb[..., 0], sb[..., 1]),
                                  unpack_q4_g64(*pack_q4_g64(a)))


@pytest.mark.parametrize("fault", ["duplicate", "dtype", "shape", "gap", "size", "trailing", "path",
                                    "missing", "offset_type", "truncated", "length"])
def test_invalid_safetensors(tmp_path, fault):
    info = dict(dtype="F16", shape=[2], data_offsets=[0, 4])
    info.update({"dtype": dict(dtype="I32"), "shape": dict(shape=[1, 2]), "gap": dict(data_offsets=[1, 5]),
                 "size": dict(data_offsets=[0, 3]), "offset_type": dict(data_offsets=[False, 4])}.get(fault, {}))
    header = json.dumps({"w": info}).encode()
    if fault == "duplicate":
        header = b'{"w":{},' + header[1:]
    elif fault == "path":
        (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"w":"../a.safetensors"}}')
    elif fault == "missing":
        header = b"{}"
    size = len(header) if fault != "length" else 100_000_001
    data = bytes({"trailing": 5, "truncated": 3, "missing": 0}.get(fault, 4))
    (tmp_path / "a.safetensors").write_bytes(struct.pack("<Q", size) + header + data)
    with pytest.raises(ValueError):
        native._shards(tmp_path, {"w": (2,)})
