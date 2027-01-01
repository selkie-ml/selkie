"""Exercise the native causal CUDA kernel body on a scalar host lane."""
import ctypes as ct
import shutil
import subprocess
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import pure_serve_engine as native, serve_adapter as cuda
from selkie.tests.test_zero_pytorch_serve import MockDriver


@pytest.fixture(scope="module")
def host_kernel(tmp_path_factory):
    # Compile the production online reduction and merge, changing only the lane
    # count and GPU intrinsics. This also checks the real query/cache strides.
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("host kernel check needs a C++ compiler")
    output = tmp_path_factory.mktemp("attention") / "attention.so"
    src = r"""
#include <algorithm>
#include <cmath>
using namespace std;
using B = float;
constexpr int D=8, LANES=1;
#define __global__
int idx;
int tid() { return idx; }
float warp_sum(float x) { return x; }
float rsqrtf(float x) { return 1.f/sqrtf(x); }
float __fsub_rn(float a,float b) { return a-b; }
float __fadd_rn(float a,float b) { return a+b; }
float __fmul_rn(float a,float b) { return a*b; }
""" + native._ATTENTION + r"""
extern "C" void run(float* q, float* k, float* v, float* out, float* parts,
                    int length, int heads, int kv, int cap, int splits) {
    int slot[2]={0,splits ? length-1 : 0};
    for(idx=0;idx<heads*(splits ? splits : length);idx++)
        attention(q,k,v,slot,out,parts,splits ? 1 : length,heads,kv,cap,splits);
    if(splits) for(idx=0;idx<heads;idx++) merge(parts,slot,out,heads,splits);
}
"""
    subprocess.run([compiler, "-x", "c++", "-std=c++17", "-O2", "-ffp-contract=off",
                    "-shared", "-fPIC", "-o", output, "-"], input=src, text=True, check=True)
    run = ct.CDLL(str(output)).run
    run.argtypes = [ct.c_void_p]*5 + [ct.c_int]*5
    run.restype = None

    def apply(query, keys, values, splits=0):
        length, heads, dim = query.shape
        kv, cap, _ = keys.shape
        actual = np.empty((1 if splits else length, heads, dim), np.float32)
        parts = np.full((splits, heads, dim+2), np.nan, np.float32)
        arrays = (query[-1:] if splits else query, keys, values, actual, parts)
        assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in arrays)
        run(*(a.ctypes.data for a in arrays), length, heads, kv, cap, splits)
        return actual
    return apply


def _inputs(groups, length, dtype="fp32"):
    rng = np.random.default_rng(31)

    def rand(shape):
        x = rng.standard_normal(shape, dtype=np.float32)
        return x if dtype == "fp32" else native._float32(native._cast(x, dtype == "bf16"))

    query = rand((length, 2*groups, 8))
    keys, values = (rand((2, length+7, 8)) for _ in range(2))
    keys[:, length:] = np.nan
    values[:, length:] = np.inf
    return query, keys, values


def _reference(query, keys, values):
    length, heads, dim = query.shape
    groups = heads // keys.shape[0]
    k, v = (np.repeat(a[:, :length], groups, 0).astype(np.float64) for a in (keys, values))
    scores = query.transpose(1, 0, 2) @ k.transpose(0, 2, 1) / np.sqrt(dim)
    scores[:, np.triu_indices(length, 1)[0], np.triu_indices(length, 1)[1]] = -np.inf
    p = np.exp(scores - scores.max(-1, keepdims=True))
    return ((p / p.sum(-1, keepdims=True)) @ v).transpose(1, 0, 2)


@pytest.mark.parametrize("groups", [1, 4, 8])
@pytest.mark.parametrize("length", [1, 17, 128])
@pytest.mark.parametrize("dtype", ["fp32", "bf16", "fp16"])
def test_prefill_matches_reference(host_kernel, groups, length, dtype):
    inputs = _inputs(groups, length, dtype)
    expected = _reference(*inputs)
    actual = host_kernel(*inputs)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    for splits in (1, 16, 32):
        np.testing.assert_allclose(host_kernel(*inputs, splits), expected[-1:], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("groups", [1, 4, 8])
def test_prefill_is_causal(host_kernel, groups):
    length, t = 17, 6
    query, keys, values = _inputs(groups, length)
    before = host_kernel(query, keys, values)
    keys[:, t+1:length] *= -1
    values[:, t+1:length] += 10
    after = host_kernel(query, keys, values)
    np.testing.assert_array_equal(before[:t+1], after[:t+1])
    assert not np.array_equal(before[t+1:], after[t+1:])


@pytest.mark.parametrize("groups", [1, 4, 8])
@pytest.mark.parametrize("length", [1, 17, 4096])
def test_prefill_dispatch(groups, length):
    driver = Mock()
    buffers = tuple(object() for _ in range(6))
    native._attention(driver, *buffers, length, 2*groups, 2, length+7, 0)
    driver.launch.assert_called_once_with("attention", (2*groups*length+3)//4, 128, buffers,
                                          (length, 2*groups, 2, length+7, 0))


@pytest.mark.parametrize("error", [RuntimeError("simulated CUDA out of memory"), TypeError("kernel error")])
def test_prefill_propagates_kernel_errors(error):
    driver = Mock()
    driver.launch.side_effect = error
    with pytest.raises(type(error), match=str(error)):
        native._attention(driver, *range(6), 17, 8, 2, 17, 0)
    driver.launch.assert_called_once()


@pytest.mark.parametrize("heads,kv_heads,end", [(3, 2, 17), (0, 2, 17), (4, 0, 17), (4, 2, 16)])
def test_invalid_prefill(heads, kv_heads, end):
    with pytest.raises(ValueError):
        native._attention(Mock(), *range(6), 17, heads, kv_heads, end, 0)


def test_forward_prefill_and_decode(tmp_path, monkeypatch):
    from selkie.tests.test_zero_pytorch_serve import _checkpoint
    from selkie.serve import Tokenizer

    cfg = _checkpoint(tmp_path, "bf16")
    monkeypatch.setattr(native, "Driver", MockDriver)
    tok = Tokenizer({"model": {"type": "BPE", "vocab": {str(i): i for i in range(16)}}})
    engine = cuda.create_serve_engine(tmp_path, max_model_len=8, tokenizer=tok)
    try:
        with engine.episode(3, 8) as session:
            driver = engine._driver
            assert session.forward([1, 2, 3], 0, Event()).shape == (16,)
            assert session.forward([4], 3, Event()).shape == (16,)
            calls = [(ptrs, dims) for name, ptrs, dims in driver.ops if name == "attention"]
            assert len(calls) == 2*cfg.layers
            for i in range(cfg.layers):
                pre, decode = calls[i], calls[cfg.layers+i]
                assert pre[0] == decode[0]
                assert pre[0][1] == session.buf["cache"] + 2*i*session.stride
                assert pre[0][2] == pre[0][1] + session.stride
                assert pre[1] == (3, 4, 2, 8, 0) and decode[1] == (1, 4, 2, 8, 8)
            before = list(driver.ops)
            with pytest.raises(ValueError, match="non-zero KV cache offset requires single-token decode"):
                session.forward([5, 6], 4)
            for ids, start in (([5, 6], -3), ([5], -1), ([], 0), ([5], 8), ([5]*9, 0)):
                with pytest.raises(ValueError, match="invalid KV cache range"):
                    session.forward(ids, start)
            assert driver.ops == before and driver.replays == [(4, 3)]
            assert session.forward([5], 7).shape == (16,)
            assert driver.replays[-1] == (5, 7)
    finally:
        engine.close()
