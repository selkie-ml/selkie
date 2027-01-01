"""Ordered and explicitly quantized ragged gathers."""
import threading

import numpy as np
import pytest

from selkie.backends.cpu_sme import Contract58, CpuSmeRunner


def data(n=131, k=256):
    rng = np.random.default_rng(58)
    x = rng.normal(size=(8, k)).astype("f")
    ids = ((rng.zipf(1.2, (8, 4))-1) % 13).astype("i")
    words = rng.integers(0, 2**32, (13, n, k//8), dtype="I")
    scales = rng.uniform(.001, 1, (13, n, k//64)).astype("f")
    return x, ids, words, scales, rng.normal(size=scales.shape).astype("f")


@pytest.mark.parametrize("explicit", [False, True])
def test_q4_a8(explicit):
    r = CpuSmeRunner(4)
    x, ids, words, scales, bias = data()
    maximum = np.max(abs(x), axis=1)
    sx = maximum/np.float32(127)
    a = np.rint(x*(127/maximum)[:, None]).clip(-127, 127).astype("b")
    if explicit:
        a[:, ::3] = -128
    expected = np.zeros((*ids.shape, words.shape[1]), "f")
    for row, lane in np.ndindex(ids.shape):
        expert = ids[row, lane]
        q = (words[expert, ..., None] >> np.arange(0, 32, 4, dtype="I")) & 15
        q = q.astype("i").reshape(len(q), -1, 64)
        for g, values in enumerate(a[row].reshape(-1, 64)):
            d = np.sum(q[:, g]*values, axis=-1, dtype="i").astype("f")
            total = np.float32(np.sum(values, dtype="i"))
            expected[row, lane] += sx[row]*(scales[expert, :, g]*d + bias[expert, :, g]*total)
    for mode in ("static", "whole_lpt", "split_lpt"):
        got = r.moe_gemv_q4_g64(a if explicit else x, ids, words, scales, bias,
                                a8=True, sx=sx if explicit else None, scheduler=mode)
        assert got.tobytes() == expected.tobytes()
        assert r.last58["contract"] == Contract58.A8
    ordered = r.moe_gemv_q4_g64(x, ids, words, scales, bias)
    assert r.last58["contract"] == Contract58.ORDERED and not np.array_equal(ordered, got)


@pytest.mark.parametrize("n", [1, 63, 64, 65, 127, 128, 193])
def test_skew_and_tails(n):
    r = CpuSmeRunner(8)
    args = data(n)
    ref = r.moe_gemv_q4_g64(*args)
    for mode in ("whole_lpt", "split_lpt"):
        assert r.moe_gemv_q4_g64(*args, scheduler=mode).tobytes() == ref.tobytes()


def test_invalid_routes_and_parameters():
    r = CpuSmeRunner()
    x, ids, words, scales, bias = data()
    out = np.empty((*ids.shape, words.shape[1]), "f")
    for bad in (-1, len(words)):
        ids[0, 0] = bad
        with pytest.raises(ValueError):
            r.ext.moe(0, x, ids, words, scales, bias, None, out, 4, False, 2)
    ids.fill(0)
    with pytest.raises(ValueError):
        r.ext.moe(0, x, ids, words[:0], scales[:0], None, None, out, 1)
    for bad in (0, -1, np.inf, np.nan):
        scales[0, 0, 0] = bad
        with pytest.raises(ValueError):
            r.moe_gemv_q4_g64(x, ids, words, scales, a8=True)


def test_owned_routes_during_execution():
    r = CpuSmeRunner(4)
    x, ids, words, scales, bias = data(257)
    ids.fill(0)
    reference = r.moe_gemv_q4_g64(x, ids, words, scales, bias)
    stop = threading.Event()

    def mutate():
        while not stop.is_set():
            ids.fill(-1)
            ids.fill(0)

    writer = threading.Thread(target=mutate)
    writer.start()
    try:
        out = np.empty_like(reference)
        for _ in range(30):
            try:
                r.ext.moe(0, x, ids, words, scales, bias, None, out, 4, False, 2)
            except ValueError as err:
                assert "expert" in str(err)
            else:
                assert out.tobytes() == reference.tobytes()
    finally:
        stop.set()
        writer.join()


@pytest.mark.parametrize("kind", ["nvfp4", "w8a8"])
def test_other_ragged_formats(kind):
    r = CpuSmeRunner(6)
    x, ids, words, _, _ = data(129)
    if kind == "nvfp4":
        fn = r.moe_gemv_nvfp4
        args = (x, ids, words, np.full((13, 129, 16), 64, "B"))
    else:
        fn = r.moe_gemv_w8a8
        args = (x, ids, np.full((13, 129, 256), -128, "b"), np.ones((13, 129), "f"))
    expected = fn(*args)
    for mode in ("whole_lpt", "split_lpt"):
        assert fn(*args, scheduler=mode).tobytes() == expected.tobytes()
