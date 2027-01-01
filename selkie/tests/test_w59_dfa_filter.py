import sys

import numpy as np
import pytest

from selkie.jit import _native
from selkie.jit.dfa_filter import DfaFilter
from selkie.serve.dfa_sampling import sample_dfa_token
from selkie.serve.engine import sample_next_token
from tools.w59 import spec


@pytest.mark.parametrize("ranges,span", [(64, 96), (64, 256), (128, 1)])
@pytest.mark.parametrize("native", [False, True])
def test_full_table(ranges, span, native, monkeypatch):
    lib = spec.build_standalone_mock() if native else None
    monkeypatch.setattr(_native, "load_native", lambda: lib)
    v = 151936
    t = np.full((12, v), -1, np.int32)
    tokens = np.arange(v, dtype=np.uint32)
    logits = np.random.default_rng(59).standard_normal(v, dtype=np.float32)
    for s in range(12):
        for j in range(ranges):
            lo = j*(v//ranges) + 17*s
            t[s, lo:lo+span] = (s+1) % 12
    with DfaFilter.from_transitions(t, tokens) as grammar:
        assert not grammar.oversized
        for s in range(12):
            expected = np.flatnonzero(t[s, tokens] >= 0)
            ids, meta, bits, plan = grammar._cache[s]
            assert (plan is not None) == native
            assert not any(a.flags.writeable for a in (ids, meta, bits))
            assert tuple(meta[:2]) == (v, ranges)
            assert expected.size == ranges*span
            np.testing.assert_array_equal(np.unpackbits(bits, bitorder="little"), t[s] >= 0)
            np.testing.assert_array_equal(grammar.legal_ids(s), expected)
            out = np.empty(len(ids), np.float32)
            assert grammar.filter(s, logits, out=out) is out
            np.testing.assert_array_equal(out, logits[expected])
            assert grammar.advance(s, expected[-1]) == (s+1) % 12
    with pytest.raises(RuntimeError):
        grammar.legal_ids(0)


@pytest.mark.parametrize("budget", [1, 64 << 20])
def test_sampling_and_empty(budget):
    t = np.array([[1, -1, 0], [-1, -1, -1]], np.int32)
    classes = np.arange(333) % 3
    row = np.random.default_rng(4).standard_normal(333)
    ids = np.flatnonzero(t[0, classes] != -1)
    with DfaFilter.from_transitions(t, classes, max_plan_bytes=budget) as g:
        assert g.oversized == (budget == 1)
        assert not g.legal_ids(1).size and not g.filter(1, row).size
        with pytest.raises(ValueError, match="no legal"):
            sample_dfa_token(row, g, 1)
        for temp, p, k in ((0, 1, 0), (.8, 1, 0), (1, .8, 0), (.7, .95, 50), (1, 1, 1)):
            kw = dict(temperature=temp, top_p=p, top_k=k)
            left = np.random.default_rng(23)
            right = np.random.default_rng(23)
            for _ in range(5):
                i = sample_next_token(row[ids], rng=left, **kw)
                assert sample_dfa_token(row, g, 0, rng=right, **kw) == (ids[i], t[0, classes[ids[i]]])
        for bad in (np.nan, np.inf, -np.inf):
            row[1] = bad  # an illegal token must still fail the full-row check
            with pytest.raises(ValueError, match="finite"):
                sample_dfa_token(row, g, 0)


def test_invalid_inputs():
    t = np.array([[0, -1]], np.int32)
    c = np.array([1, 0])
    for a, b in ((t.astype(float), c), (t, c.astype(float)), (t, c+1), (t, c-1),
                 (t+1, c), (t[:, ::-1], c), (t, c[::-1]), (t, c[None])):
        with pytest.raises(ValueError):
            DfaFilter.from_transitions(a, b)
    with pytest.raises(ValueError):
        DfaFilter.from_transitions(t, c, reject=0)
    with DfaFilter.from_transitions(t, c) as g:
        for row in ([1], [[1, 2]], [1j, 2], ["a", "b"]):
            with pytest.raises(ValueError):
                g.filter(0, row)
        with pytest.raises(ValueError):
            g.advance(0, -1)
        with pytest.raises(ValueError):
            g.legal_ids(1)


def test_native_rejects_bad_ranges(monkeypatch):
    monkeypatch.setattr(_native, "load_native", spec.build_standalone_mock)
    for meta in ([4, 1, 0, 5], [4, 1, 2, 1], [4, 2, 0, 3, 1, 4], [4, 1]):
        with pytest.raises(ValueError):
            _native.Plan.create(_native.DFA, meta=np.array(meta, np.uint32))
    assert not {"torch", "mlx", "jax"}.intersection(sys.modules)


def test_fragmented_native_and_borrowed_table(monkeypatch):
    monkeypatch.setattr(_native, "load_native", spec.build_standalone_mock)
    t = np.array([[0, -1]], np.int32)
    classes = np.arange(101, dtype=np.uint8) % 2
    x = np.arange(101, dtype=np.float32)
    for budget in (0, 1 << 20):
        with DfaFilter.from_transitions(t, classes, max_plan_bytes=budget) as g:
            assert np.shares_memory(g._classes, classes) == g.oversized
            assert np.shares_memory(g._t, t) == g.oversized
            np.testing.assert_array_equal(g.filter(0, x), x[::2])


def test_legal_ids_view_and_slot_budget():
    t = np.array([[-1, 0, 0]], np.int32)
    classes = np.array([0, 1, 2], np.uint32)
    row = np.array([10.0, 1.0, 2.0], np.float32)
    with DfaFilter.from_transitions(t, classes) as g:
        ids = g.legal_ids(0)
        assert ids is not g._cache[0][0]
        assert not ids.flags.writeable
        assert sample_dfa_token(row, g, 0) == (2, 0)
    big_t = np.zeros((16000, 1), np.int32)
    with DfaFilter.from_transitions(big_t, np.zeros(1, np.uint8)) as big:
        assert big.oversized
