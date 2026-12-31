"""Offline sparse kernel, visibility, numerical reference and binding checks."""
from contextlib import contextmanager
import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cuda_cute import emit, real_decode, sparse_bench as bench
from selkie.lower.execution_plan import resolve_index_budget_window
from selkie.numpy_ref import ref_sparse_indexer_indices


@pytest.mark.parametrize("width", [128, 256])
def test_striped_qwen_source_and_geometry(width):
    source = emit.emit_qwen4_kernels("sm89")
    kernel = f"selkie_sparse_indexer_attention_d{width}"
    baseline = f"selkie_sparse_indexer_attention_baseline_d{width}"
    body = source.split(f"void {kernel}(", 1)[1].split("\n}", 1)[0]
    reference = source.split(f"void {baseline}(", 1)[1].split("\n}", 1)[0]
    assert "pos + 1 <= budget" in body
    bypass, rank = body.split("} else {", 1)
    assert "chosen[i] = i" in bypass and "positions[i] = i" in bypass
    assert not any(s in bypass for s in ("scores[", "scores +=", "score_device(", "topk_device("))
    ops = ("i = warp; i < count; i += warps", "sparse_index_score_device", "__syncthreads();",
           "if (warp == 0)", "sparse_index_select_device", "__syncthreads();",
           "i = warp; i < h; i += warps", "i/(h/kv)", "sparse_gqa_gather_device")
    for token in ops:
        assert token in rank
        rank = rank.split(token, 1)[1]
    assert "sparse_index_topk_device" in reference and "pos + 1 <= budget" not in reference
    assert "i = 0; i < h; ++i" in reference and "__syncthreads" not in reference
    assert emit.sparse_launch_geometry(4) == ((4, 1, 1), (256, 1, 1), 0)
    assert emit.sparse_launch_geometry(4, baseline=True) == ((4, 1, 1), (32, 1, 1), 0)


def test_full_visibility_skips_index_query_and_scratch(monkeypatch):
    torch = pytest.importorskip("torch")
    launches = []
    monkeypatch.setattr(real_decode, "compile_kernels", lambda *_: lambda *args: launches.append(args))
    op = SimpleNamespace(op=SimpleNamespace(value="SparseIndexerAttention"))
    m = 4
    xs = [torch.zeros(m, 8192), torch.zeros(m, 512), torch.zeros(m, 512), None, torch.zeros(m, 128)]
    weights = [(torch.zeros(256),), (torch.zeros(256),), None, (torch.zeros(128),)]
    a = dict(rope_dim=64, theta=1e7, budget=m)
    state = dict(pos=torch.arange(m), parents=torch.arange(m, dtype=torch.int32)-1)
    real_decode.qwen(op, xs, weights, a, state)
    assert len(launches) == m
    for i, (name, grid, threads, *args) in enumerate(launches):
        assert name == "selkie_sparse_indexer_attention_d256" and grid == 1
        assert threads == emit.SPARSE_THREADS and args[0] is args[6] is None
        assert args[-2:] == [i+1, m]


@pytest.mark.parametrize("length", [1, 3, 4, 7, 8, 9, 11, 12, 16, 23, 140, 143])
def test_selection_chronological_and_causal(length):
    scores = np.random.default_rng(length).integers(0, 4, size=(4, length//4)).astype(np.float32)
    scores[0].fill(0)
    if length > 15:
        scores[1, 0:4] = [2, 1, 3, 3]
        scores[2, 0:4] = [np.nan, -np.inf, np.inf, 0]
    blocks, tokens = bench._ids(scores, length, 8)
    for i, row in enumerate(scores):
        selected, expected = ref_sparse_indexer_indices(row, length, budget=8)
        np.testing.assert_array_equal(blocks[i], np.sort(selected))
        np.testing.assert_array_equal(tokens[i], np.sort(expected))
        assert np.all(np.diff(tokens[i]) > 0) and tokens[i, -1] < length
        if length % 4 or length <= 8:
            assert tokens[i, -1] == length - 1
    np.testing.assert_array_equal(blocks[0], np.arange(min(length//4, 2)))


def test_grouped_heads_and_gate_with_partial_tail():
    q = np.zeros((1, 4, 2), dtype=np.float32)
    k = np.zeros((1, 13, 2, 2), dtype=np.float32)
    v = np.arange(k.size, dtype=np.float32).reshape(k.shape)
    gate = np.broadcast_to(np.log([1., 3.]), q.shape)
    _, ids = bench._ids(np.array([[1, 5, 3]]), 13, 8)
    np.testing.assert_array_equal(ids[0], np.arange(4, 13))
    actual = bench._reference(q, k, v, gate, ids)
    expected = np.repeat(v[:, 4:].mean(1), 2, axis=1) * [0.5, 0.75]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


def test_index_window_and_checked_bindings():
    report = bench.binding_report()
    state, head, index = (report[key] for key in ("C.final_state", "A.shortlist_dot", "G.index_budget"))
    assert state["chain_only"] and state["dropped_intermediate_bytes"] > 0 and not state["executed"]
    assert head["count"] == head["static_n"] + head["ring_n"] == 34816
    assert head["bucket_n"] == 65536 and head["preserve_duplicates"] and not head["executed"]
    assert index["retained_query_allocation"] and index["demand_mask"] == 12
    assert (index["active_start"], index["active_rows"]) == (2, 2)
    rows = list(bench.cases())
    assert {r["batch"] for r in rows} == {1, 4}
    for batch in (1, 4):
        cases = [r for r in rows if r["batch"] == batch]
        assert {np.sign(r["length"]-r["budget"]) for r in cases} == {-1, 0, 1}
        assert any(r["ties"] and r["length"] % 4 and r["ranking_rows"] for r in cases)
        for row in cases:
            assert row["budget"] == index["budget"]
            window = resolve_index_budget_window(row["budget"], row["length"]-1, 1)
            assert row["full_visibility"] == window.zero_dispatch == (row["length"] <= row["budget"])
            assert row["ranking_rows"] == window.active_rows
            assert row["threads"] == row["warps"] * 32 and row["order"] == "ABBA"
    assert "cudaLaunchKernel" in bench._HOST and "cudaEventElapsedTime" in bench._HOST
    assert "torch" not in bench._HOST and "i%4 == 1 || i%4 == 2" in bench._HOST


@pytest.mark.parametrize("fail_wipe", [False, True])
def test_sparse_abi_and_cleanup(monkeypatch, fail_wipe):
    arrays = {}

    @contextmanager
    def fake_device(arch, values):
        assert arch == "sm89"
        arrays.update({a.ctypes.data: a for a in values})
        try:
            yield [ct.c_void_p(a.ctypes.data) for a in values]
        finally:
            arrays.clear()
            if fail_wipe:
                raise RuntimeError("dirty allocation")

    def launch(stream, a, b, batch, threads, repeats, times):
        assert stream is None and (batch, threads, repeats) == (2, 256, 1)
        for arm in (a, b):
            iq, blocks, q, k, v, gate, scratch, ids, pos, out = (
                arrays[ct.c_void_p.from_address(p).value] for p in arm[:10])
            assert [ct.c_int.from_address(p).value for p in arm[10:]] == [4, 128, 16, 2, 13, 8]
            scratch[:] = np.maximum(0., np.einsum('bhd,btd->bth', iq, blocks)).sum(-1)
            ids[:], pos[:] = bench._ids(scratch, 13, 8)
            out[:] = bench._reference(q, k, v, gate, pos)
        times[:] = [2., 1., 1., 2.]
        return 0

    monkeypatch.setattr(bench, "device_arrays", fake_device)
    monkeypatch.setattr(bench, "_library", lambda: SimpleNamespace(run_sparse_abba=launch))
    row = dict(batch=2, length=13, budget=8, threads=256, ties=True,
               full_visibility=False, max_abs_err_limit=1e-4)
    if fail_wipe:
        with pytest.raises(RuntimeError, match="dirty allocation"):
            bench.benchmark(row, True)
        assert not row["safety_checked"] and "verify_zero_u64" not in row
    else:
        bench.benchmark(row, True)
        assert row["safety_checked"] and row["selected_ids_match"] and row["residency_detached"]
        assert row["max_abs_err"] <= 1e-4 and row["speedup"] == 2 and row["nonfinite_count"] == 0
    assert not arrays
