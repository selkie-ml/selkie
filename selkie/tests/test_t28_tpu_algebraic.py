"""CPU interpretation and offline TPU export for certified dead-work removal."""
from dataclasses import replace
from functools import partial
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from selkie import models, numpy_ref
from selkie.backends.tpu_pallas import stage_remote as stage
from selkie.backends.tpu_pallas.algebraic_lower import (
    emit_algebraic, pack_bound_shortlist, verify_plan_digest_parity,
)
from selkie.backends.tpu_pallas.emit import emit
from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import chunked_gated_deltanet
from selkie.backends.tpu_pallas.kernels.primitives import _bodies, audit_mosaic_jaxpr, lower_to_tpu_mlir
from selkie.backends.tpu_pallas.kernels.shortlist_w8a8 import pack_shortlist_ids_strict, shortlist_w8a8
from selkie.backends.tpu_pallas.kernels.sparse_indexer_attn import pack_sparse_kv, sparse_indexer_attn
from selkie.backends.tpu_pallas.kernels.w8a8_dense import w8a8_dense
from selkie.contracts import VerificationError
from selkie.dsl import AlgebraicRuleId as Rule
from selkie.lower import execution_plan as ep
from selkie.models.qwen4 import Qwen4Config
from selkie.numeric import bf16_fence_np, fwht128_sign

ARCHES = ("v5e", "v6e")


def _export(fn, args, arch, launches):
    audit = audit_mosaic_jaxpr(fn, *args)
    assert audit["launches"] == launches
    module = lower_to_tpu_mlir(fn, *args, tpu_arch=arch)
    assert module.count("@tpu_custom_call") == launches
    return module


@pytest.mark.parametrize("bad", [
    -0.5, 1.5, True, False, -1, 17, 18, 2**31, 2**32 + 7, np.uint64(2**32 + 7),
    float(2**32 + 7), np.inf, -np.inf, np.nan, 1j, "1", b"1", object(),
])
def test_pack_rejects_before_narrowing(bad):
    with pytest.raises(VerificationError):
        pack_shortlist_ids_strict(np.array([bad]), np.array([0], np.int32), 17, 64)


@pytest.mark.parametrize("bad", [2**32 + 3, -2, 2**32])
def test_pack_rejects_masked_static(bad):
    static = np.ma.array([bad, 1], mask=[True, False])
    with pytest.raises(VerificationError):
        pack_shortlist_ids_strict(static, np.zeros(1, np.int32), 17, 64)


def test_pack_rejects_masked_fifo():
    fifo = np.ma.array([2, 1], dtype=np.int32, mask=[True, False])
    with pytest.raises(VerificationError):
        pack_shortlist_ids_strict(np.array([1]), fifo, 17, 64)


@pytest.mark.parametrize("dtype", ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8"])
def test_pack_exact_domain_and_fifo(dtype):
    fifo = np.array([0, -2**31, 1, 17, 18, 2**31 - 1], np.int32)
    ids = pack_shortlist_ids_strict(np.array([0, 16], dtype), fifo, 17, 64)
    assert ids.dtype == np.int32
    np.testing.assert_array_equal(ids[:8], [0, 16, -1, -1, 0, 16, -1, -1])
    assert (ids[8:] == -1).all()


def test_pack_wide_boundary():
    fifo = np.zeros(0, np.int32)
    pack = partial(pack_shortlist_ids_strict, fifo=fifo, bucket_n=64)
    assert pack(np.array([2**24], "f4"), vocab=2**24 + 1)[0] == 2**24
    assert pack(np.array([2**31 - 1], "u8"), vocab=2**31)[0] == 2**31 - 1
    with pytest.raises(VerificationError):
        pack(np.array([0]), vocab=2**31 + 1)
    with pytest.raises(VerificationError):
        pack(np.array([2**31]), vocab=2**31)
    with pytest.raises(VerificationError):
        pack_shortlist_ids_strict(np.array([1]), fifo.astype("i8"), 17, 64)
    with pytest.raises(VerificationError):
        pack_shortlist_ids_strict(np.array([1]), fifo, 17, 128)


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("m", [17, 129])
def test_final_state_elides_query_and_history(arch, m):
    rng = np.random.default_rng(18)
    shapes = [(1, 2, 12, 16), (1, m, 1, 16), (1, m, 1, 16), (1, m, 2, 12)]
    state, q, k, v = (rng.normal(0, .125, shape).astype("f") for shape in shapes)
    decay = np.full((1, m, 2), -.05, "f")
    decay[:, 3] = -np.inf
    args = state, q, k, v, decay, np.full_like(decay, .5)
    binding = ep.FinalStateBinding(Rule.FINAL_STATE.value, "state", "journal", state.nbytes,
                                   True, (m-1)*state.nbytes)
    compact = emit_algebraic(binding, arch=arch, final_state_only=True)
    full = partial(chunked_gated_deltanet, arch=arch)
    history = (1, 2, (m+63)//64, 64, 128)
    for fn, has_history in ((full, True), (compact, False)):
        graph = jax.make_jaxpr(fn)(*args).jaxpr
        call, = (eq for eq in graph.eqns if eq.primitive.name == "pallas_call")
        assert (history in [v.aval.shape for v in call.outvars]) == has_history
        module = _export(fn, args, arch, 1)
        result, = (line.rsplit(" -> ", 1)[1] for line in module.splitlines()
                   if "@tpu_custom_call" in line)
        assert (f"1x2x{history[2]}x64x128xf32" in result) == has_history
    expected = full(*args, interpret=True)[1]
    q.fill(np.nan)
    y, actual = emit_algebraic(binding, arch=arch, interpret=True, final_state_only=True)(*args)
    assert y is None and np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5, equal_nan=False)
    with pytest.raises(VerificationError):
        emit_algebraic(replace(binding, chain_only=False))


def _attention(lengths):
    rng = np.random.default_rng(34)
    b, m = lengths.shape
    shapes = [(b, m, 2, 512), (b, 24, 1, 256), (b, 24, 1, 256),
              (b, m, 4, 128), (b, 6, 128)]
    return (*(rng.normal(0, .3, shape).astype("f") for shape in shapes), lengths)


def _poison(args):
    q, k, v, i, keys, lengths = (a.copy() for a in args)
    q[lengths == 0] = np.nan
    i[lengths <= 8] = np.inf
    end = lengths.max(axis=1, keepdims=True)
    dead = np.arange(k.shape[1]) >= end
    k[dead], v[dead] = np.inf, np.nan
    keys[np.arange(keys.shape[1]) >= np.where(end > 8, end // 4, 0)] = np.nan
    return q, k, v, i, keys, lengths


def _same(actual, expected):
    out, ids = actual
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out, expected[0], rtol=1e-4, atol=1e-5, equal_nan=False)
    np.testing.assert_array_equal(ids, expected[1])


def _check_shortlist(actual, expected):
    scores, ids = map(np.asarray, actual)
    np.testing.assert_array_equal(ids, expected[1])
    valid = ids >= 0
    assert np.isneginf(scores[:, ~valid]).all() and np.isfinite(scores[:, valid]).all()
    np.testing.assert_allclose(scores[:, valid], expected[0][:, valid], rtol=0, atol=1e-4)


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("prefix", [0, 4])
def test_under_budget_omits_all_index_work(arch, prefix):
    args = _attention(np.array([[1, 2, 3, 0], [1, 2, 3, 4]], "i4") + prefix)
    expected = sparse_indexer_attn(*args, budget=8, arch=arch, interpret=True)
    poisoned = _poison(args)
    fn = emit("sparse_indexer_attn", arch=arch, budget=8, prefix=prefix)
    module = _export(fn, poisoned, arch, 1)
    assert "top_k" not in module and "sparse_kv_gather" not in module
    q, k, v, _, _, lengths = poisoned
    binding = ep.IndexBudgetBinding(Rule.INDEX_BUDGET.value, "q", "index", 0,
                                    8, 8-prefix, 0, True, 0)
    call = emit_algebraic(binding, arch=arch, interpret=True)
    _same(call(*poisoned), expected)
    _same(call(q, pack_sparse_kv(k, v), None, None, None, lengths), expected)


@pytest.mark.parametrize("arch", ARCHES)
def test_compact_ranking_static_runtime_lengths(arch):
    prefix = 5
    lengths = np.array([[6, 7, 8, 9, 9, 11, 12, 0], [5, 7, 8, 8, 9, 0, 0, 0]], "i4")
    args = _attention(lengths)
    binding = ep.IndexBudgetBinding(Rule.INDEX_BUDGET.value, "q", "index", 5120,
                                    8, 3, 5, False, 0b11111000)
    fn = emit_algebraic(binding, arch=arch, prefix=prefix)
    _export(fn, args, arch, 3)
    graph = jax.make_jaxpr(fn)(*args).jaxpr
    gather, = (e for body in _bodies(graph) for e in body.eqns if e.primitive.name == "pallas_call"
               and e.params["name"] == "sparse_gathered_attn")
    assert gather.params["grid_mapping"].grid[1] == binding.active_rows
    run = jax.jit(emit_algebraic(binding, prefix=prefix, arch=arch, interpret=True))
    baseline = jax.jit(partial(sparse_indexer_attn, budget=8, arch=arch, interpret=True))
    for runtime in (lengths, lengths[::-1].copy(), np.zeros_like(lengths)):
        clean = (*args[:-1], runtime)
        _same(run(*_poison(clean)), baseline(*clean))
    assert run._cache_size() == 1
    q, k, v, iq, ik, lengths = _poison(args)
    _same(sparse_indexer_attn(q, k, v, iq[:, 3:], ik, lengths, prefix=prefix,
                             budget=8, arch=arch, interpret=True), baseline(*args))
    for bad in (dict(zero_dispatch=True), dict(demand_mask=0b11110100), dict(active_rows=6),
                dict(capacity=0)):
        with pytest.raises(VerificationError):
            emit_algebraic(replace(binding, **bad))


@pytest.mark.parametrize("arch", ARCHES)
def test_multi_tile_dense_prefix_matches_ranked_layout(arch):
    rng = np.random.default_rng(57)
    budget, m = 2048, 18
    prefix = budget - 16
    s = prefix + m
    shapes = [(1, m, 2, 512), (1, s, 1, 256), (1, s, 1, 256),
              (1, m, 4, 128), (1, s // 4, 128)]
    lengths = np.arange(prefix+1, s+1, dtype=np.int32)[None, :]
    args = (*(rng.standard_normal(shape, dtype=np.float32)*.05 for shape in shapes), lengths)
    run = partial(sparse_indexer_attn, budget=budget, arch=arch, interpret=True)
    expected = jax.jit(run)(*args)
    actual = jax.jit(partial(run, prefix=prefix))(*args)
    _same(actual, expected)


def test_observable_subwindow_masks_undemanded_rows():
    args = _attention(np.array([[7, 8, 9, 10, 11]], "i4"))
    expected, ids = map(np.array, sparse_indexer_attn(*args, budget=8, interpret=True))
    binding = ep.IndexBudgetBinding(Rule.INDEX_BUDGET.value, "q", "index", 1024,
                                    8, 3, 1, False, 0b01000)
    args[0][:, [2, 4]] = args[3][:, [2, 4]] = np.nan
    args[-1][:, 2] = 8  # A forged length must not resurrect a gap in certified demand.
    expected[:, [2, 4]], ids[:, [2, 4]] = 0, -1
    message = "prefix is required to reconstruct the dense budget cutoff when zero_dispatch is False"
    with pytest.raises(ValueError, match=message):
        emit_algebraic(binding, interpret=True)
    with pytest.raises(ValueError, match=message):
        sparse_indexer_attn(*args, index_budget=binding, interpret=True)
    actual = emit_algebraic(binding, prefix=6, interpret=True)(*args)
    _same(actual, (expected, ids))
    assert (actual[0][:, [2, 4]] == 0).all() and (actual[1][:, [2, 4]] == -1).all()
    with pytest.raises(VerificationError):
        emit_algebraic(binding, prefix=0, interpret=True)(*args)


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("rot,cap,n", [(False, 0., 5), (False, 3., 65), (True, 0., 65), (True, 3., 5)])
def test_shortlist_dense_oracle_and_poison(arch, rot, cap, n):
    rng = np.random.default_rng(192)
    vocab, k = 149, 256
    x = rng.normal(size=(3, k)).astype("f")
    if rot:
        x = jnp.asarray(x, jnp.bfloat16)
    w = rng.integers(-127, 128, size=(vocab, k), dtype=np.int8)
    sw = rng.uniform(.001, .01, vocab).astype("f")
    static = rng.integers(1, vocab, size=n).astype("f")
    fifo = np.array([0, 5, 5, vocab, vocab+1, -2**31], "i4")
    count = n + fifo.size
    bucket = ep.select_shortlist_bucket(count)
    binding = ep.ShortlistBinding(Rule.SHORTLIST_DOT.value, "head", "dots", 0,
                                  count, bucket, n, fifo.size, vocab)
    packed = pack_bound_shortlist(binding, static, fifo)
    with pytest.raises(VerificationError):
        pack_bound_shortlist(binding, static[:-1], fifo)
    ids = np.concatenate((static.astype("i4"), np.array([-1, 4, 4, vocab-1, -1, -1], "i4")))
    hidden = fwht128_sign(bf16_fence_np(x)) if rot else x
    dense = bf16_fence_np(numpy_ref._cap(numpy_ref._linear(hidden, (w, sw), "w8a8"), cap))
    expected = np.where(ids >= 0, dense[:, ids], -np.inf)
    dead = np.ones(vocab, bool)
    dead[ids[ids >= 0]] = False
    assert dead[0]
    w[dead], sw[dead] = -128, np.nan
    sw[0] = np.inf
    opts = dict(arch=arch, rot128=rot, softcap=cap)
    args = x, w, sw, packed
    with jax.default_matmul_precision("highest"):
        _export(emit_algebraic(binding, **opts), args, arch, 1)
        scores, actual = emit_algebraic(binding, **opts, interpret=True)(*args)
    _check_shortlist((scores, actual), (expected, ids))
    packed[count:] = 2**31 - 1
    scores, actual = shortlist_w8a8(*args, **opts, interpret=True)
    _check_shortlist((scores[:, :count], actual[:count]), (expected, ids))
    assert np.isneginf(scores[:, count:]).all() and (actual[count:] == -1).all()
    for bad in (dict(invalid_id=0), dict(invalid_score="0"), dict(preserve_duplicates=False),
                dict(capacity=64), dict(vocab=count)):
        with pytest.raises(VerificationError):
            emit_algebraic(replace(binding, **bad))


@pytest.mark.parametrize("arch", ARCHES)
def test_bucket_reuse_and_int32_accumulator(arch):
    x = np.full((2, 1152), -128, np.int8)
    w = np.full((67, x.shape[1]), -128, np.int8)
    x[0, -1] = w[1, -1] = -127
    ids = np.arange(1, 65, dtype="i4")
    oracle = x.astype("i4") @ w[ids].astype("i4").T
    assert oracle[0, 0] > 2**24 and oracle[0, 0] % 2
    dot = partial(w8a8_dense, arch=arch, tile_n=128)
    with jax.default_matmul_precision("highest"):
        _export(dot, (x, w[ids]), arch, 1)
        acc = dot(x, w[ids], interpret=True)
    assert acc.dtype == jnp.int32
    np.testing.assert_array_equal(acc, oracle)
    run = jax.jit(emit("shortlist_w8a8", arch=arch, interpret=True))
    for n in (1, 19, 64, 0):
        packed = pack_shortlist_ids_strict(ids[:n], np.empty(0, "i4"), 67, 64)
        scores, result = run(x.astype("f"), w, np.ones(67, "f"), packed)
        np.testing.assert_array_equal(result, packed)
        assert np.isfinite(scores[:, :n]).all() and np.isneginf(scores[:, n:]).all()
    assert run._cache_size() == 1

    # Pass a runtime scalar to the enclosing jit. Even forged in-range tail
    # IDs must be suppressed by count, independent of the host packer.
    bucket = jax.jit(emit("shortlist_w8a8", arch=arch, interpret=True, return_bucket=True))
    args = x.astype("f"), w, np.ones(67, "f"), ids

    def fixed_head(x, weights, scales, packed, count):
        return shortlist_w8a8(x, weights, scales, packed, count=count, return_bucket=True, arch=arch)

    _export(fixed_head, (*args, np.int32(19)), arch, 1)
    for n in (1, 19, 64):
        binding = ep.ShortlistBinding(Rule.SHORTLIST_DOT.value, "head", "dots", 0,
                                      n, 64, n, 0, 67)
        logical = emit_algebraic(binding, arch=arch, interpret=True)(*args)
        assert logical[0].shape == (2, n)
        np.testing.assert_array_equal(logical[1], ids[:n])
        for scores, result in (bucket(*args, count=n),
                               emit_algebraic(binding, arch=arch, interpret=True, return_bucket=True)(*args)):
            assert scores.shape == (2, 64) and result.shape == (64,)
            _check_shortlist((scores[:, :n], result[:n]), logical)
            assert np.isneginf(scores[:, n:]).all() and (result[n:] == -1).all()
    assert bucket._cache_size() == 1


def test_certified_shortlist_matches_reference_execution():
    from selkie.lower.algebraic_exposure import execute_shortlist_w8a8
    from selkie.tests.test_stage2_algebraic_lowering import _compile

    spec = models.shortlist_decoder()
    sliced, exposure = _compile(spec, 1, values=(("short_logits", 1),))
    witness = next(w for w in exposure.rewrites if w.rule_id is Rule.SHORTLIST_DOT)
    sn, rn, vocab = witness.dimensions
    rng = np.random.default_rng(71)
    static = rng.integers(1, vocab, sn).astype("f")
    fifo = np.zeros(rn, dtype=np.int32)
    fifo[:4] = [1 + int(static[0]), vocab, -1, vocab + 1]
    hidden = rng.standard_normal((1, 256), dtype=np.float32)
    codes = rng.integers(-127, 128, (vocab, 256), dtype=np.int8)
    scales = rng.uniform(.001, .01, vocab).astype("f")
    expected = execute_shortlist_w8a8(spec, sliced, witness, hidden, codes, scales, static, fifo)
    packed = pack_shortlist_ids_strict(static, fifo, vocab, ep.select_shortlist_bucket(sn + rn))
    actual = shortlist_w8a8(hidden, codes, scales, packed, count=sn + rn, rot128=True, interpret=True)
    _check_shortlist(actual, expected)


def test_plan_default_digest_and_certified_shrink():
    from selkie.tests.test_stage2_algebraic_lowering import _compile
    from selkie.tests.test_stage3_real_exact_train import _physical_tape

    spec = models.qwen4_35b_a3b(Qwen4Config.tiny(layers=1, max_len=128))
    sliced, exposure = _compile(spec, 64, chain_only=True)
    w = next(w for w in exposure.rewrites if w.rule_id is Rule.FINAL_STATE)
    size = dict(sliced.allocations)[w.slot]
    dense, default, compact = (_physical_tape(spec, w.slot, n) for n in (size, size, w.capacity))
    verify = partial(verify_plan_digest_parity, dense, sliced_plan=sliced, exposure=exposure)
    binding, = verify(default, compact)
    assert "final_state_only" not in emit("chunked_gated_deltanet").keywords
    assert "final_state_only" not in emit_algebraic(binding).keywords
    assert emit_algebraic(binding, final_state_only=True).keywords["final_state_only"] is True
    assert dense.plan_digest == default.plan_digest != compact.plan_digest
    with pytest.raises(VerificationError):
        verify(compact, compact)
    with pytest.raises(VerificationError):
        verify(default, replace(compact, plan_digest=dense.plan_digest))


def test_teardown_includes_algebraic_wipes_and_fails_on_missing_or_bad_evidence():
    from selkie.backends.tpu_pallas import real_model_cert as cert

    ctx = cert._Run("v6e", None, True, True, 1, 0, True)
    wipe = dict(buffers_registered=1, buffers_wiped=1, bytes_wiped=64, host_buffers_wiped=1,
                host_bytes_wiped=4, passed=True, pointer_verified=True, all_deleted=True, verify_zero_u64=0)
    serving = {name: dict(wipes=[wipe], host_verify_zero_u64=0,
                          canary=dict(passed=True, exact=True, leak_bytes=0))
               for name in ("llama", "hybrid")}
    algebraic = {name: dict(wipes=[wipe.copy()])
                 for name in ("final_state", "index_budget", "shortlist_dot")}
    report = {}
    cert._teardown(ctx, report, serving, algebraic=algebraic)
    total = report["wipe"]
    assert total["algebraic_wipe_count"] == 3 and total["wipe_count"] == 5
    assert total["bytes_wiped"] == 320 and total["host_bytes_wiped"] == 20
    for evidence in ([dict(wipe, verify_zero_u64=1)], []):
        algebraic["index_budget"]["wipes"] = evidence
        with pytest.raises(RuntimeError, match="teardown"):
            cert._teardown(ctx, report, serving, algebraic=algebraic)
        assert not report["wipe"]["passed"]


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires RAM staging")
def test_standalone_algebraic_cert():
    paths, data = stage.pack_selkie_tarball_bytes(stage._ROOT)
    assert paths == sorted(set(stage._EXPLICIT_ALLOWLIST)) == list(stage._EXPLICIT_ALLOWLIST)
    assert {"selkie/lower/execution_plan.py", "selkie/backends/tpu_pallas/algebraic_lower.py",
            "selkie/backends/tpu_pallas/kernels/shortlist_w8a8.py"} <= set(paths)
    assert not any("/tests/" in p or p.endswith("/stage_remote.py") for p in paths)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            assert sorted(archive.getnames()) == paths
            archive.extractall(root, filter="data")
        cwd = Path(root) / "selkie/backends/tpu_pallas/standalone"
        out = Path(root) / "summary.json"
        env = dict(os.environ, PYTHONPATH=str(Path(jax.__file__).resolve().parents[1]),
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", TMPDIR=root,
                   OPENBLAS_NUM_THREADS="1", JAX_PLATFORMS="cpu")
        subprocess.run([sys.executable, "-B", "-c",
                        "from pathlib import Path\n"
                        "from selkie.backends.tpu_pallas import algebraic_lower as lower\n"
                        "assert Path(lower.__file__).parent == Path.cwd().parent"],
                       env=env, cwd=cwd, check=True, timeout=30)
        run = subprocess.run([sys.executable, "-B", "-m", "selkie.backends.tpu_pallas.real_model_cert",
                              "--mode", "interpret", "--quick", "--allow-non-ram-out",
                              "--abba-iters", "1", "--abba-warmup", "0", "--skip-xprof",
                              "--out", str(out)], env=env, cwd=cwd, capture_output=True,
                             text=True, timeout=300)
        assert out.is_file(), run.stderr
        receipt = json.loads(out.read_text())
        assert run.returncode == 0, (run.stderr, receipt["failure_reasons"])
        section = receipt["algebraic_dead_work"]
        assert receipt["verdict"] == section["verdict"] == "✓"
        wipes = []
        for key in ("final_state", "index_budget", "shortlist_dot"):
            row = section[key]
            assert row["verdict"] == "✓" and row["max_abs_err"] <= row["tol_abs"] == 1e-4
            assert np.shape(row["abba_ms"]) == (1, 4)
            assert all(w["passed"] and w["all_deleted"] for w in row["wipes"])
            wipes.extend(row["wipes"])
        total = receipt["static_isolation"]["wipe"]
        assert total["passed"] and total["algebraic_wipe_count"] == len(wipes) == 15
        assert total["wipe_count"] > len(wipes)
        assert total["bytes_wiped"] > sum(w["bytes_wiped"] for w in wipes)
        assert section["shortlist_dot"]["poison_leaks"] == 0
