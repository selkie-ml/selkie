"""CPU checks of certified physical ownership, skipped work and observable outputs."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from selkie import models, numpy_ref as ref
from selkie.backends.metal4_nax import qwen4_engine as engine
from selkie.contracts import VerificationError
from selkie.dsl import (
    AlgebraicExposurePolicy as Policy, AlgebraicRuleId as Rule,
    ObservableContract, algebraic_certificate_digest,
)
from selkie.lower import algebraic_exposure as exposure, execution_plan as ep
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.models.qwen4 import Qwen4Config, qwen4_mtp
from selkie.numeric import bf16_fence_np
from selkie.tests.test_stage3_real_exact_train import _physical_tape


def _compile(spec, n, *, prefix=0, values=(), chain_only=False):
    contract = ObservableContract("prefill_for_decode", n, prefix=prefix, values=values,
                                  finite_scope="declared")
    sliced = specialize_causal_slice(spec, contract)
    policy = Policy(stage=2, chain_only=chain_only, indexed_loads=True)
    return sliced, exposure.expose_algebraic_dead_work(spec, sliced, policy)


def _apply(dense, sliced, cert, emitted):
    return ep.apply_algebraic_exposure_to_plan(
        dense, sliced, cert, _reconstruct=lambda *_: (dense, emitted))


def _forge(cert, **changes):
    changed = replace(cert, **changes)
    return replace(changed, witness_digest=algebraic_certificate_digest(changed))


def _rebuild(plan, *ops, slots=None, out_slot=None):
    steps = tuple(ep.EpochStep(i, False, ep.BarrierKind.NONE, (), (op,))
                  for i, op in enumerate(ops, start=len(plan.epochs)))
    return ep.build_execution_plan(
        plan.bucket_m, plan.slots if slots is None else slots, plan.epochs + steps,
        plan.kernels, physical=plan.physical, rcb_slot=plan.rcb_slot,
        out_slot=plan.out_slot if out_slot is None else out_slot)


def test_final_state_claim_shrinks_only_the_chain_journal():
    spec = models.qwen4_35b_a3b(Qwen4Config.tiny(layers=1, max_len=128))
    sliced, cert = _compile(spec, 64, chain_only=True)
    journal = next(w for w in cert.rewrites if w.rule_id is Rule.FINAL_STATE)
    original = dict(sliced.allocations)[journal.slot]
    dense = _physical_tape(spec, journal.slot, original)
    small = _physical_tape(spec, journal.slot, journal.capacity)
    result = _apply(dense, sliced, cert, small)
    binding, = ep.algebraic_plan_bindings(dense, sliced, cert, result)
    assert binding.rule_id == Rule.FINAL_STATE.value and binding.chain_only
    assert binding.slot == journal.slot and binding.capacity == journal.capacity
    assert binding.dropped_intermediate_bytes == original - journal.capacity > 0
    assert result.slots[-1].slot_id in result.wipe_slots
    assert result.slots[-1].nbytes == journal.capacity

    no_chain = _forge(cert, policy=replace(cert.policy, chain_only=False))
    for bad in (no_chain, replace(cert, verified=False)):
        with pytest.raises(VerificationError):
            _apply(dense, sliced, bad, small)
    for size in (0, journal.capacity - 64):
        with pytest.raises(VerificationError):
            _apply(dense, sliced, cert, _physical_tape(spec, journal.slot, size))

    # Each tape independently verifies. Only the comparison reveals the illegal shrink.
    def relabel(tape, storage, name):
        slot = replace(tape.slots[-1], name=name, storage=storage,
                       wipe_on_exit=storage is not ep.StorageClass.WEIGHT_RO)
        output = slot.slot_id if storage is ep.StorageClass.CTRL_IO else tape.out_slot
        return _rebuild(tape, slots=(*tape.slots[:-1], slot), out_slot=output)

    for storage, name in ((ep.StorageClass.WEIGHT_RO, journal.slot),
                          (ep.StorageClass.CTRL_IO, journal.slot),
                          (ep.StorageClass.EPISODE_RW, journal.slot),
                          (ep.StorageClass.SCRATCH_TEMP, "unrelated")):
        before, after = relabel(dense, storage, name), relabel(small, storage, name)
        with pytest.raises(VerificationError):
            _apply(before, sliced, cert, after)

    # Removing the last writer is unsafe even if its slot is certified for shrinking.
    i = dense.slots[-1].slot_id
    init, write = ep.FillNode("init", i, 0, 64), ep.FillNode("write", i, 0, 64, 1)
    read = ep.CopyNode("publish", i, 0, dense.out_slot, 0, 64)
    before, stale = _rebuild(dense, init, write, read), _rebuild(small, init, read)
    with pytest.raises(VerificationError):
        _apply(before, sliced, cert, stale)
    full = _rebuild(dense, ep.FillNode("produce", i, 0, original), read)
    final = _rebuild(small, ep.FillNode("produce", i, 0, journal.capacity), read)
    assert _apply(full, sliced, cert, final) == final
    with pytest.raises(VerificationError):
        _apply(full, sliced, cert, _rebuild(small, ep.FillNode("produce", i, 0, 64), read))


def test_final_state_remap_preserves_the_last_dense_writer():
    spec = models.qwen4_35b_a3b(Qwen4Config.tiny(layers=1, max_len=128))
    sliced, cert = _compile(spec, 64, chain_only=True)
    journal = next(w for w in cert.rewrites if w.rule_id is Rule.FINAL_STATE)
    size, capacity = dict(sliced.allocations)[journal.slot], journal.capacity
    dense = _physical_tape(spec, journal.slot, size)
    small = _physical_tape(spec, journal.slot, capacity)
    i, tail = dense.slots[-1].slot_id, size - capacity
    init = ep.FillNode("init", i, 0, capacity)
    first = ep.FillNode("first", i, 0, 64, 1)
    rest = ep.FillNode("rest", i, 64, capacity - 64, 2)
    read = ep.CopyNode("publish", i, 0, dense.out_slot, 0, 64)
    before = _rebuild(dense, replace(init, nbytes=size), replace(first, offset=tail),
                      replace(rest, offset=tail + 64), replace(read, src_off=tail))
    compact = _rebuild(small, init, first, rest, read)
    assert _apply(before, sliced, cert, compact) == compact
    # All bytes are initialized even when the actual final producer disappears.
    for stale in (_rebuild(small, init, read), _rebuild(small, init, rest, read),
                  _rebuild(small, init, first, rest, replace(read, src_off=64))):
        with pytest.raises(VerificationError):
            _apply(before, sliced, cert, stale)


@pytest.mark.parametrize("length,tile", [(0, 32), (61, 64), (65, 32), (129, 64)])
def test_shortlist_source_and_cache(length, tile):
    from selkie.backends.metal4.shortlist_w8a8 import ShortlistW8A8Descriptor, emit_shortlist_w8a8_msl
    from selkie.tests.test_ragged_ms_spec import _check_metal_source

    desc = ShortlistW8A8Descriptor(length, 67, 3, 400, tile)
    full = replace(desc, shortlist_len=desc.bucket_n)
    assert desc.padding == desc.bucket_n - length >= 0
    assert desc.cache_key == full.cache_key
    source = emit_shortlist_w8a8_msl(desc)
    assert source == emit_shortlist_w8a8_msl(full)
    _check_metal_source(source)


def test_bucketed_shortlist_matches_certified_head():
    from selkie.backends.metal4.shortlist_w8a8 import ShortlistW8A8Descriptor, reference_shortlist_w8a8

    spec = models.shortlist_decoder()
    plan, cert = _compile(spec, 3, values=(("short_logits", 7),))
    w = next(r for r in cert.rewrites if r.rule_id == Rule.SHORTLIST_DOT)
    sn, rn, vocab = w.dimensions
    rng = np.random.default_rng(28)
    hidden = rng.standard_normal((3, 256), dtype=np.float32)

    class Checked(np.ndarray):
        def __getitem__(self, rows):
            assert np.all((rows >= 0) & (rows < vocab))
            return self.view(np.ndarray)[rows]

    # Overlapping rows provide distinct weights without a full vocabulary matrix.
    data = rng.integers(-128, 128, vocab + 255, dtype=np.int8)
    codes = np.lib.stride_tricks.sliding_window_view(data, 256).view(Checked)
    scales = np.linspace(.001, .1, vocab, dtype=np.float32).view(Checked)
    static = np.full(sn, 0, np.float32)
    fifo = np.zeros(rn, np.int32)
    for left, right in (([7, 7, 1, vocab - 1, 0], [8, 8, 0, -1, vocab + 1]),
                        ([0, vocab - 1], [0, vocab]), ([], [])):
        static.fill(0)
        fifo.fill(0)
        static[:len(left)], fifo[:len(right)] = left, right
        expected = exposure.execute_shortlist_w8a8(spec, plan, w, hidden, codes, scales, static, fifo)
        # Drop unused entries from the two fixed sections of the certified head
        # to exercise the same IDs at arbitrary runtime lengths.
        cols = np.r_[:len(left), sn:sn + len(right)]
        for a, b, ix in ((static, fifo, slice(None)), (static[:len(left)], fifo[:len(right)], cols)):
            desc = ShortlistW8A8Descriptor(len(a) + len(b), 256, 3, vocab)
            logits, ids = reference_shortlist_w8a8(desc, hidden, codes, scales, a, b, rot128=True)
            assert np.array_equal(ids, expected[1][ix])
            assert np.array_equal(logits, expected[0][:, ix])
    static.fill(0)
    fifo.fill(0)
    full_desc = ShortlistW8A8Descriptor(sn + rn, 256, 3, vocab)
    for bad in (-1, vocab, -0.5, 1.5):
        static[0] = bad
        with pytest.raises(VerificationError):
            exposure.execute_shortlist_w8a8(spec, plan, w, hidden, codes, scales, static, fifo)
        with pytest.raises(VerificationError):
            reference_shortlist_w8a8(full_desc, hidden, codes, scales, static, fifo, rot128=True)


@pytest.mark.parametrize("static", [
    np.array([3, -0.5, np.nan, np.inf, -np.inf, -1, 8], np.float32),
    np.array([3, 2**32 + 7, -(2**31), -(2**63), -1, 8], np.int64),
])
def test_shortlist_rejects_invalid_ids_before_weight_lookup(static):
    from selkie.backends.metal4.shortlist_w8a8 import ShortlistW8A8Descriptor, reference_shortlist_w8a8

    fifo = np.array([4, 6, 0, -1, 9, -(2**31)], np.int32)
    desc = ShortlistW8A8Descriptor(len(static) + len(fifo), 4, 1, 8)

    class FailOnLookup(np.ndarray):
        def __getitem__(self, rows):
            raise AssertionError("weights must not be indexed for invalid static IDs")

    hidden = np.ones((1, 4), np.float32)
    with np.errstate(invalid="raise", over="raise"):
        with pytest.raises(VerificationError):
            reference_shortlist_w8a8(
                desc, hidden,
                np.zeros((8, 4), np.int8).view(FailOnLookup),
                np.ones(8, np.float32).view(FailOnLookup),
                static, fifo,
            )

    class Checked(np.ndarray):
        def __getitem__(self, rows):
            np.testing.assert_array_equal(rows, [3, 3, 5])
            return self.view(np.ndarray)[rows]

    valid_static = np.array([3], np.int32)
    desc = ShortlistW8A8Descriptor(len(valid_static) + len(fifo), 4, 1, 8)
    codes = np.arange(8, dtype=np.int8)[:, None].repeat(4, axis=1).view(Checked)
    scales = np.ones(8, np.float32).view(Checked)
    with np.errstate(invalid="raise", over="raise"):
        scores, ids = reference_shortlist_w8a8(desc, hidden, codes, scales, valid_static, fifo)
    expected = np.array([3, 3, 5, -1, -1, -1, -1], np.int32)
    np.testing.assert_array_equal(ids, expected)
    assert np.isneginf(scores[:, expected == -1]).all()
    np.testing.assert_allclose(scores[0, :3], [12, 12, 20], rtol=5e-3)


WINDOWS = [(0, 8, 0), (4, 4, 0), (6, 2, 2), (9, 0, 4)]


@pytest.mark.parametrize("prefix,start,rows", WINDOWS)
def test_index_budget_preserves_static_query_buffer(prefix, start, rows):
    spec = qwen4_mtp(Qwen4Config.tiny(index_dim=32))
    # Make all four attention rows observable, including those under budget.
    sliced, cert = _compile(spec, 4, prefix=prefix, values=(("l0.attention", 0b1111),))
    slot = "ssa:l0.index_q"
    size = dict(sliced.allocations)[slot]
    dense = _physical_tape(spec, slot, size)
    result = _apply(dense, sliced, cert, dense)
    assert result.slots == dense.slots and result.wipe_slots == dense.wipe_slots
    assert ep.resolve_index_budget_window(8, prefix, 4) == (start, rows, rows == 0)
    bindings = ep.algebraic_plan_bindings(dense, sliced, cert, result)
    if start == 0:
        assert not bindings  # No dead work above budget.
        return
    binding, = bindings
    assert binding.rule_id == Rule.INDEX_BUDGET.value and binding.budget == 8
    assert (binding.active_start, binding.active_rows, binding.zero_dispatch) == (start, rows, rows == 0)
    assert binding.capacity == rows * 64 * 2
    if rows:
        for extent in (0, binding.capacity):
            with pytest.raises(VerificationError):
                _apply(dense, sliced, cert, _physical_tape(spec, slot, extent))
    else:
        removed = _physical_tape(spec, slot, 0)
        assert _apply(dense, sliced, cert, removed).slots == removed.slots


def test_index_budget_dispatch_intersects_observable_rows():
    spec = qwen4_mtp(Qwen4Config.tiny(index_dim=32))
    sliced, cert = _compile(spec, 4, prefix=6, values=(("l0.attention", 1),))
    slot = "ssa:l0.index_q"
    dense = _physical_tape(spec, slot, dict(sliced.allocations)[slot])
    result = _apply(dense, sliced, cert, dense)
    binding, = ep.algebraic_plan_bindings(dense, sliced, cert, result)
    assert binding.rule_id == Rule.INDEX_BUDGET.value and binding.budget == 8
    assert (binding.active_start, binding.active_rows, binding.zero_dispatch) == (3, 1, False)
    assert (binding.capacity, binding.demand_mask) == (128, 0b1000)

    sliced, cert = _compile(spec, 6, prefix=6, values=(("l0.attention", 5),))
    witness = next(w for w in cert.rewrites if w.rule_id is Rule.INDEX_BUDGET)
    assert witness.dimensions == (0b100100, 8)
    dense = _physical_tape(spec, slot, dict(sliced.allocations)[slot])
    with pytest.raises(VerificationError, match="unsupported index demand"):
        _apply(dense, sliced, cert, dense)


def test_surviving_output_copy_cannot_drop_or_redirect_query_read():
    spec = qwen4_mtp(Qwen4Config.tiny(index_dim=32))
    sliced, cert = _compile(spec, 4, prefix=6, values=(("l0.attention", 0b1111),))
    slot = "ssa:l0.index_q"
    tape = _physical_tape(spec, slot, dict(sliced.allocations)[slot])
    query = tape.slots[-1]
    init = ep.FillNode("init", query.slot_id, 0, query.nbytes)
    publish = ep.CopyNode("publish", query.slot_id, 3 * 128, tape.out_slot, 0, 64)
    dense = _rebuild(tape, init, publish)
    assert _apply(dense, sliced, cert, dense) == dense
    for op in (ep.FillNode("publish", tape.out_slot, 0, 64), replace(publish, src_off=2 * 128)):
        altered = _rebuild(tape, init, op)
        with pytest.raises(VerificationError):
            _apply(dense, sliced, cert, altered)


def test_shortlist_claim_binds_static_and_ring_rows():
    spec = models.shortlist_decoder(max_len=32)
    sliced, cert = _compile(spec, 4)
    head = next(w for w in cert.rewrites if w.rule_id is Rule.SHORTLIST_DOT)
    dense = _physical_tape(spec, head.slot, dict(sliced.allocations)[head.slot])
    compact = _physical_tape(spec, head.slot, 0)
    result = _apply(dense, sliced, cert, compact)
    binding, = ep.algebraic_plan_bindings(dense, sliced, cert, result)
    assert binding.rule_id == Rule.SHORTLIST_DOT.value
    assert (binding.static_n, binding.ring_n, binding.vocab) == head.dimensions
    assert binding.count == 32768 + 2048
    assert binding.bucket_n == ep.select_shortlist_bucket(binding.count) == 65536
    assert binding.preserve_duplicates and binding.invalid_id == -1 and binding.invalid_score == "-inf"
    for changes in (dict(capacity=64), dict(dimensions=(32767, 2049, spec.vocab))):
        forged = _forge(cert, rewrites=tuple(replace(w, **changes) if w is head else w
                                             for w in cert.rewrites))
        with pytest.raises(VerificationError):
            _apply(dense, sliced, forged, compact)
    slot = dense.slots[-1]
    alias = replace(slot, slot_id=slot.slot_id + 1, name=head.operand)
    ambiguous = _rebuild(dense, slots=(*dense.slots, alias))
    oversized = _physical_tape(spec, slot.name, slot.nbytes + 64)
    for bad in (compact, ambiguous, oversized):
        with pytest.raises(VerificationError):
            _apply(bad, sliced, cert, bad)


def test_delta_chain_outputs_and_final_state_without_journal():
    rng = np.random.default_rng(72)
    state = rng.standard_normal((2, 4, 5, 7), dtype=np.float32)
    rows = [rng.standard_normal((2, 4, *shape), dtype=np.float32)
            for shape in ((2, 7), (2, 7), (4, 5), (4,), (4,))]
    gains = [rng.standard_normal(4, dtype=np.float32) for _ in range(2)]
    args = (state, *rows, *gains)
    with patch.object(np, "empty_like", wraps=np.empty_like) as allocate:
        expected, journal = engine.delta_verify(np, *args)
        assert allocate.call_count == 2  # Outputs and rank-one updates.
        allocate.reset_mock()
        y, final = engine.delta_scan(np, *args, final_state_only=True)
        assert allocate.call_count == 1 and allocate.call_args.args[0].shape == y.shape
    committed = engine.delta_commit(np, state, journal, list(range(4)))
    full_y, full_final = engine.delta_scan(np, *args, final_state_only=False)
    assert np.array_equal(y, full_y) and np.array_equal(final, full_final)
    assert np.array_equal(y, expected) and np.array_equal(final, committed)
    chain_y, chain_final = engine._dn_forward(np, *args, (-1, 0, 1, 2), final_state_only=True)
    assert np.array_equal(y, chain_y) and np.array_equal(final, chain_final)
    with pytest.raises(ValueError, match="final_state_only"):
        engine._dn_forward(np, *args, (-1, 0, 0, 2), final_state_only=True)
    pending = engine.PendingVerify(0, None, np.zeros((2, 4), np.int32))
    with pytest.raises(ValueError, match="final_state_only"):
        engine.Qwen4Engine._delta(None, None, "l0.", {}, pending, True, final_state_only=True)
    assert not pending.histories and not pending.delta_journals and not pending.delta_states


@pytest.mark.parametrize("prefix,start,rows", WINDOWS)
def test_index_projection_and_scoring_only_above_budget(prefix, start, rows):
    c = Qwen4Config.tiny()
    rng = np.random.default_rng(42 + prefix)
    h, kv, d, ih, r = c.n_heads, c.kv_heads, c.head_dim, c.index_heads, c.index_dim

    def sample(*shape):
        return bf16_fence_np(rng.normal(size=shape))

    args = (sample(1, 4, 2*h*d), sample(1, 4, kv*d), sample(1, 4, kv*d),
            sample(1, 4, ih*r), sample(1, 4, r))
    gains = [np.ones(n, np.float32) for n in (d, d, r, r)]
    cache = (sample(1, 2, c.max_len, kv, d), sample(1, c.max_len//4, r), sample(1, 3, r), prefix)
    expected = ref.ref_sparse_indexer_attention(
        *args, *(w - 1 for w in gains), *cache, H=h, KV=kv, HD=d, index_heads=ih,
        index_dim=r, budget=c.budget, rope_dim=c.rope_dim)
    with patch.object(engine, "_index_query_rows", return_value=range(4)):
        *full, full_indices = engine.sparse_indexer_attention(np, c, *args, *gains, *cache)
    args[3][:, :start] = np.nan
    with patch.object(engine, "_rms", wraps=engine._rms) as rms, \
            patch.object(np, "maximum", wraps=np.maximum) as score, \
            patch.object(np, "argsort", wraps=np.argsort) as rank:
        *actual, indices = engine.sparse_indexer_attention(np, c, *args, *gains, *cache)
    projected = [call.args[1] for call in rms.call_args_list if call.args[2] is gains[2]]
    assert sum(x.shape[1] for x in projected) == rows == score.call_count == rank.call_count
    assert all(np.isfinite(x).all() for x in projected)
    for i in range(min(start, 4)):
        np.testing.assert_array_equal(indices[i], np.arange(prefix + i + 1)[None])
    for got, baseline in zip(indices, full_indices, strict=True):
        np.testing.assert_array_equal(got, baseline)
    for got, baseline, want in zip(actual, full, expected, strict=True):
        assert np.array_equal(got, baseline)
        np.testing.assert_allclose(got, want, rtol=1e-2, atol=5e-3, equal_nan=False)
