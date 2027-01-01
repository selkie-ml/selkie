"""CPU arithmetic falsifiers, independent proof checks and frozen inference receipts."""
import ast
from dataclasses import replace
from fractions import Fraction
import inspect
import math

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block

from selkie import models, numpy_ref as ref, verifier
from selkie.algebra.fidelity import (
    Fidelity, FidelityTier as Tier, admits_observer_fidelity, chain_error_bound,
    combine_metric_fidelities, dot_error_bound, fidelity_tier_rank, gamma_rational,
    hadamard128_error_bound, project_tier_to_fidelity,
)
from selkie.autodiff import build_training_graph, linear_ce_numpy
from selkie.contracts import VerificationError
from selkie.dsl import (
    AlgebraicCostDelta as Cost, AlgebraicExposurePolicy as Policy, AlgebraicRewriteWitness as Witness,
    AlgebraicRuleId as Rule, ArithmeticSite, ExecutionMode as Mode, GeneratorBank, ObservableContract,
    SiliconCostProfile, STAGE1_ALGEBRAIC_RULES, STAGE2_ALGEBRAIC_RULES, algebraic_certificate_digest,
    weight_spec_nbytes,
)
from selkie.ir import OpNode, TensorSpec
from selkie.lower import algebraic_exposure as exposure
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.model_sim import weight_nbytes
from selkie.numeric import bf16_fence_np, fwht128_sign
from selkie.ops import OpKind
from selkie.verifier import (
    verify_algebraic_exposure_soundness, verify_algebraic_rewrite_local, verify_arithmetic_witness,
    verify_chain_witness, verify_generator_bank, verify_storage_tail,
)


def _bank(batch):
    # Unannotated mix occurrences. Four speculative rows per stream.
    rows, width = batch * 4, 2304
    messages = tuple(
        OpNode(f"message[{i}]", OpKind.CrossBlockMix, ("block", "normalized"),
               (TensorSpec(f"message[{i}]", "f32", (rows, width)),),
               (f"query[{i}]",), attrs=(("S", 2), ("mode", "softmax_read")))
        for i in range(48)
    )
    return GeneratorBank(messages, rows, width)


@pytest.mark.parametrize("batch,expected", [(1, 1694208), (16, 27107328), (32, 54214656)])
def test_generator_span_and_traffic_crossover(batch, expected):
    bank = _bank(batch)
    cert = exposure.discover_generator_span(bank)
    old, slots = verify_generator_bank(bank, cert)
    assert old - sum(slots.values()) == expected
    assert len(cert.dimensions[0]) == 2 and exposure.discover_generator_span(bank, 1) is None
    price = exposure.price_generator_bank(old, slots, bank, streams=batch)
    assert not price["cold_gate"]
    assert price["cold_bytes_saved"] == -3618816 * batch
    assert exposure.generator_bank_crossover(price) == {
        "first_winning_batch": 3, "cold_first_winning_batch": None, "fixed_ns": 6930,
        "net_ns_per_stream": "527398367232/170587625", "break_even": "17911700625/7990884352",
    }


def test_observer_admission_is_not_a_total_order():
    assert [fidelity_tier_rank(t) for t in Tier] == list(range(5))
    for tier in Tier:
        assert admits_observer_fidelity(tier, "values", Tier.EXACT_0ULP)
        assert not admits_observer_fidelity(tier, "values", Tier.EXACT_0ULP, 0.001)
        assert not admits_observer_fidelity(tier, "values", Tier.BOUNDED_METRIC)
    real = Tier.REAL_EXACT_BOUNDED_FP
    for finite in (True, False):
        assert admits_observer_fidelity(real, "gradients", real, 0.01, fp32_dot_limit=0.02,
                                        finite_vjp=finite) is finite
    assert not admits_observer_fidelity(real, "bounded_tensor", real, 0.03, fp32_dot_limit=0.02)
    assert [project_tier_to_fidelity(t).kind for t in Tier] == ["Z", "BOTTOM", "P", "BOTTOM", "A"]
    assert gamma_rational(18) == Fraction(18, 2**24 - 18)
    assert hadamard128_error_bound() == math.nextafter(float(128 * gamma_rational(18)), math.inf)
    for n in (-1, 2**24):
        with pytest.raises(ValueError):
            gamma_rational(n)
    for bad in (False, -0.001, math.nan, math.inf, "0"):
        with pytest.raises(VerificationError):
            admits_observer_fidelity(real, "bounded_tensor", real, bad, fp32_dot_limit=0.02)
    with pytest.raises(VerificationError):
        admits_observer_fidelity(real, "bounded_tensor", real.value)
    with pytest.raises(VerificationError):
        admits_observer_fidelity(real, "unrecognized", Tier.EXACT_0ULP)


def same(a, b):
    assert a.dtype == b.dtype and np.array_equal(a, b)
    assert a.tobytes() == b.tobytes()


def witness(rule, n, tier=Tier.EXACT_0ULP, e=0.0):
    return Witness(rule, ('source',), ('replacement',), 'x', (n,), tier, e)


def normal(rng, shape):
    return rng.normal(size=shape).astype(np.float32)


@pytest.mark.parametrize('n', [1, 19, 65, 493])
def test_mask_runs_and_ragged_demand(n):
    masks = [0, 1, (1 << n) - 1, sum((1 << i for i in range(n) if i % 5 in [1, 2, 3]))]
    for mask in masks:
        assert sum(((1 << hi) - (1 << lo) for lo, hi in exposure.runs(mask))) == mask
        for prefix in (0, 14, 200):
            expected = sum(min(192, ((prefix + i) // 64 + 1) * 64)
                           for i in range(n) if mask >> i & 1)
            assert exposure.lag_width_sum(mask, prefix, 192, 64) == expected


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_splits_poison_and_disjoint_union(dtype):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(7, 11)).astype(dtype)
    w = rng.normal(size=(16, 11)).astype(dtype)
    gold = exposure.canonical_dot(x, w.T)
    widths = (3, 5, 2, 4, 2)
    masks = (35, 35, 0, 100, 8)
    x[4] = np.nan
    w[8:10] = np.nan
    assert exposure.segment_cover(widths, masks) == ((35, 0, 8), (100, 10, 14), (8, 14, 16))
    written = np.zeros_like(gold, dtype=int)
    for r, s, lo, hi, out in exposure.split_linear(x, w, widths, masks):
        same(out, gold[r:s, lo:hi])
        written[r:s, lo:hi] += 1
    assert np.array_equal(written, np.array([[m >> i & 1 for m in masks] for i in range(len(x))]).repeat(widths, axis=1))


def test_shortlist_order_duplicates_invalid_and_poison():
    rng = np.random.default_rng(700)
    x = exposure.bf16_round_np(normal(rng, (3, 64)))
    w = exposure.bf16_round_np(normal(rng, (127, 64)))
    ids = np.array([1, 7, 90, 1, 0, -1, 126, 127, 190], np.int32)
    logits = exposure.canonical_dot(x, w.T)
    baseline, original = ref._shortlist(logits[None], ids[:5], (ids[5:] + 1)[None])
    w[~np.isin(np.arange(len(w)), ids)] = np.nan
    y, tokens = exposure.indexed_head(x, w, ids)
    same(baseline[0], y)
    same(original[0, 0], tokens)
    assert tokens[0] == tokens[3] == 1


def test_padding_checked_stop_and_invalid_lookup():
    spec = models.qwen3_30b_a3b(vocab=200058, d_model=2304)
    proof = exposure.prove_storage_tail(spec.vocab, 201024, spec.d_model, 64)
    verify_storage_tail(proof, 200058, 201024, 2304, 64)
    with pytest.raises(VerificationError):
        verify_storage_tail(proof, 200058, 201024, 2304, 64, checked_stop=200059)
    with pytest.raises(VerificationError):
        verify_storage_tail(proof, 200057, 201024, 2304, 64)
    info = exposure.inspect_storage_tail(spec.vocab, 201024, spec.d_model, 64)
    assert (info['tail'], info['retained_aligned'], info['incremental_flops']) == (966, 200064, 0)
    rows = np.arange(201024, dtype='f')
    rows[spec.vocab:] = np.nan
    assert np.argmax(rows[:spec.vocab]) == spec.vocab - 1 and np.argmax(rows) != spec.vocab - 1


def test_bank_rename_extra_generator_and_lost_term():
    bank = _bank(1)
    ops = tuple((replace(o, inputs=('a', 'b', 'v2'), attrs=(('mode', 'fixed_alpha'), ('S', 3))) for o in bank.messages[2:11]))
    new = GeneratorBank(ops, 4, bank.width)
    w = exposure.discover_generator_span(new)
    verify_generator_bank(new, w)
    assert w.dimensions[0] == ('a', 'b', 'v2')
    basis, refs, n, d = w.dimensions
    for altered in (refs[0][:-1], (0, 1, 1), tuple(reversed(refs[0]))):
        bad = replace(w, dimensions=(basis, (altered,) + refs[1:], n, d))
        with pytest.raises(VerificationError):
            verify_generator_bank(new, bad)
    for changed in (replace(new, stable=False), replace(new, ordered=False), replace(new, required_materializations=(ops[0].op_id,))):
        with pytest.raises(VerificationError):
            verify_generator_bank(changed, w)


def test_bank_canonical_restore_vs_reassociated_projection():
    rng = np.random.default_rng(11)
    bank = _bank(1)
    cert = exposure.discover_generator_span(bank)
    names = cert.dimensions[0]
    x = normal(rng, (len(names), bank.rows, bank.width))
    coeff = normal(rng, (len(bank.messages), bank.rows, len(names)))
    coeff = np.exp(coeff)
    coeff /= coeff.sum(-1, keepdims=True)
    dense = np.zeros((len(coeff), *x.shape[1:]), dtype='f')
    for i, v in enumerate(x):
        dense += coeff[:, :, i, None] * v
    replay = exposure.execute_generator_bank(cert, dict(zip(names, x)), coeff)
    first = next(replay)
    saved = x.copy()
    x.fill(np.nan)
    gold = dense.copy()
    dense.fill(np.nan)
    same(gold, np.stack([first, *replay]))
    for dtype in (np.float64, np.float32):
        a = coeff[:, 0].astype(dtype)
        c = normal(rng, (3, len(a))).astype(dtype)
        g = saved[:, 0, :32].astype(dtype)
        left = c @ (a @ g)
        right = exposure.affine_projection(a, c, g)
        assert np.max(abs(left - right)) < (3e-14 if dtype == np.float64 else 2e-05)
        assert np.all(abs(left - right) <= chain_error_bound(48, 2, 53 if dtype == np.float64 else 24) * (abs(c) @ abs(a) @ abs(g)))


def test_chain_cost_and_fp_certificate():
    rng = np.random.default_rng(12)
    shape = (24, 8, 64, 4)
    m, k, r, n = shape
    shapes = ((m, k), (k, r), (r, n))
    order, credit = exposure.choose_chain(*shape)
    assert order == 'right' and credit.flops == 2 * (m * k * r + m * r * n - k * r * n - m * k * n)
    cert = Witness(Rule.MATRIX_CHAIN, ('AB', '(AB)C'), ('BC', 'A(BC)'), 'AB', shape, Tier.REAL_EXACT_BOUNDED_FP, chain_error_bound(k, r), 'AB', k * n * 4)
    policy = Policy(0, Tier.REAL_EXACT_BOUNDED_FP, 'bounded_tensor', 0.01)
    verify_chain_witness(cert, shapes, policy)
    for kw in ({'tile': 16}, {'private': False}, {'rounding_free': False}):
        with pytest.raises(VerificationError):
            verify_chain_witness(cert, shapes, policy, **kw)
    for dtype, bits in [(np.float64, 53), (np.float32, 24)]:
        a, b, c = [rng.normal(size=s).astype(dtype) for s in shapes]
        l = a @ b @ c
        u = a @ (b @ c)
        assert np.all(abs(l - u) <= chain_error_bound(k, r, bits) * (abs(a) @ abs(b) @ abs(c)))
        if bits == 53:
            assert np.max(abs(l - u)) < 8e-14
        else:
            assert np.any(l != u)
    assert exposure.choose_chain(*shape, tile=128)[0] == 'left'
    assert not SiliconCostProfile().evaluate_gate(Rule.MATRIX_CHAIN, 'AB', credit, extra_bytes=1).admitted
    assert not SiliconCostProfile().evaluate_gate(Rule.MATRIX_CHAIN, 'AB', credit, aligned=False).admitted
    assert not SiliconCostProfile().evaluate_gate(Rule.MATRIX_CHAIN, 'AB', credit, drains=1).admitted


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_prefix_attention_summary(dtype):
    rng = np.random.default_rng(13)
    scores = rng.normal(size=41).astype(dtype)
    values = rng.normal(size=(41, 16)).astype(dtype)
    m, denom, o = exposure.merge_attention_summary(
        exposure.attention_summary(scores[:17], values[:17]),
        exposure.attention_summary(scores[17:], values[17:]),
    )
    expected = exposure.attention_summary(scores, values)
    np.testing.assert_allclose(o / denom, expected[2] / expected[1], rtol=0,
                               atol=2e-07 if dtype == np.float32 else 5e-16)
    assert exposure.merge_attention_summary(None, expected) is expected and np.isfinite(m)
    masked_scores = np.array([-np.inf, -np.inf, 0.0], dtype=dtype)
    masked_values = np.array([[1.0], [2.0], [3.0]], dtype=dtype)
    assert exposure.attention_summary(masked_scores[:2], masked_values[:2]) is None
    m2, l2, o2 = exposure.merge_attention_summary(
        exposure.attention_summary(masked_scores[:2], masked_values[:2]),
        exposure.attention_summary(masked_scores[2:], masked_values[2:]),
    )
    direct = exposure.attention_summary(masked_scores, masked_values)
    assert np.isfinite(m2) and l2 == direct[1] == 1.0 and o2[0] == direct[2][0] == 3.0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_delta_boundary_matches_real_journal_and_replay(dtype):
    rng = np.random.default_rng(55)

    def x(*s):
        return rng.normal(size=s).astype(dtype)
    n = 7
    state = x(1, 2, 5, 4)
    q, k, v = (x(1, n, 1, 4), x(1, n, 1, 4), x(1, n, 2, 5))
    a, b, log, dt = (x(1, n, 2), x(1, n, 2), x(2), x(2))
    y, j = ref.ref_gated_deltanet_verify_journal(state, q, k, v, a, b, log, dt)
    committed = ref.ref_gated_deltanet_commit_journal(state, j, [range(n)])
    s = state.copy()
    outputs = []
    for i in range(n):
        z, s = ref.ref_gated_deltanet_step(s, q[:, i], k[:, i], v[:, i], a[:, i], b[:, i], log, dt)
        outputs.append(z)
    same(y, np.stack(outputs, axis=1))
    same(committed, s)
    assert not np.array_equal(s, ref.ref_gated_deltanet_commit_journal(state, j, [range(n - 1)]))


def test_qsa_query_ignored_until_budget_only():
    rng = np.random.default_rng(1)

    def x(*shape):
        return exposure.bf16_round_np(normal(rng, shape))
    q, k, v, qi, ki = (x(1, 6, 8), x(1, 6, 4), x(1, 6, 4), x(1, 6, 4), x(1, 6, 4))

    cache = x(1, 2, 8, 1, 4), x(1, 4, 4), x(1, 1, 4)

    def result():
        return ref.ref_sparse_indexer_attention(
            q, k, v, qi, ki, *[np.ones(4, 'f') for _ in range(4)],
            *(a.copy() for a in cache), np.array([0]), H=1, KV=1, HD=4,
            index_heads=1, index_dim=4, block_size=2, budget=4, rope_dim=4,
        )
    gold = result()
    qi[:, :4] = np.nan
    for actual, expected in zip(result(), gold):
        same(actual, expected)
    same(gold[2].reshape(v.shape), v)
    same(gold[-1], ki)
    assert np.array_equal(ref.ref_sparse_indexer_indices(None, 4, budget=4, block_size=2)[1], np.arange(4))
    with pytest.raises(ValueError):
        ref.ref_sparse_indexer_indices(None, 5, budget=4, block_size=2)


def test_one_bf16_ulp_batch_schedule_counterexample():
    # Two synthetic reduction schedules expose the one-step BF16 failure.
    rows = np.ones((2048, 4), 'f')
    rows[-2:] = [1, 2 ** (-8), 2 ** (-24), 2 ** (-24)]

    def tiled(x):
        a, b, c, d = x.T
        return exposure.bf16_round_np(a + b + c + d if len(x) > 64 else a + b + (c + d))
    gold = tiled(rows)[-64:]
    other = tiled(rows[-64:])
    assert np.count_nonzero(gold != other) == 2
    assert np.max(other.view('u4') - gold.view('u4')) == 65536
    same(tiled(rows.copy()), tiled(rows))
    same(bf16_fence_np(rows), exposure.bf16_round_np(rows))
    same(rows.astype('d').sum(1)[-64:], rows[-64:].astype('d').sum(1))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_masked_dw_poison_and_envelope(dtype):
    rng = np.random.default_rng(43)
    x = rng.normal(size=(128, 16)).astype(dtype)
    dy = rng.normal(size=(128, 9)).astype(dtype)
    active = np.arange(128) % 3 == 2
    dy[~active] = 0
    gold = exposure.canonical_dot(x.T, dy)
    z = exposure.compact_dw(x, dy, active)
    same(gold, z)
    other = x.T @ dy
    assert np.all(abs(z - other) <= dot_error_bound(128, int(active.sum()), 53 if dtype == np.float64 else 24) * (abs(x.T) @ abs(dy)))
    x[~active] = np.nan
    same(gold, exposure.compact_dw(x, dy, active))
    with pytest.raises(VerificationError):
        exposure.compact_dw(x, dy, active, checked=~active)
    dy[0, 0] = 1
    with pytest.raises(VerificationError):
        exposure.compact_dw(x, dy, active)


def test_ce_real_oracle_poison_and_range():
    rng = np.random.default_rng(122)
    x = rng.normal(size=(3, 6))
    w = rng.normal(size=(10, 6))
    y = np.array([-100, 0, 7])
    x[0] = np.nan
    a = linear_ce_numpy(x, w, y)
    b = linear_ce_numpy(x[1:], w, y[1:])
    assert np.isfinite(a.data) and a.data == b.data
    with pytest.raises(ValueError):
        linear_ce_numpy(x, w, np.array([-100, 0, 10]))


def test_distribution_greedy_and_metric_are_distinct():
    x = np.array([[1.0, 4.0, 2.0, 4.0]], 'f')
    shift = ArithmeticSite(Rule.SOFTMAX_SHIFT, width=4, shift=8.0)
    w = witness(Rule.SOFTMAX_SHIFT, 4, Tier.DISTRIBUTION_EXACT)
    pol = Policy(0, Tier.DISTRIBUTION_EXACT, 'law')
    verify_arithmetic_witness(shift, w, pol, x)

    def soft(a):
        z = np.exp(a - a.max())
        return z / z.sum()
    same(soft(x), soft(x + 8))
    assert not np.array_equal(x, x + 8)
    with pytest.raises(VerificationError):
        verify_arithmetic_witness(replace(shift, shift=2 ** 25), w, pol, x)
    greedy = ArithmeticSite(Rule.GREEDY_AFFINE, width=4, scale=2.0, shift=1.0)
    g = witness(Rule.GREEDY_AFFINE, 4, Tier.ARGMAX_EXACT)
    gp = Policy(0, Tier.ARGMAX_EXACT, 'greedy_id')
    verify_arithmetic_witness(greedy, g, gp, x)
    assert np.argmax(x) == np.argmax(2 * x + 1)
    assert not np.array_equal(soft(x), soft(2 * x + 1))
    assert not np.array_equal(x, 2 * x + 1)
    for bad in (Policy(), pol, replace(gp, observe='values')):
        with pytest.raises(VerificationError):
            verify_arithmetic_witness(greedy, g, bad, x)
    for scale in (-1, 0, float('nan'), float('inf'), 1e-46):
        with pytest.raises(VerificationError):
            verify_arithmetic_witness(replace(greedy, scale=scale), g, gp, x)
    with pytest.raises(VerificationError):
        verify_arithmetic_witness(replace(greedy, observed_intermediate=True), g, gp, x)
    z = np.array([2000.0, 2100.0], 'f')
    assert np.argmax(z) != np.argmax(30 * np.tanh(z / 30))


def test_rms_scalar_greedy_without_bias():
    x = np.array([[1.0, 2.0, -1.0]], 'd')
    w = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, -3.0], [-0.5, -2.0, -1.0]])
    gamma = np.array([0.5, 2.0, 1.0])
    unscaled = x * gamma @ w.T
    scaled = x / np.sqrt(np.mean(x * x) + 1e-06) * gamma @ w.T
    assert np.argmax(scaled) == np.argmax(unscaled)
    assert not np.array_equal(scaled, unscaled)
    difference = float(unscaled[0, 1] - unscaled[0, 0] + scaled[0, 1] - scaled[0, 0]) / 2
    bias = np.array([difference, 0, 0])
    assert np.argmax(scaled + bias) != np.argmax(unscaled + bias)


def test_gauge_quantization_and_roundoff():
    x = normal(np.random.default_rng(76), (2, 128))
    h = ArithmeticSite(Rule.INVERSE_FRAME, frames=('plain', 'H_128', 'plain'), width=128)
    w = witness(Rule.INVERSE_FRAME, 128, Tier.REAL_EXACT_BOUNDED_FP, hadamard128_error_bound())
    policy = Policy(0, Tier.REAL_EXACT_BOUNDED_FP, 'bounded_tensor', 0.01)
    y = verify_arithmetic_witness(h, w, policy, x)
    same(y, exposure.fwht128_unsigned(exposure.fwht128_unsigned(x)))
    assert np.max(abs(x - y)) <= w.envelope * np.max(abs(x)) and (not np.array_equal(x, y))
    assert not np.allclose(fwht128_sign(fwht128_sign(x)), x)
    for bad in (replace(h, codec='q4_g64'), replace(h, frames=('x', 'H_128', 'y')),
                replace(h, frames=('plain', 'fwht128_sign', 'plain'))):
        with pytest.raises(VerificationError):
            verify_arithmetic_witness(bad, w, policy, x)
    perm = replace(h, permutation=tuple(reversed(range(128))), frames=('a', 'b', 'a'))
    same(verify_arithmetic_witness(perm, witness(Rule.INVERSE_FRAME, 128), Policy(), x), x)
    site = ArithmeticSite(Rule.DIAGONAL_SCALE, frames=('plain', 'plain'), width=128, scale=2.0)
    verify_arithmetic_witness(site, witness(Rule.DIAGONAL_SCALE, 128), Policy(), x)
    with pytest.raises(VerificationError):
        verify_arithmetic_witness(replace(site, scale=3.0), witness(Rule.DIAGONAL_SCALE, 128), Policy(), x)
    for codec in ('w8a8', 'q4_g64', 'nvfp4'):
        with pytest.raises(VerificationError):
            verify_arithmetic_witness(replace(site, codec=codec), witness(Rule.DIAGONAL_SCALE, 128), Policy(), x)


def test_composition_rejects_uncertified_bounds():
    a, b = (Fidelity.approx(0.05, 0.1), Fidelity.approx(0.1, 0.2))
    assert combine_metric_fidelities([a, b]).kl_mbpb == 0.05 + 0.1
    assert combine_metric_fidelities([a, b], sequential=True, sensitivities=(2.0,)).kl_mbpb == 0.2
    assert combine_metric_fidelities([Fidelity.exact(), Fidelity.distribution()]).kind == 'P'
    with pytest.raises(VerificationError):
        combine_metric_fidelities([a, b], sequential=True)
    with pytest.raises(VerificationError):
        combine_metric_fidelities([Fidelity.approx(0.8), Fidelity.approx(0.2)])


def test_identity_view_and_full_slot_physical_wipe():
    spec = models.llama3_8b(layers=1, max_batch=1)
    c = ObservableContract('decode_step', 1, prefix=1, finite_scope='declared')
    plan, pg, credits = _compile(spec, c, Policy())
    assert len(credits) == 2
    mem = {a.name: bytearray([241]) * a.nbytes for a in pg.allocations}
    for span in pg.round_wipe:
        mem[span.allocation][span.start:span.stop] = bytes(span.stop)
    assert any((any(v) for v in mem.values()))
    for span in pg.episode_wipe:
        mem[span.allocation][span.start:span.stop] = bytes(span.stop)
    assert all((not any(v) for v in mem.values()))
    x = exposure.bf16_round_np(np.array([0.01, -0.0, 1.0, 3.2, 0.0], 'f'))
    same(x, bf16_fence_np(x))
    repeated = np.broadcast_to(x, (4, 5))
    same(repeated, np.stack([x] * 4))
    assert not repeated.flags.writeable


def test_causal_lag_formula_poison_and_window_ring():
    spec = stencil_block()
    c, pol = _scenario(spec, 'P2')
    plan, pg, credits = _compile(spec, c, pol)
    lag = next((w for w, d in credits if w.rule_id == Rule.RELATIVE_LAGS))
    ring = next((w for w, d in credits if w.rule_id == Rule.WINDOW_RING))
    with pytest.raises(VerificationError):
        verify_algebraic_rewrite_local(spec, plan, pol, pg.cost_profile, replace(lag, capacity=lag.capacity - 64))
    with pytest.raises(VerificationError):
        verify_algebraic_rewrite_local(spec, plan, pol, pg.cost_profile, replace(ring, dimensions=(1032, 512)))
    assert all((w.rule_id != Rule.PENDING_VIEW for w in pg.rewrites))
    x = np.arange(2 * 128, dtype='f').reshape(2, -1)
    gold = x[:, :43][:, ::-1].copy()
    x[:, 64:] = np.nan
    same(gold, x[:, :43][:, ::-1])
    old, new = ring.dimensions
    a, b = (np.full(old, np.nan), np.full(new, np.nan))
    for i in range(2 * old + 1):
        a[i % old] = b[i % new] = i
        if i in (new, old + 1, 2 * old):
            t = np.arange(i - new + 1, i + 1)
            same(a[t % old], b[t % new])


def test_bf16_positive_rebracketing_span_and_gradient_ulps():
    rng = np.random.default_rng(3133)

    def positive(m, n):
        return exposure.bf16_round_np(rng.uniform(0.5, 1.5, size=(m, n)))

    def close(a, b):
        u, v = (exposure.bf16_round_np(a).view('u4'), exposure.bf16_round_np(b).view('u4'))
        assert np.max(np.abs(u.astype('i8') - v.astype('i8'))) <= 2 * 65536
    x, w, z = (positive(16, 4), positive(4, 32), positive(32, 8))
    close(exposure.bf16_round_np(x @ w) @ z, x @ exposure.bf16_round_np(w @ z))
    alpha, c, g = (positive(48, 2), positive(5, 48), positive(2, 64))
    close(c @ exposure.bf16_round_np(alpha @ g), exposure.bf16_round_np(c @ alpha) @ g)
    x, dy = (positive(96, 16), positive(96, 4))
    active = np.arange(96) % 4 == 0
    dy[~active] = 0.0
    close(x.T @ dy, exposure.compact_dw(x, dy, active))


def test_certificate_executes_ordered_relative_dot_with_poison():
    spec = stencil_block(max_len=72)
    c = ObservableContract('prefill_for_decode', 65, finite_scope='declared')
    plan, pg, _ = _compile(spec, c, Policy(stage=2, chain_only=True))
    w = next((item for item in pg.rewrites if item.rule_id == Rule.RELATIVE_LAGS))
    op = next((o for o in spec.ops if o.op_id == w.before_ops[0]))
    shapes = {w.name: w.shape for pack in spec.weight_packs for w in pack.weights}
    width, heads, tile, expected = w.dimensions
    rng = np.random.default_rng(1020)
    mat = exposure.bf16_round_np(normal(rng, shapes[op.weights[0]]))
    x = exposure.bf16_round_np(normal(rng, (c.n, heads, mat.shape[-1])))
    dense = exposure.bf16_round_np(ref._linear(x, mat))
    mat[exposure.aligned(c.n, tile):] = np.nan
    covered = 0
    for i, compact in exposure.execute_relative_lags(spec, plan, w, x, mat):
        same(compact, dense[i, :, :compact.shape[1]])
        covered += compact.shape[1]
    assert covered == expected


def test_certificate_executes_real_w8a8_indexed_shortlist():
    spec = models.shortlist_decoder()
    c, pol = _scenario(spec, 'D1')
    plan, pg, _ = _compile(spec, c, pol)
    w = next((item for item in pg.rewrites if item.rule_id == Rule.SHORTLIST_DOT))
    op = next((o for o in spec.ops if o.op_id == w.before_ops[0]))
    shapes = {w.name: w.shape for pack in spec.weight_packs for w in pack.weights}
    sn, rn, v = w.dimensions
    rng = np.random.default_rng(283)
    k = shapes[op.weights[0]][1]
    hidden = exposure.bf16_round_np(normal(rng, (1, k)))
    static = rng.integers(0, v, size=sn).astype('f')
    fifo = rng.integers(0, v + 1, size=rn, dtype='i4')
    fifo[0] = 0
    codes = rng.integers(-127, 128, (v, k), dtype=np.int8)
    scales = rng.uniform(0.001, 0.1, v).astype('f')
    logits = exposure.bf16_round_np(ref._linear(fwht128_sign(hidden), (codes, scales), 'w8a8'))
    base, ids = ref._shortlist(logits[None], static, fifo[None])
    kill = np.ones(v, dtype=bool)
    kill[ids[ids >= 0]] = False
    scales[kill] = np.nan

    def execute(values, ring=fifo):
        return exposure.execute_shortlist_w8a8(spec, plan, w, hidden, codes, scales, values, ring)

    for dtype in (np.int32, np.int64, np.float32):
        short, actual = execute(static.astype(dtype))
        same(short, base[0])
        same(actual, ids[0, 0])
    for bad in (-0.5, 1.5, True, False, -1, v, v + 1, 2**31, 2**32 + 7,
                np.uint64(2**32 + 7), float(2**32 + 7), np.nan, np.inf, -np.inf,
                1j, "1", b"1", object()):
        with pytest.raises(VerificationError, match="static shortlist"):
            execute(np.full(sn, bad))
    for bad in (2**32 + 3, -2, 2**32):
        masked = np.ma.array([bad, 1], mask=[True, False])
        with pytest.raises(VerificationError, match="static shortlist"):
            execute(np.ma.resize(masked, sn))
    with pytest.raises(VerificationError, match="head bindings"):
        execute(static, np.ma.array(fifo, mask=fifo == 0))


def test_real_ce_pullback_and_masked_hidden_zeros():
    rng = np.random.default_rng(26)
    x, w = (rng.normal(size=(7, 5)), rng.normal(size=(13, 5)))
    labels = np.array([-100, -100, -100, 1, 0, 5, 10])
    x[:3] = np.nan
    a = linear_ce_numpy(x, w, labels)
    b = linear_ce_numpy(x[3:], w, labels[3:])
    dx, dw = a.pullback(1.0)
    dx_live, dw_live = b.pullback(1.0)
    assert np.all(dx[:3] == 0)
    np.testing.assert_allclose(dw, dw_live, atol=1e-15, rtol=1e-14)
    np.testing.assert_allclose(dx[3:], dx_live, atol=1e-15, rtol=1e-14)



_CASES = {
    "P2": (Mode.PREFILL_FOR_DECODE, 2048, 0, 1),
    "P4": (Mode.PREFILL_FOR_DECODE, 4096, 0, 1),
    "D1": (Mode.DECODE_STEP, 1, 2048, 1),
    "D16": (Mode.DECODE_STEP, 1, 2048, 16),
    "D32": (Mode.DECODE_STEP, 1, 2048, 32),
    "S": (Mode.PREFILL_FOR_DECODE, 512, 1536, 16),
    "E": (Mode.SINGLE_SHOT_EVAL_NO_KV, 2048, 0, 1),
}


def _scenario(spec, case):
    mode, n, prefix, batch = _CASES[case]
    contract = ObservableContract(
        mode, n, prefix=prefix, streams=min(batch, 16), prefix_ro=case == "S", compact=case == "S",
        finite_scope="declared", safety=((spec.ops[0].outputs[0].name, (1 << n) - 1),),
    )
    return contract, Policy(stage=2, chain_only=True, indexed_loads=True)


def _compile(spec, contract, policy):
    plan = specialize_causal_slice(spec, contract)
    cert = exposure.expose_algebraic_dead_work(spec, plan, policy)
    assert cert.verified and cert.witness_digest == algebraic_certificate_digest(cert)
    credits = verify_algebraic_exposure_soundness(spec, plan, contract, cert)
    return plan, cert, credits


def test_live_slots_guarded_by_real_causal_liveness():
    spec = models.shortlist_decoder()
    contract, policy = _scenario(spec, "P2")
    plan, cert, credits = _compile(spec, contract, policy)
    head = next(w for w, _ in credits if w.rule_id == Rule.SHORTLIST_DOT)
    assert dict(plan.certificate.rows)[head.operand] == 1 << 2047
    assert len(cert.checks) == 1
    for field in ("safety", "values", "diagnostics", "aliases"):
        new = replace(contract, **{field: ((head.operand, contract.tail(1)),)})
        sliced, after, _ = _compile(spec, new, policy)
        assert all(w.rule_id != Rule.SHORTLIST_DOT for w in after.rewrites)
        with pytest.raises(VerificationError):
            verify_algebraic_rewrite_local(spec, sliced, policy, cert.cost_profile, head)
    checked = _compile(spec, replace(contract, finite_scope="all"), policy)[1]
    assert all(w.rule_id != Rule.SHORTLIST_DOT for w in checked.rewrites)
    for restricted in (replace(policy, gather_penalty=100), replace(policy, indexed_loads=False),
                       replace(policy, canonical_kernel=False)):
        assert all(w.rule_id != Rule.SHORTLIST_DOT
                   for w in exposure.expose_algebraic_dead_work(spec, plan, restricted).rewrites)
    with pytest.raises(VerificationError):
        verify_algebraic_exposure_soundness(spec, plan, replace(contract, finite_scope="all"), cert)


@pytest.fixture(scope="module")
def direct_result():
    spec = models.qwen4_mtp()
    return spec, *_compile(spec, *_scenario(spec, "P2"))


def test_verifier_does_not_call_search(monkeypatch, direct_result):
    spec, plan, cert, credits = direct_result

    def forbidden(*args, **kwargs):
        raise AssertionError("verifier called optimizer")

    monkeypatch.setattr(exposure, "propose", forbidden)
    monkeypatch.setattr(exposure, "expose_algebraic_dead_work", forbidden)
    assert credits == verify_algebraic_exposure_soundness(spec, plan, plan.contract, cert)
    assert {w.rule_id for w in cert.rewrites} == {
        Rule.INDEX_BUDGET, Rule.INDEX_VIEW, Rule.PENDING_VIEW, Rule.BROADCAST_VIEW,
    }


def test_stage_gates(direct_result):
    spec, plan, cert, _ = direct_result
    assert exposure.cost_profile_from_target() == SiliconCostProfile(sku="m5_ultra_80c")
    shadow = exposure.expose_algebraic_dead_work(spec, plan, Policy(stage=0))
    assert not shadow.rewrites and {a.name: a.nbytes for a in shadow.allocations} == dict(plan.allocations)
    default = exposure.expose_algebraic_dead_work(spec, plan)
    assert default.policy == Policy(stage=1)
    assert default.rewrites == tuple(w for w in cert.rewrites if w.rule_id in STAGE1_ALGEBRAIC_RULES)
    assert all(w.fidelity is Tier.EXACT_0ULP and w.cost_gate.admitted for w in cert.rewrites)
    compute = next(w for w in cert.rewrites if w.rule_id in STAGE2_ALGEBRAIC_RULES)
    with pytest.raises(VerificationError, match="stage 2 rule requires opt-in"):
        verify_algebraic_rewrite_local(spec, plan, default.policy, cert.cost_profile, compute)
    with pytest.raises(VerificationError):
        verify_algebraic_rewrite_local(spec, plan, shadow.policy, cert.cost_profile, default.rewrites[0])
    with pytest.raises(VerificationError):
        verifier.certify_algebraic_exposure(spec, plan, cert)
    with pytest.raises(VerificationError, match="stage 3 rule deferred"):
        verify_algebraic_rewrite_local(spec, plan, cert.policy, cert.cost_profile, witness(Rule.MASKED_DW, 1))


@pytest.mark.parametrize("mutation", [
    "wipe", "round", "verify", "alias", "size", "missing", "dup", "safety", "raw", "order",
    "port", "cost_gate", "digest",
])
def test_forged_proofs_and_physical_attacks_rejected(mutation, direct_result):
    spec, plan, cert, _ = direct_result
    # Remove the seal so bad descriptors actually reach the independent checks.
    pg = replace(cert, verified=False, witness_digest="")
    assert algebraic_certificate_digest(pg) == cert.witness_digest
    a = pg.allocations[0]
    w = pg.rewrites[0]
    short = (replace(pg.episode_wipe[0], stop=pg.episode_wipe[0].stop - 1),) + pg.episode_wipe[1:]

    def substitute(**changes):
        return replace(pg, rewrites=(replace(w, **changes),) + pg.rewrites[1:])

    forged = {
        "wipe": lambda: replace(pg, episode_wipe=short),
        "round": lambda: replace(pg, round_wipe=pg.round_wipe[1:]),
        "verify": lambda: replace(pg, zero_verify=short),
        "alias": lambda: replace(pg, allocations=(replace(a, alias_group="weight"),) + pg.allocations[1:]),
        "size": lambda: replace(pg, allocations=(replace(a, nbytes=a.nbytes + 64),) + pg.allocations[1:]),
        "missing": lambda: replace(pg, rewrites=pg.rewrites[1:]),
        "dup": lambda: replace(pg, rewrites=pg.rewrites + (w,)),
        "safety": lambda: replace(pg, checks=()),
        "raw": lambda: substitute(fidelity=Tier.ARGMAX_EXACT),
        "order": lambda: substitute(after_ops=("reorder",)),
        "port": lambda: substitute(dimensions=("different", 4, 2048)),
        "cost_gate": lambda: substitute(cost_gate=replace(w.cost_gate, penalty_ns=1234.0)),
        "digest": lambda: replace(cert, witness_digest="0" * 64),
    }[mutation]()
    with pytest.raises(VerificationError):
        verify_algebraic_exposure_soundness(spec, plan, plan.contract, forged)


def test_tree_never_takes_chain_only_rules():
    spec = models.qwen4_35b_a3b()
    c = ObservableContract("speculative_verify_tree", 4, parents=(-1, 0, 0, 2), finite_scope="declared")
    _, cert, _ = _compile(spec, c, Policy(stage=2, chain_only=True, indexed_loads=True))
    assert not cert.rewrites


def test_training_and_frozen_trunk_are_shadow_only():
    with pytest.raises(VerificationError):
        Policy(stage=3)
    spec = models.training_decoder(max_batch=16)
    contract = ObservableContract(
        Mode.TRAIN_FWD_BWD, 2048, streams=16, finite_scope="declared", labels=(1 << 2048) - (1 << 1024),
        safety=((spec.ops[0].outputs[0].name, (1 << 2048) - 1),),
    )
    policy = Policy(2, Tier.REAL_EXACT_BOUNDED_FP, "gradients", 0.02, finite_vjp=True)
    plan, cert, credits = _compile(spec, contract, policy)
    assert plan.training_graph is not None and not cert.rewrites and not credits
    forged = replace(cert, verified=False, witness_digest="", rewrites=(
        witness(Rule.MASKED_DW, 2048, Tier.REAL_EXACT_BOUNDED_FP, dot_error_bound(2048, 1024)),
    ))
    with pytest.raises(VerificationError):
        verify_algebraic_exposure_soundness(spec, plan, contract, forged)
    tape = build_training_graph(spec, batch_size=16, seq_len=contract.n)
    frozen = replace(contract, trainable=tape.forward_ops[-1].weights[:2])
    direct, frozen_cert, _ = _compile(spec, frozen, policy)
    assert len(direct.certificate.live_vjp) < len(plan.certificate.live_vjp)
    assert not frozen_cert.rewrites


_BUILDERS = (models.qwen4_35b_a3b,
             models.qwen4_mtp, models.qwen3_30b_a3b, models.llama3_8b)


def test_no_model_dispatch_in_search_or_checker():
    names = {b.__name__.lower() for b in _BUILDERS} | {b().name.lower() for b in _BUILDERS}
    for module in (exposure, verifier):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value.lower() not in names, (module.__name__, node.lineno)


def test_closed_operator_classification():
    classes = {
        "EmbeddingLookup": "CD", "RMSNorm": "DEF", "Linear": "ADEFG", "PositionalEncode": "DE",
        "CausalConv": "CD", "KVQuantCommit": "C", "GQAAttention": "CD", "CrossBlockMix": "ABF",
        "GatedLowRankMix": "AB", "TopKRouter": "DF", "GroupedMoE": "ADF", "ElementwiseAct": "DF",
        "RowReduce": "CD", "RecurrentCell": "BCF", "ShortlistGather": "AD", "StochasticSelect": "D",
        "TreeVerifyCommit": "CD", "DeferredCarrier": "BC", "JoinReduce": "C", "RegionEpoch": "CD",
        "GatedDeltaNet": "BC", "SparseIndexerAttention": "DG", "HyperConnection": "BF",
        "CustomOp": "",
    }
    assert len(OpKind) == 24 and set(classes) == {kind.value for kind in OpKind}
    assert set("".join(classes.values())) == {r.value[0] for r in Rule}


# Frozen independent graph census and per-mode audit. Each four-vector lists FLOPs,
# intermediate bytes, persistent bytes and weight traffic bytes, in that order.
_INVENTORY = {
    'Llama-3-8B': {
        'broadcasts': [],
        "kinds": {
            'ElementwiseAct': 96,
            'EmbeddingLookup': 1,
            'GQAAttention': 32,
            'KVQuantCommit': 32,
            'Linear': 225,
            'PositionalEncode': 64,
            'RMSNorm': 65,
            'StochasticSelect': 1,
            'TreeVerifyCommit': 1,
        },
        'largest_common_source_group': 0,
        'ops': 517,
        'span_groups': 0,
        'table_tails': [],
        'visits': 32,
    },
    'Qwen3-30B-A3B': {
        'broadcasts': [],
        "kinds": {
            'ElementwiseAct': 96,
            'EmbeddingLookup': 1,
            'GQAAttention': 48,
            'GroupedMoE': 48,
            'KVQuantCommit': 48,
            'Linear': 193,
            'PositionalEncode': 96,
            'RMSNorm': 193,
            'StochasticSelect': 1,
            'TopKRouter': 48,
            'TreeVerifyCommit': 1,
        },
        'largest_common_source_group': 0,
        'ops': 773,
        'span_groups': 0,
        'table_tails': [],
        'visits': 48,
    },
    'Qwen4-35B-A3B': {
        'broadcasts': [{'channels': 4, 'generators': 1, 'op': 'init'}],
        "kinds": {
            'CausalConv': 30,
            'ElementwiseAct': 160,
            'EmbeddingLookup': 1,
            'GatedDeltaNet': 30,
            'GroupedMoE': 40,
            'HyperConnection': 162,
            'KVQuantCommit': 10,
            'Linear': 361,
            'RMSNorm': 111,
            'SparseIndexerAttention': 10,
            'StochasticSelect': 1,
            'TopKRouter': 40,
            'TreeVerifyCommit': 1,
        },
        'largest_common_source_group': 0,
        'ops': 957,
        'span_groups': 0,
        'table_tails': [],
        'visits': 40,
    },
    'Qwen4-MTP': {
        'broadcasts': [{'channels': 4, 'generators': 1, 'op': 'init'}],
        "kinds": {
            'ElementwiseAct': 5,
            'EmbeddingLookup': 1,
            'GroupedMoE': 1,
            'HyperConnection': 6,
            'KVQuantCommit': 1,
            'Linear': 12,
            'RMSNorm': 5,
            'SparseIndexerAttention': 1,
            'StochasticSelect': 1,
            'TopKRouter': 1,
            'TreeVerifyCommit': 1,
        },
        'largest_common_source_group': 0,
        'ops': 35,
        'span_groups': 0,
        'table_tails': [],
        'visits': 1,
    },
}

# Each row records direct, incremental and combined costs, then counts and deltas by rule.
_RECEIPTS = {
    'Llama-3-8B': {
        'P2': (
            (28795484504064, 11698962432, 268566528, 27730852724736),
            (0, 268435456, 0, 0),
            (28795484504064, 11430526976, 268566528, 27730852724736),
            {
                'C.pending_view': (64, (0, 268435456, 0, 0)),
            },
        ),
        'P4': (
            (59719802683392, 23397924864, 537001984, 55460235329536),
            (0, 536870912, 0, 0),
            (59719802683392, 22861053952, 537001984, 55460235329536),
            {
                'C.pending_view': (64, (0, 536870912, 0, 0)),
            },
        ),
        'D1': (
            (16083582976, 5712512, 268697600, 15009857536),
            (0, 131072, 0, 0),
            (16083582976, 5581440, 268697600, 15009857536),
            {
                'C.pending_view': (64, (0, 131072, 0, 0)),
            },
        ),
        'D16': (
            (257337327616, 731187200, 4299161600, 240157720576),
            (0, 16777216, 0, 0),
            (257337327616, 714409984, 4299161600, 240157720576),
            {
                'C.pending_view': (64, (0, 16777216, 0, 0)),
            },
        ),
        'D32': (
            (514674655232, 1462374400, 8598323200, 480315441152),
            (0, 33554432, 0, 0),
            (514674655232, 1428819968, 8598323200, 480315441152),
            {
                'C.pending_view': (128, (0, 33554432, 0, 0)),
            },
        ),
        'S': (
            (118395437580288, 46795849728, 1075838976, 110941052338176),
            (0, 1073741824, 0, 0),
            (118395437580288, 45722107904, 1075838976, 110941052338176),
            {
                'C.pending_view': (64, (0, 1073741824, 0, 0)),
            },
        ),
        'E': (
            (28795484504064, 11698962432, 0, 27730852724736),
            (0, 268435456, 0, 0),
            (28795484504064, 11430526976, 0, 27730852724736),
            {
                'C.pending_view': (64, (0, 268435456, 0, 0)),
            },
        ),
    },
    'Qwen3-30B-A3B': {
        'P2': (
            (12576144490496, 6886522880, 201424896, 3170204836096),
            (0, 201326592, 0, 0),
            (12576144490496, 6685196288, 201424896, 3170204836096),
            {
                'C.pending_view': (96, (0, 201326592, 0, 0)),
            },
        ),
        'P4': (
            (28381372481536, 13773045760, 402751488, 6340202914048),
            (0, 402653184, 0, 0),
            (28381372481536, 13370392576, 402751488, 6340202914048),
            {
                'C.pending_view': (96, (0, 402653184, 0, 0)),
            },
        ),
        'D1': (
            (7694712832, 3365760, 201523200, 1754608768),
            (0, 98304, 0, 0),
            (7694712832, 3267456, 201523200, 1754608768),
            {
                'C.pending_view': (96, (0, 98304, 0, 0)),
            },
        ),
        'D16': (
            (123115405312, 430409728, 3224371200, 28073740288),
            (0, 12582912, 0, 0),
            (123115405312, 417826816, 3224371200, 28073740288),
            {
                'C.pending_view': (96, (0, 12582912, 0, 0)),
            },
        ),
        'D32': (
            (246230810624, 860819456, 6448742400, 56147480576),
            (0, 25165824, 0, 0),
            (246230810624, 835653632, 6448742400, 56147480576),
            {
                'C.pending_view': (192, (0, 25165824, 0, 0)),
            },
        ),
        'S': (
            (55158486597632, 27546091520, 806879232, 12683300442112),
            (0, 805306368, 0, 0),
            (55158486597632, 26740785152, 806879232, 12683300442112),
            {
                'C.pending_view': (96, (0, 805306368, 0, 0)),
            },
        ),
        'E': (
            (12576144490496, 6886522880, 0, 3170204836096),
            (0, 201326592, 0, 0),
            (12576144490496, 6685196288, 0, 3170204836096),
            {
                'C.pending_view': (96, (0, 201326592, 0, 0)),
            },
        ),
    },
    'Qwen4-35B-A3B': {
        'P2': (
            (11680611373056, 15295119360, 107690112, 3313906388992),
            (38656802816, 1577582592, 0, 10872225792),
            (11641954570240, 13717536768, 107690112, 3303034163200),
            {
                'B.broadcast': (1, (0, 33554432, 0, 0)),
                'C.final_state': (30, (0, 1454899200, 0, 0)),
                'C.pending_view': (20, (0, 41943040, 0, 0)),
                'G.index_budget': (10, (38656802816, 20971520, 0, 10872225792)),
                'G.index_view': (20, (0, 26214400, 0, 0)),
            },
        ),
        'P4': (
            (23684076605440, 30590238720, 150943872, 6627489124352),
            (38654705664, 3195011072, 0, 10871635968),
            (23645421899776, 27395227648, 150943872, 6616617488384),
            {
                'B.broadcast': (1, (0, 67108864, 0, 0)),
                'C.final_state': (30, (0, 2972712960, 0, 0)),
                'C.pending_view': (20, (0, 83886080, 0, 0)),
                'G.index_budget': (9, (38654705664, 18874368, 0, 10871635968)),
                'G.index_view': (20, (0, 52428800, 0, 0)),
            },
        ),
        'D1': (
            (7036796928, 7480448, 107710592, 1941613952),
            (0, 49664, 0, 0),
            (7036796928, 7430784, 107710592, 1941613952),
            {
                'B.broadcast': (1, (0, 16384, 0, 0)),
                'C.pending_view': (20, (0, 20480, 0, 0)),
                'G.index_view': (20, (0, 12800, 0, 0)),
            },
        ),
        'D16': (
            (112588750848, 478087168, 1723369472, 31065823232),
            (0, 3178496, 0, 0),
            (112588750848, 474908672, 1723369472, 31065823232),
            {
                'B.broadcast': (1, (0, 1048576, 0, 0)),
                'C.pending_view': (20, (0, 1310720, 0, 0)),
                'G.index_view': (20, (0, 819200, 0, 0)),
            },
        ),
        'D32': (
            (225177501696, 956174336, 3446738944, 62131646464),
            (0, 6356992, 0, 0),
            (225177501696, 949817344, 3446738944, 62131646464),
            {
                'B.broadcast': (2, (0, 2097152, 0, 0)),
                'C.pending_view': (40, (0, 2621440, 0, 0)),
                'G.index_view': (40, (0, 1638400, 0, 0)),
            },
        ),
        'S': (
            (47664289873920, 61180477440, 1219725312, 13259509399552),
            (154652377088, 5555355648, 0, 43495981056),
            (47509637496832, 55625121792, 1219725312, 13216013418496),
            {
                'B.broadcast': (1, (0, 134217728, 0, 0)),
                'C.final_state': (30, (0, 5064622080, 0, 0)),
                'C.pending_view': (20, (0, 167772160, 0, 0)),
                'G.index_budget': (10, (154652377088, 83886080, 0, 43495981056)),
                'G.index_view': (20, (0, 104857600, 0, 0)),
            },
        ),
        'E': (
            (11680611373056, 15200747520, 0, 3313903244800),
            (38656802816, 54525952, 0, 10872225792),
            (11641954570240, 15146221568, 0, 3303031019008),
            {
                'B.broadcast': (1, (0, 33554432, 0, 0)),
                'G.index_budget': (10, (38656802816, 20971520, 0, 10872225792)),
            },
        ),
    },
    'Qwen4-MTP': {
        'P2': (
            (114054729728, 1484431360, 4344960, 17752297472),
            (2097152, 42467328, 0, 589824),
            (114052632576, 1441964032, 4344960, 17751707648),
            {
                'B.broadcast': (1, (0, 33554432, 0, 0)),
                'C.pending_view': (2, (0, 4194304, 0, 0)),
                'G.index_budget': (1, (2097152, 2097152, 0, 589824)),
                'G.index_view': (2, (0, 2621440, 0, 0)),
            },
        ),
        'P4': (
            (226932887552, 2968862720, 8670336, 35180941312),
            (0, 80740352, 0, 0),
            (226932887552, 2888122368, 8670336, 35180941312),
            {
                'B.broadcast': (1, (0, 67108864, 0, 0)),
                'C.pending_view': (2, (0, 8388608, 0, 0)),
                'G.index_view': (2, (0, 5242880, 0, 0)),
            },
        ),
        'D1': (
            (1233276928, 725248, 4347008, 332163712),
            (0, 19712, 0, 0),
            (1233276928, 705536, 4347008, 332163712),
            {
                'B.broadcast': (1, (0, 16384, 0, 0)),
                'C.pending_view': (2, (0, 2048, 0, 0)),
                'G.index_view': (2, (0, 1280, 0, 0)),
            },
        ),
        'D16': (
            (19732430848, 46393344, 69552128, 5314619392),
            (0, 1261568, 0, 0),
            (19732430848, 45131776, 69552128, 5314619392),
            {
                'B.broadcast': (1, (0, 1048576, 0, 0)),
                'C.pending_view': (2, (0, 131072, 0, 0)),
                'G.index_view': (2, (0, 81920, 0, 0)),
            },
        ),
        'D32': (
            (39464861696, 92786688, 139104256, 10629238784),
            (0, 2523136, 0, 0),
            (39464861696, 90263552, 139104256, 10629238784),
            {
                'B.broadcast': (2, (0, 2097152, 0, 0)),
                'C.pending_view': (4, (0, 262144, 0, 0)),
                'G.index_view': (4, (0, 163840, 0, 0)),
            },
        ),
        'S': (
            (470350364672, 5937725440, 19187712, 74893033472),
            (33554432, 169869312, 0, 9437184),
            (470316810240, 5767856128, 19187712, 74883596288),
            {
                'B.broadcast': (1, (0, 134217728, 0, 0)),
                'C.pending_view': (2, (0, 16777216, 0, 0)),
                'G.index_budget': (1, (33554432, 8388608, 0, 9437184)),
                'G.index_view': (2, (0, 10485760, 0, 0)),
            },
        ),
        'E': (
            (114054729728, 1474994176, 0, 17749153280),
            (2097152, 35651584, 0, 589824),
            (114052632576, 1439342592, 0, 17748563456),
            {
                'B.broadcast': (1, (0, 33554432, 0, 0)),
                'G.index_budget': (1, (2097152, 2097152, 0, 589824)),
            },
        ),
    },
}


@pytest.mark.parametrize("builder", _BUILDERS)
def test_graph_census_and_weight_sizes(builder):
    spec = builder()
    inventory = exposure.inspect_model_inventory(spec)
    assert inventory == _INVENTORY[spec.name]
    if builder is models.qwen4_35b_a3b:
        assert inventory["table_tails"] == []
    for pack in spec.weight_packs:
        for weight in pack.weights:
            assert weight_spec_nbytes(weight) == weight_nbytes(weight)


@pytest.mark.parametrize("builder", _BUILDERS)
def test_all_inference_receipts(builder):
    increments = {}
    for case, (_, n, prefix, batch) in _CASES.items():
        groups = max(1, batch // 16)
        spec = builder(max_len=n + prefix + 1, max_batch=min(16, batch))
        direct, incremental, combined, expected_rules = _RECEIPTS[spec.name][case]
        plan, cert, credits = _compile(spec, *_scenario(spec, case))
        ledger = exposure.compute_causal_ledger(spec, plan) * groups
        total, classes, tiers, rules = exposure.summarize_algebraic_credits(credits, groups)
        assert ledger == Cost(*direct) and total == Cost(*incremental), case
        assert ledger - total == Cost(*combined), case
        assert combined[1] + combined[2] == groups * sum(a.nbytes for a in cert.allocations)
        assert set(classes) == set("ABCDEFG")
        assert set(tiers) == {t.value for t in Tier}
        assert sum(classes.values(), Cost()) == sum(tiers.values(), Cost()) == total
        assert tiers["Exact0ULP"] == total
        assert {key: (v["count"], v["delta"].values()) for key, v in rules.items()} == expected_rules
        for family, delta in classes.items():
            assert delta == sum((Cost(*vec) for key, (_, vec) in expected_rules.items()
                                 if key.startswith(family + ".")), Cost())
        assert all(v["tier"] == "Exact0ULP" and v["max_envelope"] == 0 for v in rules.values())
        increments[case] = total
    assert increments["D32"] == increments["D16"] * 2


def test_execution_plan_view_shrink_and_full_slot_teardown():
    from selkie.ir import AccessMode
    from selkie.lower import execution_plan as ep
    from selkie.lower.plan import lower

    model = models.qwen4_35b_a3b(layers=1, max_len=2049)
    sliced = specialize_causal_slice(model, ObservableContract(
        "prefill_for_decode", 2048, finite_scope="declared"))
    proof = exposure.expose_algebraic_dead_work(model, sliced, Policy(chain_only=True))
    view, journal = proof.rewrites
    assert view.rule_id is Rule.BROADCAST_VIEW and journal.rule_id is Rule.FINAL_STATE
    sizes = dict(sliced.allocations)
    source = "ssa:" + view.dimensions[0]
    physical = lower(model)
    storage = ep.StorageClass
    kernel = ep.KernelArtifactRef("consume", "consume", "consume")

    def emit(*, keep=False, extent=journal.capacity, extra=256, attack=""):
        slots, ids, epochs = [], {}, []

        def add(name, kind, size):
            ids[name] = len(slots)
            slots.append(ep.BufferSlot(len(slots), name, kind, size,
                                       wipe_on_exit=kind is not storage.WEIGHT_RO))

        def step(op):
            epochs.append(ep.EpochStep(len(epochs), False, ep.BarrierKind.NONE, (), (op,)))

        add("rcb", storage.CTRL_IO, ep.RCB_SIZE)
        add("out", storage.CTRL_IO, 256)
        for name, _, size in physical.wipe_manifest:
            add(name, storage.EPISODE_RW, size)
        weights = {w.name: w for p in model.weight_packs for w in p.weights}
        for w in weights.values():
            if w.tied_to is None:
                add(w.name, storage.WEIGHT_RO, weight_spec_nbytes(w))
        add(source, storage.SCRATCH_TEMP, sizes[source])
        if keep:
            add(view.slot, storage.SCRATCH_TEMP, sizes[view.slot])
        add(journal.operand, storage.SCRATCH_TEMP, extent)
        if extra:
            add("unrelated", storage.SCRATCH_TEMP, extra)
        if attack == "new":
            add("new", storage.SCRATCH_TEMP, 64)
        for i, op in enumerate(model.ops):
            if op.weights:
                bindings = tuple(ep.BufferBinding(j, ids[weights[name].tied_to or name], 0,
                                                  AccessMode.READ) for j, name in enumerate(op.weights))
                step(ep.LaunchNode(f"weights{i}", "consume", (1, 1, 1), (1, 1, 1), 0, bindings))
        step(ep.FillNode("produce", ids[source], 0, 128))
        if keep and attack != "stale":
            step(ep.CopyNode("materialize", ids[source], 0, ids[view.slot], 0, 128))
        step(ep.CopyNode("read", ids[view.slot if keep else source], 0, ids["out"], 0, 128))
        if attack == "overwrite":
            step(ep.FillNode("destroy", ids[source], 0, 64))
        return ep.build_execution_plan(8, slots, epochs, (kernel,), rcb_slot=0, out_slot=1,
                                       physical=physical)

    dense = emit(keep=True, extent=sizes[journal.slot])

    def apply(tape, cert=proof):
        return ep.apply_algebraic_exposure_to_plan(
            dense, sliced, cert, _reconstruct=lambda model, sliced, exposure: (dense, tape))

    for extent in (journal.capacity, journal.capacity + 64, sizes[journal.slot]):
        tape = apply(emit(extent=extent))
        assert view.slot not in {s.name for s in tape.slots}
        assert {tape.slots[i].name: tape.slots[i].nbytes for i in tape.wipe_slots}[
            journal.operand] == extent
    with pytest.raises(VerificationError, match="ownership recipe"):
        ep.apply_algebraic_exposure_to_plan(dense, sliced, proof)
    for bad in (emit(extra=0), emit(extra=128), emit(keep=True), emit(attack="overwrite"),
                emit(keep=True, attack="stale"), emit(attack="new"), emit(extent=journal.capacity - 64)):
        with pytest.raises(VerificationError):
            apply(bad)
    good = emit()
    with pytest.raises(VerificationError, match="wipe_slots"):
        apply(replace(good, wipe_slots=good.wipe_slots[:-1]))
    partial = replace(proof.episode_wipe[0], stop=proof.episode_wipe[0].stop - 1)
    with pytest.raises(VerificationError, match="certified"):
        apply(good, replace(proof, verified=False, witness_digest=""))
    forged_partial = replace(proof, verified=True,
                             episode_wipe=(partial, *proof.episode_wipe[1:]))
    with pytest.raises(VerificationError, match="digest"):
        apply(good, forged_partial)
    rehashed_partial = replace(forged_partial,
                               witness_digest=algebraic_certificate_digest(forged_partial))
    with pytest.raises(VerificationError, match="wipe"):
        apply(good, rehashed_partial)
    # Reject unknown emitted ops, reordered ops, and dropped unrelated writes.
    extra_op = ep.FillNode("smuggled", 1, 0, 64)
    extra_tape = ep.build_execution_plan(
        8, good.slots,
        (*good.epochs, ep.EpochStep(len(good.epochs), False, ep.BarrierKind.NONE, (), (extra_op,))),
        good.kernels, rcb_slot=good.rcb_slot, out_slot=good.out_slot, physical=physical,
    )
    with pytest.raises(VerificationError, match="uncertified emitted operation"):
        apply(extra_tape)
    reordered = ep.build_execution_plan(
        8, good.slots,
        (*good.epochs[:-2], good.epochs[-1], good.epochs[-2]),
        good.kernels, rcb_slot=good.rcb_slot, out_slot=good.out_slot, physical=physical,
    )
    with pytest.raises(VerificationError, match="reordered"):
        apply(reordered)
    dropped_out = ep.build_execution_plan(
        8, good.slots, good.epochs[:-1], good.kernels,
        rcb_slot=good.rcb_slot, out_slot=good.out_slot, physical=physical,
    )
    with pytest.raises(VerificationError, match="dropped unrelated"):
        apply(dropped_out)


def test_ledger_eval_loss_only_and_split_vocab_head():
    spec = models.llama3_8b(layers=1, d_model=8, n_heads=1, kv_heads=1, head_dim=8, ffn_dim=12, vocab=9)
    eval_flops = []
    for n in (1, 3, 8):
        c = ObservableContract("eval_loss_only", n, labels=1, finite_scope="declared")
        sliced = specialize_causal_slice(spec, c)
        eval_flops.append(exposure.compute_causal_ledger(spec, sliced).flops)
    assert eval_flops == [1264, 1264, 1264]

    pack = spec.weight_packs[-1]
    matrix = pack.weights[-1]
    parts = (replace(matrix, name="left", shape=(4, 8)), replace(matrix, name="right", shape=(5, 8)))
    split_pack = replace(pack, weights=pack.weights[:-1] + parts)
    norm, head, *tail = spec.post_ops
    attrs = tuple(sorted(dict(head.attrs, segments=(4, 5), bias=False).items()))
    split_head = replace(head, weights=("left", "right"), attrs=attrs)
    split_spec = replace(spec, post_ops=(norm, split_head, *tail),
                         weight_packs=(*spec.weight_packs[:-1], split_pack))
    c_train = ObservableContract("train_fwd_bwd", 3, labels=1, finite_scope="declared")
    assert (exposure.compute_causal_ledger(spec, specialize_causal_slice(spec, c_train)).flops
            == exposure.compute_causal_ledger(split_spec, specialize_causal_slice(split_spec, c_train)).flops
            == 13824)


def test_verifier_rejects_deserialized_and_bool_forgeries():
    spec = models.llama3_8b(layers=1, max_batch=1)
    c = ObservableContract("decode_step", 1, prefix=1, finite_scope="declared")
    sliced = specialize_causal_slice(spec, c)
    cert = exposure.expose_algebraic_dead_work(spec, sliced, Policy())
    # Bypass __post_init__ on policy via object.__new__ / object.__setattr__.
    bad_policy = object.__new__(Policy)
    for k, v in (("stage", 1), ("max_fidelity", Tier.EXACT_0ULP), ("observe", "values"),
                 ("fp32_dot_limit", 0.0), ("canonical_kernel", True), ("finite_vjp", False),
                 ("chain_only", False), ("indexed_loads", False), ("tile", True), ("gather_penalty", 1)):
        object.__setattr__(bad_policy, k, v)
    with pytest.raises(VerificationError):
        verify_algebraic_rewrite_local(spec, sliced, bad_policy, cert.cost_profile, cert.rewrites[0])
    # Reject bool-as-int dimensions in verify_generator_bank.
    bank = GeneratorBank(
        tuple(OpNode(f"m{i}", OpKind.CrossBlockMix, ("a", "b"),
                     (TensorSpec(f"m{i}", "f32", (1, 16)),), (f"q{i}",),
                     attrs=(("S", 2), ("mode", "softmax_read"))) for i in range(4)),
        1, 16,
    )
    w = exposure.discover_generator_span(bank)
    bad_w = object.__new__(Witness)
    for f in Witness.__slots__:
        object.__setattr__(bad_w, f, getattr(w, f))
    object.__setattr__(bad_w, "dimensions", (w.dimensions[0], w.dimensions[1], True, 16))
    with pytest.raises(VerificationError):
        verify_generator_bank(bank, bad_w)
