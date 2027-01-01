"""Wave 64 Stage-3 Package 64A-DFA tests: unified 2-bit/state risk sidecar.

Covers encoding/decoding across byte boundaries, JSON/Python/math grammars,
strict deg==1 forced invariant, safety invariants (EBOUNDS, C58_EEMPTY,
NaN/±Inf -> C58_EFALLBACK), malformed sidecar rejection & wipe-on-error,
cpu58 <-> DfaFilter parity (cached & oversized), ext.prepare58/run58 4- &
5-input compatibility, zero symbol leaks, and zero torch/mlx imports.
"""
from __future__ import annotations

import ctypes as ct
import subprocess
import sys

import numpy as np
import pytest

from selkie.backends.cpu_sme import CpuSmeRunner, cpu58_ops as ops
from selkie.backends.cpu_sme.cpu58_grammar import (
    CompactDfa,
    GrammarController,
    from_state_edges,
)
from selkie.jit.dfa_filter import (
    DfaFilter,
    RISK_ENUM,
    RISK_FORCED,
    RISK_PROSE,
    RISK_STRUCT,
)
from selkie.serve.dfa_sampling import sample_dfa_token


def _to_dtype(values, dtype):
    arr = np.array(values, dtype=np.float32)
    return arr if dtype == np.float32 else (arr.view(np.uint32) >> 16).astype(np.uint16)


def _decode_risk_sidecar(sidecar: np.ndarray, num_states: int) -> list[int]:
    return [
        (int(sidecar[s >> 2]) >> (2 * (s & 3))) & 3
        for s in range(num_states)
    ]


def _build_multi_grammar_dfa():
    """Build deterministic JSON schema + Python + math DFA (109 states, V=1024)."""
    rng = np.random.default_rng(6401)
    vocab = 1024
    # Token risk classes in {1, 2, 3} (0 strictly reserved for deg==1).
    token_risk = np.full(vocab, RISK_PROSE, dtype=np.uint8)
    digits = np.arange(15, 25)
    ops_toks = np.arange(100, 116)
    delims = np.arange(200, 220)
    enum_toks = np.arange(400, 408)
    id_toks = np.arange(600, 616)
    token_risk[digits] = RISK_STRUCT
    token_risk[ops_toks] = RISK_STRUCT
    token_risk[delims] = RISK_STRUCT
    token_risk[enum_toks] = RISK_ENUM
    token_risk[id_toks] = RISK_ENUM

    prose_toks = np.arange(700, 764)
    token_risk[prose_toks] = RISK_PROSE

    adj: list[dict[int, int]] = []
    expected_risk: list[int] = []

    def add_state(exp_r: int) -> int:
        sid = len(adj)
        adj.append({})
        expected_risk.append(exp_r)
        return sid

    def add_chain(toks, end_state: int) -> int:
        ids = [add_state(RISK_FORCED) for _ in toks]
        for i, tok in enumerate(toks):
            nxt = ids[i + 1] if i + 1 < len(toks) else end_state
            adj[ids[i]][int(tok)] = nxt
        return ids[0]

    # Dead terminal sink (deg==0 -> 11)
    dead_sink = add_state(RISK_ENUM)

    # Grammar 1: JSON schema (forced keys, enum, digits, prose, closing brace)
    j_end = add_state(RISK_FORCED)
    adj[j_end][125] = j_end
    j_prose = add_state(RISK_STRUCT)  # prose + closing '"' (struct=2) -> max=2
    for t in prose_toks[:32]:
        adj[j_prose][int(t)] = j_prose
    adj[j_prose][201] = j_end  # delim closes string
    j_enum = add_state(RISK_ENUM)
    for t in enum_toks:
        adj[j_enum][int(t)] = j_prose
    j_digits = add_state(RISK_STRUCT)
    for t in digits:
        adj[j_digits][int(t)] = j_enum
    j_pure_prose = add_state(RISK_PROSE)
    for t in prose_toks[32:]:
        adj[j_pure_prose][int(t)] = j_pure_prose
    # Forced single edge using an ENUM token: degree 1 MUST override to FORCED (00).
    j_forced_enum = add_state(RISK_FORCED)
    adj[j_forced_enum][int(enum_toks[0])] = j_digits
    j_start = add_chain([123, 34, 500, 501, 34, 58, 34, 502, 503, 504], j_forced_enum)

    # Grammar 2: Python snippet
    p_end = add_state(RISK_FORCED)
    adj[p_end][10] = p_end
    p_id = add_state(RISK_ENUM)
    for t in id_toks:
        adj[p_id][int(t)] = p_end
    p_ops = add_state(RISK_STRUCT)
    for t in ops_toks:
        adj[p_ops][int(t)] = p_id
    p_forced_prose = add_state(RISK_FORCED)
    adj[p_forced_prose][int(prose_toks[0])] = p_ops
    add_chain(rng.integers(300, 350, size=35).tolist(), p_forced_prose)

    # Grammar 3: Math algebra (pad to exactly 109 states)
    m_sink = add_state(RISK_ENUM)
    m_branch = add_state(RISK_STRUCT)
    for t in digits[:6]:
        adj[m_branch][int(t)] = m_sink
    for t in ops_toks[:4]:
        adj[m_branch][int(t)] = m_branch
    remaining = 109 - len(adj)
    assert remaining > 0
    # Alternate forced states and multi-edge states.
    add_chain([int(t) for t in rng.integers(800, 900, size=remaining)], m_branch)

    assert len(adj) == 109
    assert j_start >= 0
    assert dead_sink == 0
    assert expected_risk[j_pure_prose] == RISK_PROSE
    assert expected_risk[j_digits] == RISK_STRUCT
    assert expected_risk[j_enum] == RISK_ENUM
    assert expected_risk[j_forced_enum] == RISK_FORCED
    return 109, vocab, adj, token_risk, expected_risk


def _adj_to_transition_table(num_states: int, vocab: int, adj: list[dict[int, int]]):
    """Build dense DfaFilter (transitions[S, C], token_classes[V]) for parity test."""
    table = np.full((num_states, vocab), -1, dtype=np.int32)
    for s, row in enumerate(adj):
        for tok, dst in row.items():
            table[s, tok] = dst
    classes = np.arange(vocab, dtype=np.uint32)
    return table, classes


def test_sidecar_pack_unpack_and_byte_boundaries():
    for s_count in (1, 2, 3, 4, 5, 7, 8, 9, 109, 16384):
        rng = np.random.default_rng(100 + s_count)
        risks = rng.integers(0, 4, size=s_count, dtype=np.uint8)
        packed = ops.pack_risk_bits(risks)
        expected_bytes = (s_count + 3) // 4
        assert packed.dtype == np.uint8
        assert packed.shape == (expected_bytes,)
        assert _decode_risk_sidecar(packed, s_count) == risks.tolist()
        if s_count % 4 != 0:
            # Unused trailing bits must be zero.
            assert (int(packed[-1]) >> (2 * (s_count & 3))) == 0
    assert (109 + 3) // 4 == 28
    assert (16384 + 3) // 4 == 4096

    for bad in (
        np.array([], dtype=np.uint8),
        np.array([[0, 1]], dtype=np.uint8),
        np.array([0, 4], dtype=np.uint8),
        np.array([-1, 2], dtype=np.int32),
        np.array([0.0, 1.0], dtype=np.float32),
    ):
        with pytest.raises(ValueError):
            ops.pack_risk_bits(bad)


def test_multi_grammar_109_state_parity_cpu58_vs_dfa_filter():
    num_states, vocab, adj, token_risk, expected_risk = _build_multi_grammar_dfa()
    offsets, ids, dests = from_state_edges(num_states, vocab, adj)
    plan = ops.DfaGreedyPlan(offsets, ids, dests, vocab, token_risk_classes=token_risk)
    dfa = CompactDfa(plan)
    assert plan.risk_bits.shape == (28,)
    assert not plan.risk_bits.flags.writeable
    assert plan.stats()["plan_bytes"] == 256 + (num_states + 1) * 4 + len(ids) * 8 + 28
    # Verify CSR offsets array is unmutated (top 2 bits always 0 for E < 2^30).
    assert np.all(plan.offsets <= len(ids))
    assert int(plan.offsets[0]) == 0 and int(plan.offsets[-1]) == len(ids)

    table, classes = _adj_to_transition_table(num_states, vocab, adj)
    with (
        DfaFilter.from_transitions(table, classes, token_risk_classes=token_risk) as filt_cached,
        DfaFilter.from_transitions(
            table, classes, token_risk_classes=token_risk, max_plan_bytes=1
        ) as filt_over,
    ):
        assert not filt_cached.oversized and filt_over.oversized
        assert filt_cached.risk_bits.shape == (28,)
        assert not filt_cached.risk_bits.flags.writeable
        np.testing.assert_array_equal(filt_cached.risk_bits, plan.risk_bits)
        assert filt_over.risk_bits is None

        # Preserves (ids, meta, bits, plan) 4-tuple on DfaFilter cache.
        for s in range(num_states):
            assert len(filt_cached._cache[s]) == 4
            r_exp = expected_risk[s]
            r_plan = plan.probe_risk(s)
            r_dfa = dfa.probe_risk(s)
            r_c = filt_cached.risk_of(s)
            r_o = filt_over.risk_of(s)
            assert (r_plan, r_dfa, r_c, r_o) == (r_exp, r_exp, r_exp, r_exp)
            assert filt_cached.classify_state(s) == r_exp
            assert filt_cached.probe_risk(s) == r_exp
            assert filt_over.classify_state(s) == r_exp
            assert filt_over.probe_risk(s) == r_exp

            deg = len(adj[s])
            ft_exp = next(iter(adj[s])) if deg == 1 else None
            assert plan.forced_token(s) == ft_exp
            assert dfa.forced_token(s) == ft_exp
            assert filt_cached.forced_token(s) == ft_exp
            assert filt_over.forced_token(s) == ft_exp

    # Without token_risk_classes: deg==1 -> FORCED (0), deg==0 or deg>=2 -> ENUM (3).
    plan_default = ops.DfaGreedyPlan(offsets, ids, dests, vocab)
    with DfaFilter.from_transitions(table, classes) as filt_default:
        np.testing.assert_array_equal(plan_default.risk_bits, filt_default.risk_bits)
        for s in range(num_states):
            deg = len(adj[s])
            exp = RISK_FORCED if deg == 1 else RISK_ENUM
            assert plan_default.probe_risk(s) == exp
            assert filt_default.risk_of(s) == exp
            assert plan_default.forced_token(s) == (next(iter(adj[s])) if deg == 1 else None)


def test_forced_token_strict_safety_no_nan_swallowing():
    # State 0: forced (deg=1, tok=3 -> state 1)
    # State 1: multi-edge (deg=2, toks 2,5 -> state 2)
    # State 2: dead sink (deg=0)
    tables = from_state_edges(3, 8, {0: {3: 1}, 1: {2: 2, 5: 2}, 2: {}})
    for dtype in (np.float32, np.uint16):
        for workers in (1, 2, 4):
            plan = ops.DfaGreedyPlan(*tables, 8, dtype=dtype, workers=workers)
            dfa = CompactDfa(plan)
            assert plan.probe_risk(0) == ops.C58_DFA_RISK_FORCED
            assert plan.forced_token(0) == 3
            assert plan.probe_risk(1) == ops.C58_DFA_RISK_ENUM
            assert plan.forced_token(1) is None
            assert plan.probe_risk(2) == ops.C58_DFA_RISK_ENUM
            assert plan.forced_token(2) is None

            finite_logits = _to_dtype([0, 0, 1, 2, 0, 4, 0, 0], dtype)
            assert plan.run(finite_logits, 0) == (3, 1)
            assert plan.stats()["scanned"] == 1
            assert plan.run(finite_logits, 1) == (5, 2)
            assert plan.stats()["scanned"] == 2

            # Dead state MUST raise C58_EEMPTY and leave output untouched.
            prev_out = plan._out.tolist()
            with pytest.raises(ops.Cpu58Error, match="EEMPTY"):
                plan.run(finite_logits, 2)
            assert plan._out.tolist() == prev_out

            # Nonfinite logits on forced deg==1 state MUST raise C58_EFALLBACK (never swallowed!).
            for bad in (np.nan, np.inf, -np.inf):
                bad_logits = _to_dtype([0, 0, 0, bad, 0, 0, 0, 0], dtype)
                with pytest.raises(ops.Cpu58Error, match="EFALLBACK"):
                    plan.run(bad_logits, 0)
                assert plan._out.tolist() == prev_out
                # CompactDfa.greedy still preserves NumPy fallback semantics.
                assert dfa.greedy(bad_logits, 0) == (3, 1)

            # Out-of-bounds states rejected on both run, probe_risk, and forced_token.
            for bad_state in (-1, 3):
                with pytest.raises(ops.Cpu58Error, match="EBOUNDS"):
                    plan.run(finite_logits, bad_state)
                with pytest.raises(ops.Cpu58Error, match="EBOUNDS"):
                    plan.probe_risk(bad_state)
                with pytest.raises(ops.Cpu58Error, match="EBOUNDS"):
                    plan.forced_token(bad_state)


def test_malformed_sidecar_and_token_labels_rejected_and_wiped():
    # State 0: deg=1 (must be 0), State 1: deg=2 (must be 1..3), State 2: deg=0 (must be 3)
    offsets, ids, dests = from_state_edges(3, 6, {0: {1: 1}, 1: {2: 0, 4: 2}, 2: {}})
    good_risk = np.array([ops.C58_DFA_RISK_FORCED, ops.C58_DFA_RISK_PROSE, ops.C58_DFA_RISK_ENUM], np.uint8)
    packed_good = ops.pack_risk_bits(good_risk)

    # Confirm valid 5-input plan works.
    ok_plan = ops.DfaGreedyPlan(offsets, ids, dests, 6, risk_bits=packed_good)
    assert [ok_plan.probe_risk(s) for s in range(3)] == [0, 1, 3]

    # Mutually exclusive kwargs.
    with pytest.raises(ValueError):
        ops.DfaGreedyPlan(
            offsets, ids, dests, 6,
            risk_bits=packed_good,
            token_risk_classes=np.ones(6, dtype=np.uint8),
        )

    # Bad token_risk_classes (0 forbidden, 4 out of range, negative, float, wrong shape, non-contiguous).
    for bad_cls in (
        np.array([0, 1, 1, 1, 1, 1], np.uint8),
        np.array([1, 1, 4, 1, 1, 1], np.uint8),
        np.array([1, -1, 1, 1, 1, 1], np.int32),
        np.ones(6, np.float32),
        np.ones(5, np.uint8),
        np.ones(12, np.uint8)[::2],
    ):
        with pytest.raises(ValueError):
            ops.DfaGreedyPlan(offsets, ids, dests, 6, token_risk_classes=bad_cls)

    # Malformed packed risk_bits rejected by C++ init_dfa WITH full plan wipe!
    bad_sidecars = (
        ops.pack_risk_bits(np.array([RISK_PROSE, RISK_PROSE, RISK_ENUM], np.uint8)),   # deg==1 != 00
        ops.pack_risk_bits(np.array([RISK_FORCED, RISK_FORCED, RISK_ENUM], np.uint8)), # deg==2 == 00
        ops.pack_risk_bits(np.array([RISK_FORCED, RISK_PROSE, RISK_FORCED], np.uint8)),# deg==0 == 00
        ops.pack_risk_bits(np.array([RISK_FORCED, RISK_PROSE, RISK_STRUCT], np.uint8)),# deg==0 != 11
        np.array([int(packed_good[0]) | (1 << 6)], dtype=np.uint8),                    # dirty padding bits
        np.array([0, 0], dtype=np.uint8),                                              # wrong byte length
    )
    host, lib = ops.make_host(), ops._library()
    for bad_rb in bad_sidecars:
        with pytest.raises(ops.Cpu58Error, match="EINVAL"):
            ops.DfaGreedyPlan(offsets, ids, dests, 6, risk_bits=bad_rb)
        spec = ops._call(
            ops.C58_DFA_GREEDY, ops.C58_FROZEN, (3, 6, 0),
            [np.zeros(6, np.float32), offsets, ids, dests, bad_rb],
            [np.empty(2, np.int32)],
        )
        size = ct.c_uint64()
        rc_size = lib.cpu58_c_size(host, spec, size)
        if rc_size == 0:
            buf = ops._aligned(size.value + 32)
            buf.fill(0xAA)
            assert lib.cpu58_c_init(host, spec, buf.ctypes.data, buf.size) < 0
            assert not buf.any()

    # Corrupted owned sidecar byte caught by probe_risk / forced_token.
    risk_off = 256 + ok_plan.offsets.nbytes + ok_plan.edges.nbytes
    orig = int(ok_plan._plan[risk_off])
    ok_plan._plan[risk_off] = orig ^ 1  # flip state 0 from 00 -> 01
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        ok_plan.probe_risk(0)
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        ok_plan.forced_token(0)
    ok_plan._plan[risk_off] = orig
    assert ok_plan.probe_risk(0) == 0 and ok_plan.forced_token(0) == 1

    # Corrupted forced edge caught by forced_token.
    edge_off = 256 + ok_plan.offsets.nbytes
    ok_plan._plan[edge_off] ^= 128
    with pytest.raises(ops.Cpu58Error, match="EBOUNDS"):
        ok_plan.forced_token(0)
    ok_plan._plan[edge_off] ^= 128
    assert ok_plan.forced_token(0) == 1

    # Mismatched nin (init with 5, run with 4) rejected cleanly.
    bad_call = ops._call(
        ops.C58_DFA_GREEDY, ops.C58_FROZEN, (3, 6, 0),
        [np.zeros(6, np.float32), ok_plan.offsets, *ok_plan.edges.reshape(2, -1)],
        [ok_plan._out],
    )
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        ok_plan._run(bad_call)


def test_ext_prepare58_run58_4_and_5_inputs_and_symbol_hygiene():
    offsets, ids, dests = from_state_edges(3, 8, {0: {3: 1}, 1: {2: 2, 5: 2}, 2: {}})
    tok_risk = np.array([1, 1, 2, 3, 1, 1, 1, 1], dtype=np.uint8)
    packed_rb = ops.classify_csr_risk_bits(offsets, ids, 8, tok_risk)
    assert _decode_risk_sidecar(packed_rb, 3) == [RISK_FORCED, RISK_STRUCT, RISK_ENUM]

    logits = np.array([0, 0, 1, 2, 0, 4, 0, 0], dtype=np.float32)
    r = CpuSmeRunner(1, fast_only=False)
    # Canary 3-element backing buffer: only out[0:2] may be written.
    backing = np.array([-1, -1, 0x5A5A5A5A], dtype=np.int32)
    out = backing[:2]
    for inputs in (
        (logits, offsets, ids, dests),
        (logits, offsets, ids, dests, packed_rb),
    ):
        plan = r.prepare58(
            ops.C58_DFA_GREEDY, ops.C58_FROZEN, (3, 8, 0), inputs, (out,), workers=1
        )
        r.run58(plan, inputs, (out,), (3, 8, 0))
        assert out.tolist() == [3, 1]
        r.run58(plan, inputs, (out,), (3, 8, 1))
        assert out.tolist() == [5, 2]
        assert int(backing[2]) == 0x5A5A5A5A

    # Verify standalone C library exports strictly the 4 cpu58_c_* symbols.
    lib_path = ops._library()._name
    nm_args = ["nm", "-gU", lib_path] if sys.platform == "darwin" else ["nm", "-D", "--defined-only", lib_path]
    nm_out = subprocess.check_output(nm_args, text=True)
    exported = sorted(
        line.split()[-1].lstrip("_")
        for line in nm_out.splitlines()
        if len(line.split()) >= 3 and line.split()[1] in ("T", "W")
    )
    assert exported == ["cpu58_c_init", "cpu58_c_run", "cpu58_c_size", "cpu58_c_work"], exported
    assert not {"torch", "mlx", "jax"}.intersection(sys.modules)


def test_dfa_filter_shared_classes_closed_and_sampling():
    # Two tokens share class 1 (multi-token row even though class count == 1).
    t = np.array([[0, 0, -1], [-1, 0, -1], [-1, -1, -1]], dtype=np.int32)
    classes = np.array([1, 1, 0, 2], dtype=np.uint32)
    tok_risk = np.array([RISK_PROSE, RISK_STRUCT, RISK_ENUM, RISK_PROSE], dtype=np.uint8)
    logits = np.array([1.0, 5.0, 9.0, -2.0], dtype=np.float32)
    for budget in (1, 64 << 20):
        with DfaFilter.from_transitions(t, classes, max_plan_bytes=budget, token_risk_classes=tok_risk) as g:
            assert g.oversized == (budget == 1)
            # State 0: accepts classes {0, 1} -> tokens {0, 1, 2}, max(PROSE, STRUCT, ENUM) = ENUM
            assert g.risk_of(0) == RISK_ENUM and g.forced_token(0) is None
            # State 1: accepts class {1} only -> tokens {0, 1} share class 1 (deg=2, NOT forced),
            # max(PROSE, STRUCT) = STRUCT
            assert g.risk_of(1) == RISK_STRUCT and g.forced_token(1) is None
            # State 2: dead -> ENUM (3)
            assert g.risk_of(2) == RISK_ENUM and g.forced_token(2) is None
            assert sample_dfa_token(logits, g, 0) == (2, 0)
            assert sample_dfa_token(logits, g, 1) == (1, 0)
        with pytest.raises(RuntimeError, match="closed"):
            g.risk_of(0)
        with pytest.raises(RuntimeError, match="closed"):
            g.forced_token(0)
        with pytest.raises(RuntimeError, match="closed"):
            _ = g.risk_bits

    # Invalid token_risk_classes rejected (incl. MaskedArray subclass).
    for bad in (
        np.array([0, 1, 1, 1], np.uint8),
        np.array([1, 1, 4, 1], np.uint8),
        np.array([1, 1, 1], np.uint8),
        np.array([1, 1, 1, 1], np.float32),
        np.array([1, 1, 1, 1, 1, 1, 1, 1], np.uint8)[::2],
        np.ma.array([1, 1, 1, 4], mask=[False, False, False, True], dtype=np.uint8),
        np.ma.array([1, 1, 1, 3], mask=[False, False, False, True], dtype=np.uint8),
    ):
        with pytest.raises(ValueError):
            DfaFilter.from_transitions(t, classes, token_risk_classes=bad)


def test_review_closure_regressions():
    # P1: oversized filter(out=...) must reject output aliasing borrowed risk labels, t, or classes.
    t = np.array([[0, 0]], dtype=np.int32)
    classes = np.array([0, 1], dtype=np.uint32)
    tok_risk = np.array([RISK_STRUCT, RISK_ENUM], dtype=np.uint8)
    logits = np.array([0, 0], dtype=np.uint8)
    with DfaFilter.from_transitions(t, classes, max_plan_bytes=1, token_risk_classes=tok_risk) as g:
        assert g.oversized
        with pytest.raises(ValueError, match="overlapping"):
            g.filter(0, logits, out=tok_risk)
        assert g.risk_of(0) == RISK_ENUM and g.forced_token(0) is None
        with pytest.raises(ValueError, match="overlapping"):
            g.filter(0, np.array([0, 0], dtype=np.int32), out=t[0])
        with pytest.raises(ValueError, match="overlapping"):
            g.filter(0, np.array([0, 0], dtype=np.uint32), out=classes)

    # P2: classify_csr_risk_bits rejects nonpositive vocab, invalid singleton/unlabeled IDs, MaskedArray.
    offs_1 = np.array([0, 1], dtype=np.uint32)
    with pytest.raises(ValueError, match="positive"):
        ops.classify_csr_risk_bits(offs_1, np.array([0], dtype=np.int32), 0)
    with pytest.raises(ValueError, match="vocabulary"):
        ops.classify_csr_risk_bits(offs_1, np.array([-1], dtype=np.int32), 4)
    with pytest.raises(ValueError, match="vocabulary"):
        ops.classify_csr_risk_bits(
            np.array([0, 2], dtype=np.uint32), np.array([0, 4], dtype=np.int32), 4
        )
    masked_cls = np.ma.array([1, 1, 1, 4], mask=[False, False, False, True], dtype=np.uint8)
    with pytest.raises(ValueError):
        ops.classify_csr_risk_bits(offs_1, np.array([0], dtype=np.int32), 4, masked_cls)
    with pytest.raises(ValueError):
        ops.pack_risk_bits(np.ma.array([0, 1], mask=[False, True], dtype=np.uint8))

    # P2: runtime endpoint tampering (offsets[0], offsets[S]) & dirty padding bits caught.
    offs, ids, dests = from_state_edges(1, 4, {0: {1: 0, 2: 0}})
    plan = ops.DfaGreedyPlan(offs, ids, dests, 4)
    logits_nan = np.array([0.0, np.nan, 1.0, 0.0], dtype=np.float32)
    # Tamper offsets[0]: 0 -> 1 (would skip token 1 NaN without endpoint check).
    plan._plan[256] = 1
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        plan.row_bounds(0)
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        plan.probe_risk(0)
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        plan.run(logits_nan, 0)
    plan._plan[256] = 0
    # Tamper offsets[1]: 2 -> 0 (would silently shrink enum row).
    plan._plan[260] = 0
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        plan.probe_risk(0)
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        plan.run(logits_nan, 0)
    plan._plan[260] = 2
    assert plan.probe_risk(0) == RISK_ENUM
    # Tamper unused padding bits of 1-state sidecar (0x03 -> 0x83).
    risk_off = 256 + plan.offsets.nbytes + plan.edges.nbytes
    plan._plan[risk_off] = 0x83
    with pytest.raises(ops.Cpu58Error, match="EINVAL"):
        plan.probe_risk(0)
    plan._plan[risk_off] = 0x03
    assert plan.probe_risk(0) == RISK_ENUM

