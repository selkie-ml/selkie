"""Layer-1 decoding invariants, using only in-memory fixtures."""
from dataclasses import replace

import numpy as np
import pytest

import selkie
from selkie.contracts import StaticIsolationProof
from selkie import speculate as sp


GREEDY, COUPLED, REJECTION = sp.DecodeMode
WIDTHS = (1, 4, 8, 12, 16)
BYTES = sp.ByteTable(tuple(bytes([i]) for i in range(256)))


def no_stop(token):
    return False


def chain(root, tail, width=None, forecast=None):
    laws = {tuple(tail[:i]): [sp.OfferLaw.dirac(t)] for i, t in enumerate(tail)}
    return sp.CandidateTree((root, *tail), tuple(range(-1, len(tail))), laws,
                            width or len(tail) + 1, "R1" if tail else "R4",
                            forecast or 1. + len(tail))


def test_lazy_api_and_topological_rows():
    assert sp is selkie.speculate
    valid = sp.CandidateTree((3, 4, 5, 5, 1), (-1, 0, 0, 1, 2), {}, 8, "R2", 2.)
    sp.validate_tree(valid, 6, (1,))
    assert valid.paths == ((), (4,), (5,), (4, 5), (5, 1))
    for invalid in (
        replace(valid, tokens=(), parents=()), replace(valid, parents=(-1,)),
        replace(valid, parents=(0, 0, 0, 1, 2)), replace(valid, width=4),
        replace(valid, parents=(-1, -1, 0, 1, 2)), replace(valid, parents=(-1, 2, 0, 1, 2)),
        replace(valid, parents=(-1, 1, 0, 1, 2)), replace(valid, parents=(-1, 0, 0, 0, 2)),
        replace(valid, tokens=(3, 4, 1, 5, 1)), replace(valid, tokens=(1, 4, 5, 5, 1)),
        replace(valid, tokens=(6, 4, 5, 5, 1)), replace(valid, tokens=(-1, 4, 5, 5, 1)),
    ):
        with pytest.raises(ValueError):
            sp.validate_tree(invalid, 6, (1,))


@pytest.mark.parametrize("k", (8192, 16384, 32768))
def test_shortlist_union_and_wipe(k):
    source = np.arange(k)
    shortlist = sp.DynamicShortlist(source, [0, k, k + 1, k], vocab_size=k + 128)
    source.fill(0)
    with pytest.raises(ValueError):
        shortlist.static_ids.flags.writeable = True
    version = shortlist.version
    shortlist.mount_evidence([[k, k + 2], [k + 2, 10]])
    shortlist.observe_committed([k + 3, k, k + 4])
    assert shortlist.version > version
    version = shortlist.version
    shortlist.observe_committed([k + 4, k + 1])
    assert shortlist.version == version
    ids = shortlist.active_ids()
    assert len(ids) == k + 64 and not ids.flags.writeable
    with pytest.raises(ValueError):
        ids.flags.writeable = True
    np.testing.assert_array_equal(ids[:k + 5], np.arange(k + 5))
    assert (ids[k + 5:] == -1).all()
    with pytest.raises(ValueError):
        shortlist.observe_committed([k + 5, -1])
    with pytest.raises(ValueError):
        shortlist.observe_committed([k + 128])
    assert shortlist.size == k + 5
    receipt = shortlist.wipe()
    assert receipt.all_zero and receipt.wiped_bytes >= ids.nbytes
    assert not ids.any() and shortlist.version > version
    np.testing.assert_array_equal(shortlist.active_ids(), np.arange(k))


def test_shortlist_reallocation_scrubs_old_alias():
    shortlist = sp.DynamicShortlist([], range(64))
    prior = shortlist.active_ids()
    shortlist.observe_committed([64])
    assert not prior.any()
    np.testing.assert_array_equal(shortlist.active_ids()[:65], np.arange(65))


def test_nucleus_boundary_and_addressed_noise():
    p = sp.target_nucleus(np.zeros(4, np.float32), .8, .5)
    assert p.dtype == np.float64
    np.testing.assert_array_equal(p, [.5, .5, 0, 0])
    np.testing.assert_allclose(sp.target_nucleus(np.zeros(4), .8, .51), [1/3, 1/3, 1/3, 0])
    np.testing.assert_allclose(sp.target_nucleus([1000., 999.2], .8, 1.),
                               [np.e / (np.e + 1), 1 / (np.e + 1)], atol=1e-12)
    field = sp.gumbel_field(99, 12, 100)
    assert not field.flags.writeable and np.isfinite(field).all()
    ids = np.array([99, 5, 0, 5])
    np.testing.assert_array_equal(field[ids], sp.gumbel_field(99, 12, ids))
    assert not np.array_equal(field, sp.gumbel_field(99, 13, 100))
    assert not np.array_equal(field, sp.gumbel_field(98, 12, 100))


def test_mixed_audits_with_peeking_control():
    audit = sp.audit_losslessness_enumeration()
    assert audit["passed"] and audit["cases"] > 1
    assert audit["max_mass_error"] < 1e-12 and audit["max_kl_mbpb"] <= 1e-12
    mc = sp.audit_monte_carlo_chi2()
    assert mc["draws"] == sum(mc["correct"]["counts"]) == 4096
    assert mc["correct"]["p"] > .05
    assert mc["deliberate_peek"]["p"] < 1e-6


def test_mixed_adaptive_reconstruction_including_target_only_tail():
    p = np.array([.15, .12, .42, .20, .11])
    first = sp.OfferLaw(np.array([0, 1]), np.array([.45, .55]))
    total = np.zeros_like(p)
    for token, prob in enumerate(first.probs):
        fallback = token + 2
        tokens = [token, fallback]
        laws = [first, sp.OfferLaw.dirac(fallback)]
        masses, miss, error, kl, rest = sp.offer_masses_q(tokens, p, laws)
        total[tokens] += prob * np.array(masses)
        total += prob * miss * rest
        assert error < 1e-12 and kl <= 1e-12
    np.testing.assert_allclose(total, p, rtol=0, atol=1e-12)
    for tokens, laws in [([0, 1], [first, first]), ([2], [first]), ([0], [])]:
        with pytest.raises(ValueError):
            sp.offer_masses_q(tokens, p, laws)


def test_5000_random_sparse_mixed_laws():
    rng = np.random.default_rng(42)
    max_error = max_kl = 0.
    for trial in range(5000):
        vocab = int(rng.integers(8, 64))
        p = sp.target_nucleus(rng.normal(size=vocab) * (trial % 8), .8, .95)
        ids = rng.integers(0, vocab - 3, size=vocab // 2)
        ids[-1] = ids[0]
        row = sp.DraftRow(ids, rng.normal(size=len(ids)), 1000.)
        votes = {vocab - 1: .5, vocab - 2: rng.random(), int(ids[0]): rng.random()}
        support, q = sp.q_fused(row, votes, lambda t: t == vocab - 1,
                                temperature=.8, nucleus=True)
        assert len(set(support)) == len(support) and vocab - 1 not in support
        assert abs(q.sum() - 1.) < 1e-12
        tokens, laws = [], []
        for _ in range(min(len(q), 1 + trial % 3)):
            conditional = q / q.sum()
            col = rng.choice(len(q), p=conditional)
            tokens.append(int(support[col]))
            laws.append(sp.OfferLaw(support, conditional))
            q[col] = 0.
        tokens.append(vocab - 3)
        laws.append(sp.OfferLaw.dirac(vocab - 3))
        masses, miss, error, kl, residual = sp.offer_masses_q(tokens, p, laws)
        assert min(*masses, miss) >= 0.
        assert (residual >= 0).all()
        if miss:
            assert abs(residual.sum() - 1.) < 1e-12
        max_error = max(max_error, error, abs(sum(masses) + miss - 1.))
        max_kl = max(max_kl, kl)
    assert max_error < 1e-12 and max_kl <= 1e-12


def test_exact_length_recency_frequency_and_prefix_forks():
    index = sp.Tier0Speculator(BYTES)
    seq = bytes(range(100, 180))
    index.extend(seq + b"old!" + seq[:-1])
    assert any(c.order >= 80 and bytes(c.tail).startswith(b"old")
               for c in index.candidates(seq[-1]) if c.source == "exact")
    index.reset_dynamic()
    index.extend(b"1ABprefixX2ABprefixX3ABprefixY4A")
    matches = [c for c in index.candidates(66) if c.source == "exact"]
    assert bytes(matches[0].tail).startswith(b"prefixY")
    assert any(bytes(c.tail).startswith(b"prefixX") for c in matches)
    rank = index.rank(matches)
    assert sum(rank[p] for p in rank if len(p) == 7) <= rank[tuple(b"prefix")]
    trees = index.propose_plans(66, WIDTHS)
    assert set(trees) == set(WIDTHS)
    for width, tree in trees.items():
        sp.validate_tree(tree, 256, ())
        assert tree.width == width and 1 <= tree.forecast_el <= width
        assert len(tree.paths) == len(set(tree.paths))
        assert all(p[:-1] in tree.paths[:i] for i, p in enumerate(tree.paths) if p)
    assert {tuple(b"prefixX"), tuple(b"prefixY")} <= set(trees[16].paths)


def test_agreeing_copy_sources_can_win_different_edges():
    from selkie.speculate.tier0 import Candidate

    class Overlap(sp.Tier0Speculator):
        def candidates(self, root, root_u, recent_u):
            tail = tuple(range(1, 16))
            return [Candidate(tail, "exact", 3, tuple(.8 * .5 ** i for i in range(15))),
                    Candidate(tail, "byte", 3, tuple(.4 * .9 ** i for i in range(15)))]

    index = Overlap(BYTES)
    tree = index.propose_plans(0, WIDTHS)[16]
    assert tree.source_tags == ("root", "exact") + ("byte",) * 14
    assert tree.forecast_el == pytest.approx(1 + sum(.8 * .9 ** i for i in range(15)))


def test_duplicate_copy_sources_after_a_fork_preserve_edge_order_and_calibration():
    from selkie.speculate.tier0 import Candidate

    edges = sp.Tier0Speculator._rank_edges([
        Candidate((1, 2, 3, 4), "exact", 3, (.8, .4, .2, .1)),
        Candidate((1, 5), "exact", 2, (.6, .3)),
        Candidate((1, 2, 3, 4), "byte", 3, (.5, .25, .20, .05))])
    assert [(path, source) for path, _, source in edges] == [
        ((1,), "exact"), ((1, 2), "exact"), ((1, 2, 3), "byte"),
        ((1, 5), "exact"), ((1, 2, 3, 4), "exact")]
    assert [p for _, p, _ in edges] == pytest.approx([.8, .4, .32, .2, .16])


def test_mounted_preference_and_hypothetical_context_does_not_commit():
    index = sp.Tier0Speculator(BYTES, terminal_ids=(255,))
    index.extend(b"ABold!A")
    index.register_page(b"ABnew!" + bytes([255]) + b"secret")
    exact = [c for c in index.candidates(66) if c.source == "exact"]
    assert bytes(exact[0].tail) == b"new!"
    state = (index.history.copy(), index.last.copy(), index.pending.copy(),
             {k: v.copy() for k, v in index.stats.items()})
    assert ord("n") in index.query_votes((66,))
    assert ord("e") in index.query_votes((66, ord("n")))
    assert not index.query_votes((66, 255, 65))
    assert state == (index.history, index.last, index.pending, index.stats)
    assert index.queried == 66
    index.commit(255)
    assert not (index.history or index.pages or index.stats or index.pending)
    assert not index.query_votes((65, 66))


def test_subword_trie_hapax_and_no_generic_closures():
    table = sp.ByteTable([b" apple", b" pie", b"!", b" New", b"ton", b" walked"])
    assert table.lower[3] == b" new" and table.indent[3] == 1
    with pytest.raises(TypeError):
        table.ids[b"mutable"] = 17
    index = sp.Tier0Speculator(table)
    index.extend([0, 1, 2] * 50 + [3, 4, 5])
    assert not index.candidates(0)
    assert any(c.source == "subword" and c.tail[0] == 4 for c in index.candidates(3))
    index.extend([2] * 360 + [3, 5, 2, 0, 1, 2])
    rare = [c for c in index.candidates(5) if c.source == "hapax"]
    assert rare and index.idf(5) >= 5.2 and all(len(c.tail) <= 3 for c in rare)
    for text in [b"if x:\n", b'{"name"', b"```py\n1\n``"]:
        index = sp.Tier0Speculator(BYTES)
        index.extend(text[:-1])
        assert not ({"json", "indent", "fence"} & {c.source for c in index.candidates(text[-1])})


@pytest.mark.parametrize("old,new", [((2,), (2, 3, 4)), ((5, 6), (7, 8))])
def test_collapsed_rename_persists_across_exact_tails(old, new):
    table = sp.ByteTable([b"def f", b"(", b"x", b"_", b"renamed", b"1", b"2",
                          b"3", b"4", b")", b":", b" return", b" ", b"\n"])
    index = sp.Tier0Speculator(table)
    index.extend((0, 1, *old, 9, 10, 11, 12, *old, 13, 0, 1, *new))
    assert any(c.source == "slot" and c.tail[:3 + len(new)] == (10, 11, 12, *new)
               for c in index.candidates(9))
    index.extend((9, 10, 11))
    assert index.bindings[old] == new
    assert any(c.source == "slot" and c.tail[:len(new)] == new for c in index.candidates(12))
    assert any(g[0] == "slot" and cell[0] > 0 for g, cell in index.stats.items())


def test_byte_resync_boundary_and_indent_adjustment():
    table = sp.ByteTable([b"abcdefghijklABC", b"ABC", b" suffix", b"\n", b"ABCDEFGHIJKL"])
    index = sp.Tier0Speculator(table)
    index.extend([0, 2, 3])
    assert any(c.source == "byte" and c.tail[:2] == (1, 2) for c in index.candidates(4))
    index = sp.Tier0Speculator(BYTES)
    index.extend(b"abcdefghijklmore\n    ABCDEFGHIJK")
    assert any(c.source == "byte" and bytes(c.tail).startswith(b"more\n        ")
               for c in index.candidates(ord("L")))


def test_mode_priors_and_passive_shadow_learning():
    forecasts = {}
    for mode in sp.DecodeMode:
        index = sp.Tier0Speculator(BYTES, mode=mode)
        index.extend(b"abcdefghi!abcde")
        forecasts[mode] = index.propose_plans(ord("f"), WIDTHS)[4].forecast_el
        index.extend(b"fghi!")
        # Neither the selected route nor a reward callback is required.
        assert any(g[0] == "exact" and cell[0] and cell[2] for g, cell in index.stats.items())
        assert any(g[0] == "subword" and cell[0] for g, cell in index.stats.items())
    assert forecasts[GREEDY] > max(forecasts[COUPLED], forecasts[REJECTION])


def test_normalized_offsets_keep_mid_token_indent_and_clear_all_columns():
    index = sp.Tier0Speculator(sp.ByteTable([b"  One", b" two", b"\n  three", b"\n", b"\tmore"]))
    index.extend(range(5))
    run = index.live
    columns = run.byte_tokens, run.offsets, run.indents
    assert run.norm == b"one two\nthree\nmore"
    assert all(len(column) == len(run.norm) for column in columns)
    assert bytes(index.table.lower[t][j-1] for t, j in zip(*columns[:2])) == run.norm
    assert run.indents == [2] * 7 + [0] + [2] * 5 + [0] + [1] * 4
    assert index.wipe().all_zero and not any(columns)


@pytest.mark.parametrize("competing", [False, True])
def test_two_page_omp_centered_margin_and_physical_wipe(competing):
    index = sp.Tier0Speculator(BYTES)
    index.extend([250] * 20 + [11])
    # Large common offset makes raw cosines useless. Each page contributes a
    # different atom to recent context but both have an identical root vector.
    x, y = np.split(np.eye(128, dtype=np.float32) + 10, 2)
    y[2] = x[2]
    index.register_page(range(10, 74), x)
    index.register_page([10, 11, 12, 93 if competing else 13, 99, *range(15, 74)], y)
    proposals = index.candidates(12, x[2], np.stack([x[2], y[3]]))
    assert set(index.active_pages) == {0, 1}
    # The same projection borrowed from the mount must use the same margins
    # as the direct scan, including a veto on a different page.
    assert index.candidates(12, index.page_vectors[12]) == proposals
    positions = index._anchor_positions[0][index._score_row[12]]
    assert list(positions) == [2]
    tails = [c.tail for c in proposals if c.source in ("anchor", "hybrid")]
    if competing:
        assert not tails
    else:
        assert {tail[:2] for tail in tails} == {(13, 14), (13, 99)}
        assert all((c.source, c.order) == ("hybrid", 2) for c in proposals
                   if c.source in ("anchor", "hybrid"))
    selected = index.selected_at
    index.extend([250] * 7)
    index.candidates(12, x[2])
    assert index.selected_at == selected
    index.commit(250)
    index.candidates(12, x[2])
    assert index.selected_at == selected + 8
    arrays = [index.atoms, index.mean, *index.centered, *(v for _, v in index.pages)]
    norm = memoryview(index.live.norm)
    history, stats, words = index.history, index.stats, index.words
    receipt = index.wipe()
    assert receipt.all_zero and receipt.wiped_bytes >= sum(a.nbytes for a in arrays)
    assert not any(positions) and not index._anchor_positions
    assert not any(a.view(np.uint8).any() for a in arrays)
    assert not (any(norm) or history or stats or words or index.active_pages)
    assert x.any() and y.any()


def test_coupled_switches_agree_with_serial_across_200_sequences():
    class Votes:
        def query_votes(self, prefix):
            return {(prefix[-1] + 1) % 9: .73}

    field = sp.gumbel_field(0, 0, 9)
    with pytest.raises(ValueError):
        field.flags.writeable = True
    rng = np.random.default_rng(712)
    matched = {route: 0 for route in ("R1", "R2", "R3", "R4")}
    for seed in range(200):
        logits = rng.normal(size=(9, 9))
        root = serial_root = seed % 9
        pos = int(rng.integers(1, 512))
        sampling = sp.SamplingConfig(COUPLED, seed=seed)
        # Vary both order and width. Later trees start at the earlier bonus.
        for route in rng.permutation(tuple(matched)):
            width = int(rng.choice((4, 8)))

            def row(path):
                prev = path[-1] if path else root
                return sp.DraftRow(np.arange(9), logits[prev], 100.)

            def noise(depth, ids):
                return sp.gumbel_field(seed, pos + depth, ids)

            if route == "R1":
                tail = tuple((root + i) % 9 for i in range(1, width))
                tree = chain(root, tail)
            elif route == "R2":
                tree = sp.build_hybrid_tree(row, Votes(), root, COUPLED, width, no_stop,
                                            gumbel_fn=noise)
            elif route == "R3":
                tree = sp.build_neural_tree(row, COUPLED, width, no_stop, root=root,
                                            gumbel_fn=noise)
            else:
                tree = chain(root, ())
            assert tree.route == route
            decision = sp.verify_tree_exact(tree, logits[list(tree.tokens)], sampling, pos, None)
            matched[route] += decision.matched
            for token in decision.emitted:
                serial = sp.verify_tree_exact(chain(serial_root, ()), logits[[serial_root]],
                                              sampling, pos, None)
                assert token == serial.bonus
                serial_root = serial.bonus
                pos += 1
            root = decision.bonus
            assert root == serial_root
    assert all(matched[r] > 0 for r in ("R1", "R2", "R3")) and matched["R4"] == 0


@pytest.mark.parametrize("argmax_only", (False, True))
def test_greedy_terminal_and_budget_leave_bonus_pending(argmax_only):
    tree = chain(3, (2, 4, 1))
    rows = np.array([2, 4, 1, 0])
    if not argmax_only:
        rows = np.eye(5)[rows]
    sampling = sp.SamplingConfig(GREEDY, terminal_ids=(1,))
    full = sp.verify_tree_exact(tree, rows, sampling, 7, None)
    assert full == sp.Decision((0, 1, 2), (2, 4, 1), 1, True, 2)
    cut = sp.verify_tree_exact(tree, rows, sampling, 7, None, max_tokens=2)
    assert cut == sp.Decision((0, 1), (2, 4), 4, False, 1)
    with pytest.raises(ValueError):
        sp.verify_tree_exact(tree, rows, sampling, 7, None, max_tokens=0)


def test_q_fused_duplicate_mass_gate_splice_limit_and_single_cut():
    row = sp.DraftRow(np.array([4, 2, 4]), np.zeros(3), 1000.)
    votes = {9: .7, 1: .1, 0: .1, 7: .1}
    ids, q = sp.q_fused(row, votes, lambda t: t == 7, temperature=.8,
                        nucleus=False, max_splice=2)
    # Equal copy votes break ties by token ID. Ignored votes do not consume mass.
    lam = .55 * np.sqrt(1. - 2/3)
    expected = {4: (1 - lam) * 2/3, 2: (1 - lam) / 3, 9: lam * 7/8, 0: lam / 8}
    assert set(ids) == set(expected)
    np.testing.assert_allclose(q, [expected[t] for t in ids], rtol=0., atol=1e-12)
    altered = replace(row, lse=-1000.)
    _, q2 = sp.q_fused(altered, votes, lambda t: t == 7, temperature=.8,
                       nucleus=False, max_splice=2)
    np.testing.assert_allclose(q, q2, rtol=0., atol=1e-12)
    # Token 2 would be discarded by a neural-only cutoff before mixing.
    row = sp.DraftRow(np.array([1, 2]), .8 * np.log([.96, .04]), 37.)
    ids, q = sp.q_fused(row, {2: .4}, no_stop, temperature=.8, nucleus=True,
                        confidence_gate=False)
    np.testing.assert_array_equal(ids, [1, 2])
    np.testing.assert_allclose(q, [.576, .424], rtol=0., atol=1e-12)


@pytest.mark.parametrize("mode", (GREEDY, COUPLED, REJECTION))
def test_dynamic_votes_cover_every_expanded_path(mode):
    queries, expanded = [], []

    class Votes:
        def query_votes(self, prefix):
            queries.append(prefix)
            return {4 if prefix[-1] == 3 else 3: .7}

    def row(path):
        expanded.append(path)
        return sp.DraftRow(np.array([1, 2]), np.array([2., 1.]), 2.5)

    tree = sp.build_hybrid_tree(row, Votes(), 0, mode, 8, no_stop,
                                gumbel_fn=lambda depth, ids: sp.gumbel_field(6, depth, ids),
                                rng=np.random.default_rng(7))
    sp.validate_tree(tree, 5, ())
    assert () in expanded and any(expanded)
    assert {(0, *p) for p in expanded}.issubset(queries)
    assert all((0, *path) in queries for path in tree.laws)


@pytest.mark.parametrize("mode", (GREEDY, COUPLED))
def test_ranked_widths_share_expansion_but_swap_leaves_independently(mode):
    class Votes:
        def __init__(self):
            self.queries = []
            self.ranks = 0

        def candidates(self, root):
            return {(3,): .99}

        def rank(self, candidates):
            self.ranks += 1
            return candidates

        def query_votes(self, prefix):
            self.queries.append(prefix)
            return {3: .99} if prefix == (0,) else {}

    def noise(depth, ids):
        return sp.gumbel_field(6, depth, ids)

    expanded = []

    def row(path):
        expanded.append(path)
        return sp.DraftRow(np.array([1, 2]), np.log([.9, .1]), 0.)

    widths = (4, 8, 12)
    votes = Votes()
    trees = sp.build_hybrid_trees(row, votes, 0, mode, reversed(widths), no_stop,
                                  gumbel_fn=noise)
    assert tuple(trees) == widths
    assert 0 < len(expanded) == len(set(expanded)) <= 11
    assert votes.ranks == 1
    assert len(votes.queries) == len(set(votes.queries))
    assert trees[4].paths == ((), (1,), (1, 1), (3,))
    assert trees[12].paths[3] == (1, 1, 1)
    for width, tree in trees.items():
        sp.validate_tree(tree, 4, ())
        assert tree == sp.build_hybrid_tree(row, Votes(), 0, mode, width, no_stop,
                                            gumbel_fn=noise)


def test_rejection_width_must_be_fixed_before_sampling():
    with pytest.raises(ValueError, match="one preselected width"):
        sp.build_hybrid_trees(None, None, 0, REJECTION, (4, 8), no_stop,
                              rng=np.random.default_rng(7))


def test_ranked_swap_replaces_lower_gain_leaf_without_orphaning_prefix():
    class Votes:
        def query_votes(self, prefix):
            return {3: .9} if prefix == (0,) else {}

    def row(path):
        return sp.DraftRow(np.array([1, 2]), np.log([.9, .1]), 0.)

    neural = sp.build_neural_tree(row, GREEDY, 3, no_stop)
    assert neural.paths == ((), (1,), (1, 1))
    hybrid = sp.build_hybrid_tree(row, Votes(), 0, GREEDY, 3, no_stop)
    assert hybrid.paths == ((), (1,), (3,))
    assert hybrid.parents == (-1, 0, 0)
    sp.validate_tree(hybrid, 4, ())


def test_reserved_sibling_boost_draws_only_after_pop():
    events = []

    class Votes:
        def query_votes(self, prefix):
            events.append(prefix)
            return {3: .9} if prefix == (0,) else {}

    class Draws:
        draws = iter((.55, .1))

        def random(self):
            events.append("draw")
            return next(self.draws)

    row = sp.DraftRow(np.array([1, 2]), np.zeros(2), 1.)
    tree = sp.build_hybrid_tree(lambda path: row, Votes(), 0, REJECTION, 3, no_stop,
                                rng=Draws())
    assert events == [(0,), "draw", (0, 1), "draw"]
    assert tree.paths == ((), (1,), (3,))
    first, second = tree.laws[()]
    masked = first.probs.copy()
    masked[first.ids == 1] = 0.
    np.testing.assert_array_equal(second.ids, first.ids)
    np.testing.assert_allclose(second.probs, masked / masked.sum(), rtol=0., atol=1e-12)


def test_rejection_point_extension_beyond_neural_depth():
    class Votes:
        def query_votes(self, prefix):
            return {prefix[-1] + 1: .8}

    def row(path):
        assert path == ()
        return sp.DraftRow(np.array([1]), np.zeros(1), 0.)

    tree = sp.build_hybrid_tree(row, Votes(), 0, REJECTION, 5, no_stop,
                                rng=np.random.default_rng(99), max_depth=1)
    assert tree.tokens == (0, 1, 2, 3, 4)
    assert tree.laws[()][0].kind == "categorical"
    assert all(tree.laws[p][0].kind == "dirac" for p in tree.paths[1:-1])
    rows = np.eye(6)[[1, 2, 3, 4, 5]] * 100
    decision = sp.verify_tree_exact(tree, rows, sp.SamplingConfig(REJECTION), 0,
                                    np.random.default_rng(17))
    assert decision.emitted == (1, 2, 3, 4, 5)


def test_renewal_reward_and_sunk_cost_widths():
    costs = sp.M5U_DRAFT_COSTS
    assert costs.verify_ms == {1: 11.82, 2: 12.46, 4: 13.79, 8: 16.02, 12: 21.48, 16: 27.26}
    assert costs.draft_ms == {4: 1.63, 8: 1.58, 12: 1.58}
    router = sp.AdaptiveRouter()
    assert router.rho == pytest.approx(2.55 / (16.02 + 1.58))
    assert router.choose({}, has_draft=False).route == "R4"
    neural = router.choose({})
    assert (neural.route, neural.width) == ("R3", 8)
    assert router.choose({16: 10.}).route == "R1"
    hybrid = router.choose({4: 1.75})
    assert hybrid.route == "R2"
    threshold = 13.79 / 11.82
    serial = router.post(hybrid, {4: threshold - 1e-8, 8: 6.})
    assert serial.route == "R4" and serial.cost == 11.82 + costs.draft_ms[hybrid.width]
    assert router.post(hybrid, {4: threshold, 8: 1.2}).width == 4
    assert router.post(hybrid, {4: 2., 8: 2.5, 12: 3.}).width == 8
    assert router.post(hybrid, {4: 2., 8: 2.5, 12: 4.}).width == 12
    router.observe(neural, (4, 5))
    assert router.rho == pytest.approx(4.55 / (16.02 + 1.58 + neural.cost))
    # A transient high-rho copy burst must not push non-copy rounds down to R4.
    r1_burst = router.choose({16: 16.})
    assert r1_burst.route == "R1"
    for _ in range(4):
        router.observe(r1_burst, tuple(range(16)))
    assert router.rho > 0.45
    assert router.choose({}).route == "R3"
    # Conversely, low episode rho must not over-spend on a wider lower-tok/s M=16.
    low_rho = sp.AdaptiveRouter()
    low_rho.observe(low_rho.choose({}, has_draft=False), (1,))
    assert low_rho.choose({8: 4.0, 16: 5.0}, has_draft=False).width == 8
    # Shared-key R2/R3 shadow trees use Kaplan-Meier conditional exposure (stop at first miss).
    shadow_r = sp.AdaptiveRouter()
    r3_act = shadow_r.choose({})
    shadow_tree = sp.CandidateTree((0, 1, 2, 3), (-1, 0, 1, 2), {}, 4, "R3", 2.0)
    shadow_r.observe(r3_act, (1, 9), shadows=(shadow_tree,))
    counts = shadow_r._counts[("R3", 0, 0)]
    assert counts[0, 0] == 1 and counts[1, 0] == 1 and counts[1, 1] == 1 and counts[1, 2] == 0


@pytest.mark.parametrize("mode", (COUPLED, REJECTION))
def test_sampling_protects_neural_and_scores_unchosen_copies(mode):
    router = sp.AdaptiveRouter(sampling=sp.SamplingConfig(mode))
    neural = router.choose({8: 4.5})
    assert neural.route in ("R2", "R3") and neural.length >= 4.5
    assert router.choose({8: 7.5}).route == "R1"
    copies = {4: chain(9, [1, 2, 3], forecast=2.)}
    router.observe(neural, [1], copies)
    assert router.estimate("R1", 4, 2.) == 2.
    router.observe(neural, [2, 3])
    assert router.estimate("R1", 4, 2.) > 2.
    buffers = tuple(router._counts.values())
    receipt = router.wipe()
    assert buffers and receipt.all_zero and all(not a.any() for a in buffers)
    assert router.estimate("R1", 4, 2.) == 2.


class _SessionTarget:
    capabilities = sp.Capabilities(256, (255,), WIDTHS, 7, 16, "none")

    def __init__(self, failure=None):
        self.failure = failure
        self.history = []
        self.handle = None
        self.routes = []
        self.aborted = self.wipes = 0

    def cost_model(self, ctx_len):
        return sp.M5U_DRAFT_COSTS

    def embed_proj(self, token_ids):
        return np.eye(256)[list(token_ids)]

    def prefill(self, prompt):
        assert not self.history
        self.history.extend(prompt)
        if self.failure == "prefill":
            raise RuntimeError("prefill")
        return tuple(enumerate(prompt))

    def verify_tree(self, tree, *, return_taps, return_argmax):
        assert self.handle is None
        self.handle = tree
        self.routes.append((tree.route, return_taps))
        ids = (np.asarray(tree.tokens) + 1) % 256
        if self.failure == "invalid":
            ids[0] = 256
        return tree, ids if return_argmax else 100. * np.eye(256)[ids]

    def commit_path(self, handle, path_nodes, emitted):
        assert self.handle is handle
        assert len(path_nodes) == len(emitted) and path_nodes[0] == 0
        inputs = tuple(handle.tokens[i] for i in path_nodes)
        assert inputs[1:] == emitted[:-1]
        assert all(handle.parents[b] == a for a, b in zip(path_nodes, path_nodes[1:]))
        if self.failure == "commit":
            raise RuntimeError("commit")
        taps = tuple(enumerate(inputs, len(self.history)))
        self.history.extend(inputs)
        self.handle = None
        return taps

    def abort_verify(self, handle):
        assert self.handle is handle
        self.aborted += 1
        self.handle = None

    def wipe(self):
        self.wipes += 1
        self.history.clear()
        assert self.handle is None
        return sp.WipeReceipt(0, True, 0)


class _SessionDraft:
    """Defer processing authoritative tap/token pairs until the next neural call."""
    capabilities = replace(_SessionTarget.capabilities, relay="scan", max_draft_depth=3)
    supports_prefix_relay = True

    def __init__(self, failure=None):
        self.failure = failure
        self.cursor = self.releases = self.wipes = 0
        self.pending, self.repairs, self.commits = [], [], []
        self.live = False

    def on_prefill(self, prompt_ids, prefill_taps, shortlist):
        assert tuple(enumerate(prompt_ids)) == prefill_taps
        assert not self.pending and self.cursor == 0
        self.cursor = len(prompt_ids)

    def on_target_commit(self, emitted_tokens, commit_taps, shortlist):
        assert len(emitted_tokens) == len(commit_taps)
        assert set(emitted_tokens) <= set(shortlist.active_ids())
        for token, (pos, source) in zip(emitted_tokens, commit_taps):
            assert pos == self.cursor + len(self.pending)
            assert token == (source + 1) % 256
            if self.pending:
                assert source == self.pending[-1][1]
            self.pending.append((source, token))
        self.commits.append(len(emitted_tokens))

    def prepare_round(self, root, pos, shortlist):
        assert not self.live and pos == self.cursor + len(self.pending)
        if self.pending:
            assert self.pending[-1][1] == root
        self.repairs.append(len(self.pending))
        self.cursor = pos
        self.pending.clear()
        self.live = True

        def row(path):
            assert self.live and len(path) < self.capabilities.max_draft_depth
            if self.failure == "row":
                raise RuntimeError("row")
            token = ((path or (root,))[-1] + 1) % 256
            return sp.DraftRow(np.array([token]), np.zeros(1), 0.)

        return row

    def relay_from_prefix(self, root, prefix_tokens, max_m, pos, shortlist):
        base = (prefix_tokens or (root,))[-1]
        rows = tuple(sp.DraftRow(np.array([(base + i + 1) % 256]), np.zeros(1), 0.)
                     for i in range(max_m))
        return sp.RelayResult(prefix_tokens, rows)

    def release_round(self):
        assert self.live
        self.live = False
        self.releases += 1

    def wipe(self):
        assert not self.live
        self.wipes += 1
        self.pending.clear()
        self.cursor = 0
        if self.failure == "wipe":
            raise RuntimeError("wipe")
        return sp.WipeReceipt(0, True, 0)


@pytest.mark.parametrize("mode", (GREEDY, COUPLED, REJECTION))
@pytest.mark.parametrize("tier,neural", [(True, False), (False, True), (True, True), (False, False)])
def test_session_modes_budget_and_terminal(mode, tier, neural):
    target = _SessionTarget()
    draft = _SessionDraft() if neural else None
    session = sp.TieredSpeculator(target, draft, use_tier0=tier, table=BYTES, static_ids=(0,))
    with session.start_episode((245, 246), sp.SamplingConfig(mode, seed=13)):
        assert session.generate(0) == () and not target.routes
        assert session.generate(2) == (247, 248)
        assert target.history == [245, 246, 247]
        assert session.generate(12) == tuple(range(249, 256))
        assert session.generate(1) == ()
        assert target.history == list(range(245, 255))
        assert all(taps == neural for _, taps in target.routes)
        if tier:
            assert not session.tier0.history
        if neural:
            assert sum(draft.commits) == 9
            assert draft.releases == len(draft.repairs)
        assert sum(r.emitted for r in session.telemetry.rounds) == 9
    assert session.wipe().all_zero and target.wipes == 1
    assert not target.history and (not neural or not draft.pending)


def test_session_lazy_qwen4_eagle_repair_across_copy_hybrid_copy_serial():
    target, draft = _SessionTarget(), _SessionDraft()
    assert isinstance(target, sp.TargetAdapter) and isinstance(draft, sp.DraftAdapter)
    assert draft.supports_prefix_relay
    target.capabilities = replace(target.capabilities, verify_widths=(1, 4))
    prompt = (*range(40, 81), 40, 41)
    routes = ("R1", "R2", "R1", "R4")
    script = iter(routes)
    with sp.TieredSpeculator(target, draft, table=BYTES) as session:
        session.start_episode(prompt)

        def choose(copies, *, has_draft):
            assert has_draft
            route = next(script)
            if route == "R1":
                assert 4 in copies
            return sp.Action(route, 1 if route == "R4" else 4, 14., 3.)

        session.router.choose = choose
        assert session.generate(13) == tuple(range(42, 55))
        assert target.routes == [(route, True) for route in routes]
        assert draft.repairs == [4] and draft.releases == 1
        assert draft.commits == [4, 4, 4, 1]
        assert draft.pending == [(i, i + 1) for i in range(45, 54)]
        assert target.history == [*prompt, *range(42, 54)]
    assert not draft.pending and not target.history


def test_session_isolation_receipt_and_scrubbed_aliases():
    target, draft = _SessionTarget(), _SessionDraft()
    session = sp.TieredSpeculator(target, draft, table=BYTES, static_ids=(0,))
    with session.start_episode((65, 66), evidence_pages=((100, 101, 102),)):
        assert session.generate(5) == tuple(range(67, 72))
        ids = session.shortlist.active_ids()
        vectors = session.tier0.pages[0][1]
        counts = tuple(session.router._counts.values())
        history = session.tier0.history
        assert history and counts and vectors.any() and 101 in ids
    receipt = session.wipe()
    assert receipt.all_zero and receipt.wiped_bytes >= ids.nbytes + vectors.nbytes
    assert not history and not ids.any() and not vectors.any()
    assert all(not c.any() for c in counts)
    assert session.wipe() == receipt and target.wipes == draft.wipes == 1
    with session.start_episode((1, 2)):
        assert session.tier0.history == [1] and not session.tier0.pages
        assert 101 not in session.shortlist.active_ids()
        assert not session.router._counts
    audit = session.audit_isolation()
    assert audit.all_zero and not audit.cross_episode_matches
    proof = audit.proof
    assert isinstance(proof, StaticIsolationProof)
    assert proof.ephemeral_only and proof.complete_wipe_plan and proof.zero_persistent_handles
    assert proof.readonly_weights and proof.passive_ops_only and proof.causal_active_m_closed
    assert sum(n for _, _, n in proof.wipe_manifest) == proof.episode_slot_bytes > 0


def test_open_book_projects_only_needed_tokens_and_wipes_cached_rows(monkeypatch):
    class CountingTarget(_SessionTarget):
        calls = []
        basis = np.eye(256, dtype=np.float32)

        def embed_proj(self, token_ids):
            self.calls.append(tuple(token_ids))
            return self.basis[list(token_ids)]

    target = CountingTarget()
    session = sp.TieredSpeculator(target, table=BYTES)
    page = tuple(range(100, 164))
    prompt = (32,) * 128 + tuple(range(1, 9))
    with session.start_episode(prompt, evidence_pages=(page,)):
        tier = session.tier0
        atoms = tier.atoms
        assert atoms is not None and target.calls == [page]
        assert tier.needs_anchor(8)
        session._copies()
        assert tier.atoms is atoms
        assert target.calls == [page, tuple(range(1, 9))]
        cache = session._projections
        assert len(cache.by_token) == 8
        np.testing.assert_allclose(cache.by_token[8], target.basis[8], atol=1e-5)
        target.calls.clear()
        session._copies()
        assert not target.calls  # Same root, already projected.
        tier.commit(8)
        session._root = 32
        assert not tier.needs_anchor(32)
        session._copies()
        assert not target.calls  # A frequent root is ineligible.
        session._root = 9
        session._copies()
        assert target.calls == [(9,)] and list(cache.by_token) == list(range(2, 10))
        assert cache.rows.any()

        # A page refresh still runs after eight commits, even when a long
        # exact match rules out the more expensive anchor comparison.
        tier.extend(range(100, 107))
        session._root = 107
        assert tier.needs_anchor(107)
        monkeypatch.setattr(tier, "_anchor", lambda *args: pytest.fail("long exact match"))
        session._copies()
        assert tier.selected_at == len(tier.history)
        assert tier.idf(107) >= 3.5 and not tier.needs_anchor(107)
        assert target.calls == [(9,)]  # Page vectors are already projected.
        assert list(cache.by_token) == list(range(100, 108))
        mounted = tier.page_vectors[107]
        np.testing.assert_allclose(cache.by_token[107], mounted, atol=1e-5)
        assert mounted.any() and cache.by_token[107] is mounted
        # LRU token appearing after uncached tokens in get_many must not be evicted before use.
        lru_tok = next(iter(cache.by_token))
        rows = cache.get_many((200, 201, lru_tok), tier.page_vectors, target.embed_proj)
        assert len(rows) == 3 and lru_tok in cache.by_token
        np.testing.assert_allclose(rows[2], target.basis[lru_tok], atol=1e-5)
        scores = tier._page_scores[0]
        windows = tier._window_pages
        assert windows and scores.any()
        np.testing.assert_allclose(scores[tier._score_row[107]], tier.centered[0] @ tier._page_unit[107],
                                   rtol=1e-5, atol=1e-5)
        assert tier.active_pages == tier._select_window([tier.page_vectors[t] for t in range(100, 108)])
    assert session.wipe().all_zero and not cache.by_token
    assert not cache.rows.view(np.uint8).any() and not mounted.view(np.uint8).any()
    assert not windows and not scores.any()
    assert not tier.page_vectors and not tier._page_unit and not tier._fivegrams


def test_session_canary_detects_dirty_adapter_even_with_clean_receipt():
    class DirtyTarget(_SessionTarget):
        leaked = False

        def prefill(self, prompt):
            self.leaked |= len(prompt) > 2
            return super().prefill(prompt)

        def verify_tree(self, tree, **options):
            handle, ids = super().verify_tree(tree, **options)
            if self.leaked:
                ids[0] = 17
            return handle, ids

    session = sp.TieredSpeculator(DirtyTarget(), table=BYTES)
    audit = session.audit_isolation()
    assert audit.cross_episode_matches > 0 and not audit.proof.ephemeral_only
    with pytest.raises(RuntimeError, match="quarantined"):
        session.start_episode((1,))


@pytest.mark.parametrize("failure", ["prefill", "row", "invalid", "commit", "wipe", "body"])
def test_session_exception_aborts_releases_and_wipes(failure):
    target, draft = _SessionTarget(failure), _SessionDraft(failure)
    session = sp.TieredSpeculator(target, draft, use_tier0=False, static_ids=(1,))
    error = ValueError if failure == "invalid" else RuntimeError
    ids = None
    with pytest.raises(error, match="vocabulary" if failure == "invalid" else failure):
        with session.start_episode((20, 21)):
            ids = session.shortlist.active_ids()
            if failure == "body":
                raise RuntimeError("body")
            session.generate(2)
    assert target.aborted == int(failure in ("invalid", "commit"))
    assert draft.releases == int(failure not in ("prefill", "body"))
    assert target.wipes == draft.wipes == 1
    assert not target.history and not draft.pending and not draft.live
    assert ids is None or not ids.any()
    with pytest.raises(RuntimeError):
        session.generate(1)
    if failure != "body":
        assert session.wipe().all_zero == (failure != "wipe")
        with pytest.raises(RuntimeError, match="quarantined"):
            session.start_episode((1,))


@pytest.mark.parametrize("all_zero,matches", [(False, 0), (True, 1), (False, 1)])
@pytest.mark.parametrize("cleanup", ["direct", "exit", "body_error", "audit"])
def test_session_dirty_receipt_quarantines_even_after_repeated_wipe(all_zero, matches, cleanup):
    class DirtyTarget(_SessionTarget):
        def wipe(self):
            super().wipe()
            return sp.WipeReceipt(0, all_zero, matches)

    target = DirtyTarget()
    session = sp.TieredSpeculator(target, table=BYTES)
    if cleanup == "direct":
        session.start_episode((1,))
        assert session.generate(1) == (2,)
    elif cleanup == "exit":
        with pytest.raises(RuntimeError, match="wipe"):
            with session.start_episode((1,)):
                assert session.generate(1) == (2,)
    elif cleanup == "body_error":
        with pytest.raises(ValueError, match="body"):
            with session.start_episode((1,)):
                raise ValueError("body")
    else:
        assert not session.audit_isolation().proof.ephemeral_only

    receipt = session.wipe()
    assert receipt.all_zero == all_zero and receipt.cross_episode_matches == matches
    assert session.wipe() == receipt
    with pytest.raises(RuntimeError, match="quarantined"):
        session.start_episode((2,))
    assert target.wipes == 1


@pytest.mark.parametrize("mode", (GREEDY, COUPLED, REJECTION))
@pytest.mark.parametrize("row_delta,width", [(0, 2), (0, 257), (-1, 256), (1, 256)])
def test_session_aborts_malformed_target_logits(mode, row_delta, width):
    class WrongShape(_SessionTarget):
        def verify_tree(self, tree, **options):
            handle, _ = super().verify_tree(tree, **options)
            return handle, np.zeros((len(tree.tokens) + row_delta, width))

    target = WrongShape()
    session = sp.TieredSpeculator(target, use_tier0=False)
    # The root fits even the truncated vocabulary. Only the declared size catches it.
    with pytest.raises(ValueError, match="vocabulary|row"):
        with session.start_episode((0,), sp.SamplingConfig(mode)):
            session.generate(1)
    assert target.aborted == target.wipes == 1 and target.handle is None
    with pytest.raises(RuntimeError, match="quarantined"):
        session.start_episode((1,))


@pytest.mark.parametrize("problem", ["extra", "missing", -1, 256])
def test_session_checks_all_argmax_rows_before_commit(problem):
    class BadArgmax(_SessionTarget):
        def verify_tree(self, tree, **options):
            handle, ids = super().verify_tree(tree, **options)
            assert len(ids) > 1
            if problem == "extra":
                ids = np.append(ids, 0)
            elif problem == "missing":
                ids = ids[:-1]
            else:
                ids[-1] = problem  # Outside the one-token output budget.
            return handle, ids

    target = BadArgmax()
    session = sp.TieredSpeculator(target, _SessionDraft(), use_tier0=False)
    with pytest.raises(ValueError, match="vocabulary|row"):
        with session.start_episode((0,)):
            session.generate(1)
    assert target.aborted == target.wipes == 1 and target.handle is None


@pytest.mark.parametrize("mode", (GREEDY, COUPLED))
def test_session_drafts_all_deterministic_widths_together(monkeypatch, mode):
    calls = []

    def build(row, tier, root, mode, widths, stop, **options):
        calls.append(tuple(widths))
        return sp.build_hybrid_trees(row, tier, root, mode, widths, stop, **options)

    monkeypatch.setattr("selkie.speculate.session.build_hybrid_trees", build)
    session = sp.TieredSpeculator(_SessionTarget(), _SessionDraft(), use_tier0=False)
    with session.start_episode((0,), sp.SamplingConfig(mode)):
        assert session.generate(1) == (1,)
        assert calls == [session.router.widths("R3")]


def test_session_times_copy_planning_in_microseconds(monkeypatch):
    session = sp.TieredSpeculator(_SessionTarget(), table=BYTES)
    copies = session._copies
    clock = 100

    def timed_copies():
        nonlocal clock
        clock += 12_500
        return copies()

    monkeypatch.setattr("selkie.speculate.session.thread_time_ns", lambda: clock)
    monkeypatch.setattr(session, "_copies", timed_copies)
    with session.start_episode((0,)):
        assert session.generate(1) == (1,)
        assert session.telemetry.rounds[0].tier0_cpu_us == 12.5


def test_roundoff_cannot_create_a_miss_without_residual_support():
    p = np.array([.1, .2, .7])
    law = sp.OfferLaw(np.arange(3), np.nextafter(p, np.inf))
    for token in law.ids:
        masses, miss, error, kl, rest = sp.offer_masses_q([token], p, [law])
        assert masses == [1.] and not miss and not rest.any()
        assert error < 1e-12 and kl <= 1e-12


def test_unsigned_draft_with_signed_splice_retains_integer_support():
    row = sp.DraftRow(np.array([1, 2], np.uint64), np.zeros(2), 0.)
    ids, q = sp.q_fused(row, {3: .6}, no_stop, temperature=.8, nucleus=True)
    assert ids.dtype == np.intp and set(ids) == {1, 2, 3}
    sp.gumbel_field(9, 1, ids)
    sp.offer_masses_q([3], np.full(4, .25), [sp.OfferLaw(ids, q)])
    with pytest.raises(ValueError):
        sp.q_fused(replace(row, ids=np.array([1, 2**63], np.uint64)),
                   {}, no_stop, temperature=.8, nucleus=False)


def test_copy_law_alias_zeroed_on_wipe():
    index = sp.Tier0Speculator(BYTES)
    index.extend(b"abcd!a")
    view = index.propose_plans(98, (4,))[4].laws[()][0].ids
    assert list(view) == [99]
    assert index.wipe().all_zero
    assert not view.any()


def test_lazy_module_is_absent_on_plain_import():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-B", "-c", """
import sys
import selkie
assert "selkie.speculate" not in sys.modules
assert selkie.speculate is sys.modules["selkie.speculate"]
"""], check=True)


@pytest.mark.parametrize("ids,probs,kind", [
    ([0, 0], [.5, .5], "categorical"),
    ([0, -1], [.4, .6], "categorical"),
    ([0, 2], [.4, .6], "categorical"),
    ([0, 1], [-.2, 1.2], "categorical"),
    ([0, 1], [.2, .2], "categorical"),
    ([0, 1], [0., 1.], "categorical"),
    ([0, 1], [.5, .5], "dirac"),
    ([0], [np.nan], "dirac"),
])
def test_invalid_proposal_laws_are_rejected(ids, probs, kind):
    law = sp.OfferLaw(np.array(ids), np.array(probs), kind)
    with pytest.raises(ValueError):
        sp.offer_masses_q([0], np.array([.4, .6]), [law])


def test_random_adaptive_proposals_integrate_to_the_full_target():
    """Independent exhaustive check, including EOS and a target-only token."""
    rng = np.random.default_rng(64)
    for _ in range(100):
        p = sp.target_nucleus(rng.normal(size=8), .8, .95)
        row = sp.DraftRow(np.array([0, 1, 2, 2]), rng.normal(size=4), 0.)
        ids, q = sp.q_fused(row, {3: .4, 7: .5}, lambda t: t == 7,
                            temperature=.8, nucleus=True)
        first = sp.OfferLaw(ids, q)
        total = np.zeros_like(p)
        # Adapt the second law to the realized first sibling and reserve
        # a point mass only after observing the two categorical draws.
        for a, weight in zip(ids, q):
            support = np.array([t for t in (*ids, 4) if t != a])
            second = sp.OfferLaw(support, rng.dirichlet(np.ones(len(support))))
            for b, conditional in zip(support, second.probs):
                c = 5 if b == 4 else 4
                tokens = [a, b, c]
                laws = [first, second, sp.OfferLaw.dirac(c)]
                masses, miss, _, _, residual = sp.offer_masses_q(tokens, p, laws)
                total[tokens] += weight * conditional * np.asarray(masses)
                total += weight * conditional * miss * residual
        np.testing.assert_allclose(total, p, rtol=0, atol=1e-12)


def test_repeated_bigram_keeps_all_budgets_and_wipes_indexes():
    index = sp.Tier0Speculator(BYTES)
    index.extend(b" " * 4096)
    choices = [c for c in index.candidates(32) if c.source == "exact"]
    assert [(len(c.tail), c.order) for c in choices] == [
        (size, 4096 - size) for size in (1, 3, 7, 11, 15)]
    run = index.live
    positions, ends = run.positions[32], run.bigrams[32, 32]
    assert len(positions) == 3 and len(ends) == 4095
    assert len(run.matches) <= 16
    index.wipe()
    assert not (positions or ends or run.positions or run.bigrams or run.matches or run.starts)


def test_interrupted_spaces_keep_boundary_and_full_window_counts():
    index = sp.Tier0Speculator(BYTES)
    index.extend(b" " * 128 + b"X" + b" " * 31)
    index.candidates(32)
    # End positions 31 through 127 tie. Only the newest one precedes X.
    assert list(index._exact(index._matches)) == [
        (tuple(b"X" + b" " * 14), 32, 1, 97), (tuple(b" " * 15), 32, 96, 97)]


def test_bigram_recency_frequency_and_older_longer_suffix():
    index = sp.Tier0Speculator(BYTES)
    index.extend(b"JAB" + b"o" * 15 + (b"QAB" + b"p" * 15) * 128 +
                 b"RAB" + b"z" * 15 + b"TA")
    index.candidates(ord("B"))
    assert list(index._exact(index._matches)) == [
        (tuple(b"z" * 15), 2, 1, 130), (tuple(b"p" * 15), 2, 128, 130)]
    index.extend(b"JA")
    index.candidates(ord("B"))
    assert list(index._exact(index._matches)) == [(tuple(b"o" * 15), 3, 1, 1)]


def test_new_continuation_recovers_older_suffix_after_pruning():
    index = sp.Tier0Speculator(BYTES)
    index.extend(b" " * 30 + b"XYZ" + b" " * 256)
    # The old spaces lost to a longer full window. Only they precede X.
    assert 29 not in index.live.matches
    branch = index._collect(ord("X"), (32,), False)
    committed = index.candidates(ord("X"))
    for proposals in (branch, committed):
        assert [(c.order, bytes(c.tail[:2])) for c in proposals
                if c.source == "exact"] == [(31, b"YZ")]


def test_random_suffix_orders_against_direct_matching():
    """An independent oracle checks every eligible lookahead budget."""
    rng = np.random.default_rng(155)
    table = sp.ByteTable([b""] * 9)
    for _ in range(100):
        history = rng.integers(0, 4, 64).tolist()
        root = int(rng.integers(4))
        index = sp.Tier0Speculator(table)
        index.extend(history)
        choices = [c for c in index.candidates(root) if c.source == "exact"]
        suffix = history + [root]
        oracle = {}
        for end in range(2, len(history)):
            length = 0
            while length < end and history[end - 1 - length] == suffix[-1 - length]:
                length += 1
            if length >= 2:
                oracle[end] = length
        assert bool(choices) == bool(oracle)
        seen = set()
        for width in (1, 3, 7, 11, 15):
            valid = [end for end in oracle if end + width <= len(history)]
            if not valid:
                continue
            end = max(valid, key=lambda i: (oracle[i], i))
            tail = tuple(history[end:end + 15])
            if tail not in seen:
                assert any(c.tail == tail and c.order == oracle[end] for c in choices)
            seen.update(c.tail for c in choices if c.order >= oracle[end])
        index.wipe()


@pytest.mark.parametrize("period", [b"ab", b"abcab!", b"123456789", b"def f(x):\n    return x + 1\n"])
def test_interrupted_periods_match_exhaustive_orders_counts_and_recency(period):
    index = sp.Tier0Speculator(BYTES)
    history = list(period * 80 + b"!" + period * 7 + b"?")
    index.extend(history)
    for root in period * 2 + b"!" + period[:3]:
        # Retain every end, including old bigrams outside a recent-64 cap.
        suffix = history + [root]
        matches = {}
        for end in range(len(history) - 2, 0, -1):
            order = 0
            while order <= end and history[end-order] == suffix[-1-order]:
                order += 1
            if order >= 2:
                matches[end] = order, 1
        index.candidates(root)
        assert list(index._exact(index._matches)) == list(index._exact([(index.live, matches)]))
        index.commit(root)
        history.append(root)
    run = index.live
    trigram = max(run.trigrams.values(), key=len)
    assert len(trigram) > 64 and run.periods
    index.wipe()
    assert not (trigram or run.trigrams or run.periods or run.full_ends)


def test_only_speculation_and_contracts_are_internal_dependencies():
    import ast
    from importlib.util import resolve_name
    from pathlib import Path

    for path in Path(sp.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                name = resolve_name("." * node.level + (node.module or ""), sp.__name__)
                imports = [name]
            elif isinstance(node, ast.Import):
                imports = [a.name for a in node.names]
            else:
                continue
            for name in imports:
                if name.partition(".")[0] == "selkie":
                    assert name == "selkie.contracts" or name.startswith("selkie.speculate."), path


def test_lazy_laws_populate_matches_eager_plans_exact():
    for mode in sp.DecodeMode:
        eager = sp.Tier0Speculator(BYTES, mode=mode)
        lazy = sp.Tier0Speculator(BYTES, mode=mode)
        seq = (b"def alpha(x):\n    return x + 1\n"
               b"def alpha(x):\n    return x + 2\n"
               b"def beta(x):\n    return x + 1\n"
               b"def alpha(")
        eager.extend(seq)
        lazy.extend(seq)
        for root in b"x):\n":
            p_eager = eager.propose_plans(root, WIDTHS, include_laws=True)
            p_lazy = lazy.propose_plans(root, WIDTHS, include_laws=False)
            assert list(p_eager) == list(p_lazy)
            for w, tree in p_lazy.items():
                assert not tree.laws
                lazy.populate_laws(tree)
                ref = p_eager[w]
                assert (tree.tokens, tree.parents, tree.source_tags) == (
                    ref.tokens, ref.parents, ref.source_tags)
                assert tree.forecast_el == pytest.approx(ref.forecast_el, abs=1e-12)
                assert set(tree.laws) == set(ref.laws)
                for path, laws in ref.laws.items():
                    assert [int(l.ids[0]) for l in tree.laws[path]] == [int(l.ids[0]) for l in laws]
            eager.commit(root)
            lazy.commit(root)


def test_router_nearby_forecasts_are_independent_across_episodes():
    def estimate(forecast):
        router = sp.AdaptiveRouter()
        router.observe(router.choose({}), (1, 2))
        result = router.estimate("R3", 8, forecast)
        assert router.wipe().all_zero
        return result

    lower = estimate(2.3141591)
    upper = estimate(2.3141594)
    assert lower < upper
    assert estimate(2.3141591) == pytest.approx(lower, abs=1e-12)


def test_serial_only_session_with_branching_copy_history():
    target = _SessionTarget()
    target.capabilities = replace(target.capabilities, verify_widths=(1,))
    session = sp.TieredSpeculator(target, table=BYTES)
    with session.start_episode(tuple(b"1ABprefixX2ABprefixX3ABprefixY4AB")):
        assert session.generate(2) == (67, 68)
        assert target.routes == [("R4", False)] * 2


def test_empty_copy_widths_with_branching_candidates():
    tier = sp.Tier0Speculator(BYTES)
    tier.extend(b"1ABprefixX2ABprefixX3ABprefixY4A")
    assert tier.propose_plans(66, ()) == {}


def test_evidence_dot_product_lists_scrubbed_in_place():
    tier = sp.Tier0Speculator(BYTES)
    tier.register_page(range(4), np.diag([1., 2., 3., 4.]))
    tier.finalize_pages()
    rows = [*tier._atom_gram_list, tier._atom_mean_list, *tier._mounted_atom_dots.values()]
    assert all(any(row) for row in rows)
    assert tier.wipe().all_zero
    assert all(len(row) == 4 and not any(row) for row in rows)


def test_projection_cache_wipes_borrowed_dot_product_lists():
    class Target(_SessionTarget):
        def embed_proj(self, token_ids):
            return np.eye(8)[np.asarray(token_ids) % 8]

    session = sp.TieredSpeculator(Target(), table=BYTES)
    with session.start_episode((9,), evidence_pages=(tuple(range(8)),)):
        session._copies()
        dots = list(session._projections._row_dots.values())
        assert dots and any(map(any, dots))
    assert all(not any(row) for row in dots)


@pytest.mark.parametrize("pages, length", [(5, 64), (65, 1)])
def test_large_mount_uses_only_selected_gram_row(pages, length):
    tier = sp.Tier0Speculator(BYTES)
    rng = np.random.default_rng(25)
    for _ in range(pages):
        tier.register_page(range(length), rng.normal(size=(length, 12)))
    tier.finalize_pages()
    assert tier._atom_gram is tier._atom_gram_list is None
    assert not tier._mounted_atom_dots
    query = rng.normal(size=(8, 12)).astype(np.float32)
    scores = tier.atoms @ (query.mean(0) - tier.mean)
    a = scores.argmax()
    residual = scores - scores[a] * (tier.atoms @ tier.atoms[a])
    residual.reshape(-1, 4)[a // 4] = -np.inf
    assert residual.max() > 1e-8
    expected = (a // 4, residual.argmax() // 4)
    assert tier._select_window(query) == tier._select_window(list(query)) == expected
    assert tier.wipe().all_zero
