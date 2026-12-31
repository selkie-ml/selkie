"""Portable speculation contracts and independent distribution checks."""

from dataclasses import replace
from fractions import Fraction
import itertools
import math

import numpy as np
import pytest

from selkie import speculate as sp
from selkie.contracts import VerificationError
from selkie.models.qwen4 import Qwen4Config, qwen4_speculative_pair
from selkie.ops import OpKind
from selkie.speculate import q048_verify as fixed
from selkie.verifier_core import build_episode_storage_plan
from selkie.speculate import (
    build_hybrid_tree, gumbel_field, verify_tree_exact,
    SplitJournalTransaction,
    build_split_journal_layout,
)


def test_split_journal_all_placements_and_paths():
    # Separate logical node numbers from both physical and compact row numbers.
    parents = (-1, -1, -1, 0, 3, 3, 4)
    streams = (0, 1, 2, 0, 0, 0, 0)
    paths = ((0,), (1,), (2,), (0, 3), (0, 3, 4), (0, 3, 5), (0, 3, 4, 6))
    orders = (tuple(range(7)), tuple(reversed(range(7))),
              (3, 2, 6, 0, 4, 5, 1), (6, 4, 3, 0, 1, 5, 2))
    cases = 0
    for mask in range(128):
        live = tuple(bool(mask & (1 << i)) for i in range(7))
        if not all(live[:3]) or any(live[i] and not live[parents[i]] for i in range(3, 7)):
            continue
        dense = tuple(i for i in range(7) if live[i])
        for cut, order in itertools.product((18, 30), orders):
            layout = build_split_journal_layout(
                parents, streams, order, live, cut_visit=cut, early_cap=9, late_cap=8)
            assert layout.early_records == cut * 9
            assert layout.late_records == (48 - cut) * 8
            assert layout.total_records == cut * 9 + (48 - cut) * 8
            assert layout.orig_rows == tuple(order.index(i) for i in dense)
            assert layout.new_rows == tuple(dense.index(i) if live[i] else -1 for i in order)
            assert layout.compact_streams == tuple(streams[i] for i in dense)
            # A record's tag identifies its visit and original logical node.
            tags = np.full(layout.total_records, -1, dtype=int)
            for visit in range(48):
                if visit < cut:
                    tags[visit * 9:visit * 9 + 7] = visit * 10 + np.array(order)
                else:
                    start = cut * 9 + (visit - cut) * 8
                    tags[start:start + len(dense)] = visit * 10 + np.array(dense)
            for row, node in enumerate(dense):
                path = tuple(dense.index(i) for i in paths[node])
                assert layout.compact_parents[row] == (path[-2] if len(path) > 1 else -1)
                assert layout.ancestry[row] == path
                assert layout.compact_depths[row] == len(path) - 1
                assert layout.conv_lag3[row] == ((-1,) * 3 + path[:-1])[-3:]
                for prefix in (0, 997):
                    base = prefix + 7
                    with SplitJournalTransaction(layout, 1, 1, 4) as tx:
                        stream = streams[node]
                        tx.committed_pos[stream] = base
                        tx.committed_hist3[stream, :, :, 0] = [-3, -2, -1]
                        for visit in range(48):
                            for j in path:
                                tag = tags[layout.index(visit, j)]
                                assert tag == visit * 10 + dense[j]
                                if visit < cut:
                                    tx.write_early(visit, order.index(dense[j]), [tag], [tag])
                                else:
                                    tx.write_late(visit, j, [tag], [tag])
                            cases += 1
                        tx.commit_path(stream, path, window_size=4, prefix_len=prefix)
                        assert tx.committed_pos[stream] == base + len(path)
                        expected = np.zeros((48, 4))
                        history = np.tile([-3, -2, -1], (48, 1))
                        for depth, logical in enumerate(paths[node]):
                            slot = (7 + depth) % 4
                            assert layout.ring_slot(base, path[depth], prefix, 4) == slot
                            expected[:, slot] = np.arange(48) * 10 + logical
                            history = np.column_stack((history[:, 1:], expected[:, slot]))
                        np.testing.assert_array_equal(tx.committed_kv[stream, :, :, 0], expected)
                        np.testing.assert_array_equal(tx.committed_hist3[stream, :, :, 0], history)
    assert cases == 27_648


def test_split_journal_atomic_commit_and_wipe():
    layout = build_split_journal_layout(
        (-1, 0, 0, 1, -1), (0, 0, 0, 0, 1), (3, 2, 1, 0, 4), (True,) * 5,
        num_visits=3, cut_visit=1)
    tx = SplitJournalTransaction(layout, 2, 1, 2)
    borrowed = [a.view(np.uint8) for a in
                (tx.kv_stage, tx.raw_stage, tx.written_early, tx.written_late)]
    committed = (tx.committed_kv, tx.committed_hist3, tx.committed_pos)
    tx.committed_kv.fill(42)
    tx.committed_hist3.fill(-7)
    before = tuple(a.tobytes() for a in committed)

    def reject(path, stream=0):
        with pytest.raises((ValueError, IndexError, RuntimeError)):
            tx.commit_path(stream, path, window_size=2)
        assert tuple(a.tobytes() for a in committed) == before

    for j in range(5):
        value = 99999 if j in (2, 4) else j + 1
        tx.write_early(0, layout.orig_rows[j], [value] * 2, [value])
        tx.write_late(1, j, [value] * 2, [value])
        if j != 3:
            tx.write_late(2, j, [value] * 2, [value])
    path = (0, 1, 3)
    reject(path)
    tx.write_late(2, 3, [4, 4], [4])
    for bad in ((), (1,), (0, 3), (0, 3, 1), (0, 4), (0, -1), (0, 5), (0, 1, 1)):
        reject(bad)
    reject(path, 1)
    reject(path, -1)
    for buffer in committed:
        buffer.flags.writeable = False
        reject(path)
        buffer.flags.writeable = True
    for stage in (tx._kv_stage, tx._raw_stage):
        stage[layout.index(2, 3), 0] = np.nan
        reject(path)
        stage[layout.index(2, 3), 0] = 4
    # Poisoning an unaccepted row must not even affect preflight.
    tx._raw_stage[layout.index(2, 2)] = np.nan
    tx.commit_path(0, path, window_size=2)
    np.testing.assert_array_equal(tx.committed_kv[0, :, :, 0], [[4, 2]] * 3)
    np.testing.assert_array_equal(tx.committed_hist3[0, :, :, 0], [[1, 2, 4]] * 3)
    assert (tx.committed_kv[1] == 42).all() and (tx.committed_hist3[1] == -7).all()
    assert all(99999 not in a for a in committed)
    assert tuple(tx.committed_pos) == (3, 0)
    after = tuple(a.tobytes() for a in committed)
    receipt = tx.wipe()
    assert receipt.all_zero and receipt.cross_episode_matches == 0
    assert receipt.wiped_bytes == sum(a.nbytes for a in borrowed)
    assert all(not a.any() for a in borrowed)
    assert tuple(a.tobytes() for a in committed) == after
    with pytest.raises(RuntimeError):
        tx.write_early(0, 0, [1, 1], [1])
    with pytest.raises(RuntimeError):
        tx.commit_path(0, path, window_size=2)


def test_split_journal_invalid_layout_and_abort():
    args = ((-1, 0, 1), (0, 0, 0), (1, 2, 0), (True,) * 3)
    for overrides in (dict(cut_visit=-1), dict(cut_visit=49), dict(early_cap=2), dict(late_cap=1)):
        with pytest.raises(ValueError):
            build_split_journal_layout(*args, **overrides)
    for field, bad in ((0, (-1, 2, 1)), (1, (0, 1, 1)), (2, (1, 1, 0)),
                       (3, (False,) * 3), (3, (True, False, True))):
        with pytest.raises(ValueError):
            build_split_journal_layout(*args[:field], bad, *args[field + 1:])
    layout = build_split_journal_layout(*args)
    for visit, row in ((-1, 0), (48, 0), (0, -1), (0, 3)):
        with pytest.raises((IndexError, ValueError)):
            layout.index(visit, row)
    for prefix, window in ((0, 0), (1, 4)):
        with pytest.raises(ValueError):
            layout.ring_slot(0, 0, prefix, window)
    with SplitJournalTransaction(layout, 1, 1, 4) as tx:
        for write, visit in ((tx.write_early, 18), (tx.write_late, 17)):
            with pytest.raises((ValueError, IndexError)):
                write(visit, 0, [1], [2])
        with pytest.raises(ValueError):
            tx.write_late(18, 0, [1], [np.inf])
        tx.write_early(0, 0, [1], [2])
        borrowed = tx.raw_stage.view(np.uint8)
    assert not borrowed.any()
    assert tx.abort().all_zero


def _coupling_law(weights):
    total = sum(weights)
    return tuple(Fraction(w, total) for w in weights)


def test_coupling_exact_all_masks():
    for size in range(3, 6):
        uniform = _coupling_law([1] * size)
        rising = _coupling_law(range(1, size + 1))
        sparse = _coupling_law([2, 1] + [0] * (size - 2))
        point = _coupling_law([0] * (size - 1) + [1])
        for p, q in ((uniform, uniform), (rising, rising[::-1]), (rising, sparse),
                     (sparse, point), (point, rising)):
            for depth in range(4):
                for mask in range(1 << depth):
                    stop, more = sp.enumerate_exact_coupling_marginal(p, q, depth, mask)
                    assert tuple(x + y for x, y in zip(stop, more)) == p
                    assert all(type(x) is Fraction and x >= 0 for x in stop + more)
                    if not depth or mask == (1 << depth) - 1:
                        assert stop == p
                    if depth and mask == 0 and p == q:
                        assert more == p


def test_coupling_exact_conditional_and_invalid_inputs():
    p = _coupling_law([1, 1, 6])
    first = (range(3), _coupling_law([2, 2, 0]))
    second = (range(3), _coupling_law([0, 1, 0]))
    rates, d, r = sp.residual_sibling_step_exact(p, first[1])
    assert rates == (Fraction(1, 4), Fraction(1, 4), 0)
    assert d == Fraction(3, 4) and r == (0, 0, 1)
    assert sp.residual_sibling_coupling_exact([0, 1], p, [first, second]) == (
        (Fraction(1, 4), 0), Fraction(3, 4), (0, 0, 1))
    for fn in (sp.residual_sibling_coupling_exact, sp.residual_sibling_coupling_fp64):
        masses, miss, rest = fn([0, 1], first[1], [first, second])[:3]
        assert tuple(masses) == (1, 0) and miss == 0 and not any(rest)
        for tokens, laws in (([0], []), ([2], [first]), ([3], [([3], [1])]),
                             ([0], [([0, 0], [1, 0])]), ([0], [([0, 1], [2, -1])]),
                             ([0], [([0], [2])]), ([0, 0], [first, first]),
                             ([0, 1], [first, first])):
            with pytest.raises(ValueError):
                fn(tokens, first[1], laws)
    for invalid in ((), (1,), (-1, 1, 1), (1, 1, 0)):
        with pytest.raises(ValueError):
            sp.residual_sibling_step_exact(p, invalid)


def test_coupling_fp64_random_vs_exact():
    rng = np.random.default_rng(703)
    for trial in range(2000):
        size = int(rng.integers(2, 17))
        count = int(rng.integers(1, min(size, 6) + 1))
        weights = [int(x) for x in rng.integers(1, 30, size)]
        if trial % 5 == 0:
            weights = [1] * size
        elif trial % 5 == 1:
            weights = [1] + [0] * (size - 1)
        elif trial % 5 == 2:
            weights[0] = 10**12 if trial % 2 else 10**100
        p = _coupling_law(weights)
        available = list(range(size))
        tokens, exact, approx = [], [], []
        for j in range(count):
            ids = tuple(available)
            q = _coupling_law([int(x) for x in rng.integers(1, 30, len(ids))])
            if j == 0 and trial % 7 == 0:
                q = p
            elif (trial + j) % 4 == 0:
                ids, q = (int(rng.choice(ids)),), (Fraction(1),)
            elif (trial + j) % 4 == 1:
                q = _coupling_law([10**100] + [1] * (len(ids) - 1))
            probs = np.asarray(q, dtype=np.float64)
            token = int(rng.choice(ids, p=probs))
            tokens.append(token)
            exact.append((ids, q))
            approx.append((ids, probs) if j % 2 else sp.OfferLaw(
                np.array(ids), probs, "dirac" if len(ids) == 1 else "categorical"))
            available.remove(token)
        masses, miss, rest, error, kl = sp.residual_sibling_coupling_fp64(tokens, p, approx)
        ref, tail, residual = sp.residual_sibling_coupling_exact(tokens, p, exact)
        got = np.r_[masses, miss * rest]
        want = np.array((*ref, *(tail * x for x in residual)), dtype=float)
        assert np.all(got >= 0) and .5 * np.abs(got - want).sum() <= 1e-14
        assert error <= 1e-14 and kl == 0.


def test_coupling_selective_redraw_bias_and_pending_subtree():
    half = Fraction(1, 2)
    # Keep the first outcome but resample on the second. The resulting bias
    # disappears when both outcomes keep their original offer and descendants.
    biased = [Fraction(), Fraction()]
    for original, redraw in itertools.product(range(2), repeat=2):
        biased[original if original == 0 else redraw] += half * half
    assert biased == [Fraction(3, 4), Fraction(1, 4)]
    assert sum(float(half) * math.log(half / x) for x in biased) > 0
    repaired = [Fraction(), Fraction()]
    sampling = sp.SamplingConfig("rejection", top_p=1.)
    first = sp.OfferLaw(np.arange(2), np.full(2, .5))
    for draw in range(2):
        tail = sp.OfferLaw.dirac(1 - draw)
        tree = sp.CandidateTree(
            (1, draw, 1 - draw), (-1, 0, 1), {(): [first], (draw,): [tail]}, 3, "test", 1.)
        decision, pending = sp.verify_pruned_tree_exact(
            tree, {0: [0., 0.]}, {0}, sampling, 3, np.random.default_rng(3), max_tokens=3)
        repaired[decision.bonus] += half
        assert decision.path_nodes == (0,) and pending.pending_token == draw
        assert pending.subtree_root == 1 and pending.remaining_tokens == 2
        assert pending.subtree_tree.laws[()][0] is tail
        assert pending.subtree_tree.parents == (-1, 0)
        assert pending.subtree_tree.tokens == (draw, 1 - draw)
    assert repaired == [half, half]
    assert sum(abs(x - half) for x in repaired) / 2 == 0
    assert sum(float(half) * math.log(half / x) for x in repaired) == 0


def test_coupling_pruned_matches_full_all_ancestor_closed_masks():
    sampling = sp.SamplingConfig("coupled", seed=231, top_p=1.)
    row = sp.DraftRow(np.arange(5), np.arange(5) * .2, 0.)

    class Votes:
        def query_votes(self, prefix):
            return {len(prefix) % 5: .4}

    hybrid = build_hybrid_tree(lambda path: row, Votes(), 0, sampling.mode, 8,
                               lambda token: False,
                               gumbel_fn=lambda i, ids: gumbel_field(231, 13 + i, ids))
    assert len(hybrid.tokens) == 8
    fork = sp.CandidateTree(
        (0, 1, 2, 3, 4, 0), (-1, 0, 1, 1, 2, 3), {}, 6, "test", 1.)
    for tree in (hybrid, fork):
        paths = tree.paths
        n = len(paths)
        # Drive both forks and exercise a real position-keyed draw at each leaf.
        for leaf in set(range(n)) - set(tree.parents):
            logits = np.zeros((n, 5))
            child = leaf
            while child:
                logits[tree.parents[child], tree.tokens[child]] = 100.
                child = tree.parents[child]
            full = verify_tree_exact(tree, logits, sampling, 13, None)
            assert full.path_nodes[-1] == leaf
            for mask in range(1, 1 << n, 2):
                keep = {i for i in range(n) if mask & (1 << i)}
                if any(tree.parents[i] not in keep for i in keep if i):
                    continue
                dec, pending = sp.verify_pruned_tree_exact(
                    tree, {i: logits[i] for i in keep}, keep, sampling, 13, None)
                assert dec.path_nodes == tuple(i for i in full.path_nodes if i in keep)
                emitted = dec.emitted
                if pending:
                    assert pending.subtree_root == full.path_nodes[len(emitted)]
                    root_path = paths[pending.subtree_root]
                    sub = pending.subtree_tree
                    ids = [paths.index(root_path + path) for path in sub.paths]
                    resumed = verify_tree_exact(sub, logits[ids], sampling, 13 + len(emitted), None)
                    emitted += resumed.emitted
                assert emitted == full.emitted


def test_coupling_pruned_validation_terminal_and_budget():
    tree = sp.CandidateTree((0, 1, 2), (-1, 0, 1), {}, 3, "test", 1.)
    greedy = sp.SamplingConfig()
    for keep in (set(), {1}, {0, 2}, {0, 3}, {-1, 0}, [0, 0], [0, 1]):
        with pytest.raises(ValueError):
            sp.verify_pruned_tree_exact(tree, {0: 1}, keep, greedy, 0, None)
    for config, budget in ((greedy, 2), (sp.SamplingConfig(terminal_ids=(2,)), 5)):
        decision, pending = sp.verify_pruned_tree_exact(
            tree, np.array([1, 2, 1]), {0, 1}, config, 0, None, max_tokens=budget)
        assert pending is None and decision.emitted == (1, 2)
        assert decision.terminal == bool(config.terminal_ids)


@pytest.mark.parametrize("tiny", [False, True])
@pytest.mark.parametrize("batch", [1, 4, 16])
@pytest.mark.parametrize("width", [4, 8])
def test_paired_storage_layout(tiny, batch, width):
    config = (Qwen4Config.tiny if tiny else Qwen4Config)(
        max_batch=batch, max_verify_m=width, max_len=8224)
    pair = qwen4_speculative_pair(config)
    plan = sp.build_paired_storage_plan_v3(pair, branch_allocations={"branch.rows": 192})
    sp.validate_paired_storage_plan_v3(pair, plan)
    assert plan.version == 3 and plan.lag == 1 and plan.dtype == "bf16"
    assert plan.draft.allocations[:-1] == build_episode_storage_plan(pair.draft).allocations
    assert plan.draft.allocations[-1].name == "branch.rows"
    assert plan.draft.allocations[-1].nbytes == 192
    rows = plan.target.allocations[-1]
    assert rows.name == "target.wide_hidden.rows" and rows.space == "device"
    assert rows.nbytes == 2 * batch * width * config.streams * config.d_model
    refresh, = (b for b in plan.draft.commit_bindings if b.slot == "draft.wide_hidden")
    assert refresh.rule == "refresh_from_verified_target"
    assert refresh.values == (rows.name,) and refresh.producer == "target.wide_hidden"
    assert (refresh.position_domain, refresh.parent_domain) == ("target.position", "ancestors")
    target = {a.name: a for a in plan.target.allocations}
    bindings = {b.producer: b for b in plan.target.commit_bindings}
    for op in pair.target.ops:
        if op.op is OpKind.GatedDeltaNet:
            assert op.outputs[1].name not in target
            binding = bindings[op.op_id]
            assert binding.rule == "delta_ordered_prefix"
            assert binding.values == tuple(f"{op.op_id}.{suffix}" for suffix in "kvab")
            sizes = (config.H_k * config.D_k, config.H_v * config.D_v, config.H_v, config.H_v)
            for name, n in zip(binding.values, sizes):
                assert target[name].nbytes == 2 * batch * width * n
                assert target[name].alignment == 64
                assert target[name].lifetime == "round_temp" and target[name].space == "device"
    for storage in (plan.target, plan.draft):
        for spans, expected in ((storage.episode_wipe, storage.allocations),
                                (storage.round_wipe, [a for a in storage.allocations if a.lifetime == "round_temp"])):
            assert [(s.allocation, s.start, s.stop) for s in spans] == [(a.name, 0, a.nbytes) for a in expected]


def test_paired_mutations():
    pair = qwen4_speculative_pair(Qwen4Config.tiny())
    plan = sp.build_paired_storage_plan_v3(pair, branch_allocations={"a": 100, "b": 120}, host_ple_bytes=77)
    assert plan.target.allocations[-1].nbytes == 77

    def reject(**changes):
        with pytest.raises(VerificationError):
            sp.validate_paired_storage_plan_v3(pair, replace(plan, **changes))

    for field, value in (("source", "wide_hidden"), ("destination", "target.wide_hidden"),
                         ("version", 3.), ("version", 2), ("lag", True), ("lag", 2),
                         ("dtype", "f32"), ("endpoint", "first"), ("before", "wipe"),
                         ("repair", "self"), ("target", None), ("draft", ()),):
        reject(**{field: value})
    for side in ("target", "draft"):
        storage = getattr(plan, side)
        for key in ("allocations", "commit_bindings", "episode_wipe", "round_wipe"):
            records = getattr(storage, key)
            for altered in (list(records), records[:-1], records + records[:1], records[::-1]):
                reject(**{side: replace(storage, **{key: altered})})
        allocations = storage.allocations
        for key, value in (("space", "invalid"), ("nbytes", True), ("nbytes", 0),
                           ("alignment", 32), ("alignment", 96), ("alignment", 64.),
                           ("lifetime", "episode"), ("writable", 1), ("alias_group", "shared"),
                           ("name", "draft.wide_hidden")):
            item = replace(allocations[-1], **{key: value})
            reject(**{side: replace(storage, allocations=(*allocations[:-1], item))})
        spans = storage.episode_wipe
        for span in (replace(spans[0], start=False), replace(spans[0], stop=spans[0].stop - 1)):
            reject(**{side: replace(storage, episode_wipe=(span, *spans[1:]))})
        bindings = storage.commit_bindings
        rule = sp.ORDERED_DELTA_RULE if side == "target" else sp.PAIRED_BUS_RULE
        original = next(b for b in bindings if b.rule == rule)
        for key, value in (("values", list(original.values)), ("values", ("wrong",)),
                           ("rule", "overwrite"), ("producer", "draft.wide_hidden"),
                           ("parent_domain", "path"), ("position_domain", "wrong")):
            bad = tuple(replace(b, **{key: value}) if b is original else b for b in bindings)
            reject(**{side: replace(storage, commit_bindings=bad)})
    with pytest.raises(VerificationError):
        sp.build_paired_storage_plan_v3(pair, branch_allocations={"x": True})
    for host in (False, 0., -1):
        with pytest.raises(VerificationError):
            sp.build_paired_storage_plan_v3(pair, host_ple_bytes=host)
    for key in ("target_hidden", "draft_hidden"):
        with pytest.raises(VerificationError):
            sp.validate_paired_storage_plan_v3(replace(pair, **{key: "invalid"}), plan)


def test_paired_optional_host():
    pair = qwen4_speculative_pair(Qwen4Config.tiny(layers=1))
    assert sp.build_paired_storage_plan_v3(pair).target.allocations[-1].name == sp.PAIRED_BUS_SOURCE
    host = sp.build_paired_storage_plan_v3(pair, host_ple_bytes=128).target.allocations[-1]
    assert (host.name, host.nbytes, host.space) == ("ple.slots", 128, "host_ram")


def test_paired_bus_rounds_and_wipe():
    bus = sp.PairedWideHiddenBus(2, 4, 3)
    target, draft = bus.target_rows, bus.draft_wide_hidden
    assert target.dtype == draft.dtype == np.float32
    rows = np.arange(24, dtype=np.float32).reshape(2, 4, 3) + 1
    with pytest.raises(RuntimeError):
        bus.repair_and_publish([[0], [0]])
    for invalid in (rows[:1], rows * np.nan, rows * np.inf):
        with pytest.raises(ValueError):
            bus.stage_target_rows(invalid)
    bus.stage_target_rows(rows)
    with pytest.raises(RuntimeError):
        bus.release_round()
    with pytest.raises(RuntimeError):
        bus.stage_target_rows(rows)
    for bad in ([[]], [[0]], [[0], []], [[0], [0, 0]], [[0], [-1]], [[0], [4]], [[0], [True]],
                [[1], [0]], [[0], [np.timedelta64(1, "s")]]):
        with pytest.raises(ValueError):
            bus.repair_and_publish(bad)
        assert not draft.view(np.uint8).any() and not bus.published
    repair, published = bus.repair_and_publish([[0, 3, 1], [0]])
    np.testing.assert_allclose(repair, [rows[0, 3], np.zeros(3)], atol=1e-5)
    np.testing.assert_allclose(published, [rows[0, 1], rows[1, 0]], atol=1e-5)
    assert not np.shares_memory(draft, published) and not np.shares_memory(repair, target)
    with pytest.raises(RuntimeError):
        bus.repair_and_publish([[0], [0]])
    assert bus.release_round() == sp.WipeReceipt(target.nbytes, True, 0)
    assert not target.view(np.uint8).any() and not bus.staged and not bus.published
    np.testing.assert_allclose(draft, published, atol=1e-5)
    bus.stage_target_rows(-rows)
    repair, next_rows = bus.repair_and_publish([[0, 2], [0, 1, 3]], parents=(-1, 0, 0, 1))
    np.testing.assert_allclose(repair, [-rows[0, 0], -rows[1, 1]], atol=1e-5)
    np.testing.assert_allclose(next_rows, [-rows[0, 2], -rows[1, 3]], atol=1e-5)
    assert bus.wipe() == sp.WipeReceipt(target.nbytes + draft.nbytes, True, 0)
    assert not target.view(np.uint8).any() and not draft.view(np.uint8).any()
    assert not bus.staged and not bus.published


def test_paired_rejects_space_swap_and_reordered_delta_inputs():
    pair = qwen4_speculative_pair(Qwen4Config.tiny())
    plan = sp.build_paired_storage_plan_v3(pair)
    target = plan.target
    *base, rows, host = target.allocations
    swapped = (*base, replace(rows, space="host_ram"), replace(host, space="device"))
    reversed_inputs = tuple(
        replace(binding, values=binding.values[::-1])
        if binding.rule == sp.ORDERED_DELTA_RULE else binding
        for binding in target.commit_bindings
    )
    assert reversed_inputs != target.commit_bindings
    first, *others = target.round_wipe
    for bad in (replace(target, allocations=swapped),
                replace(target, allocations=(*base, replace(rows, writable=False), host)),
                replace(target, allocations=(*base, rows, replace(host, alignment=64.5))),
                replace(target, commit_bindings=reversed_inputs),
                replace(target, round_wipe=(replace(first, stop=first.stop - 1), *others))):
        with pytest.raises(VerificationError):
            sp.validate_paired_storage_plan_v3(pair, replace(plan, target=bad))
    with pytest.raises(VerificationError):
        sp.validate_paired_storage_plan_v3(
            pair, replace(plan, source=plan.destination, destination=plan.source))


def test_coupling_rejection_pruning_keeps_all_siblings_and_rng():
    first = sp.OfferLaw(np.array([0, 1]), np.array([.5, .5]))
    second = sp.OfferLaw(np.array([1, 2]), np.array([.5, .5]))
    tree = sp.CandidateTree((1, 0, 2), (-1, 0, 0), {(): [first, second]}, 3, "test", 1.)
    sampling = sp.SamplingConfig("rejection", temperature=1., top_p=1.)
    logits = np.log([[.125, .125, .75], [.3, .5, .2], [.5, .4, .1]])
    # Conditional on the first draw, its acceptance is .25. Its rejection
    # leaves a point mass on 2, so the second offer must win the entire miss.
    outcomes = set()
    for seed in range(16):
        full = verify_tree_exact(tree, logits, sampling, 7, np.random.default_rng(seed))
        outcomes.add(full.emitted[0])
        for retained in ({0}, {0, 1}, {0, 2}, {0, 1, 2}):
            rng = np.random.default_rng(seed)
            decision, pending = sp.verify_pruned_tree_exact(
                tree, {i: logits[i] for i in retained}, retained, sampling, 7, rng)
            result = decision.emitted
            if pending:
                sub = pending.subtree_tree
                resumed = verify_tree_exact(sub, logits[[pending.subtree_root]], sampling, 8, rng)
                result += resumed.emitted
            assert result == full.emitted
    assert outcomes == {0, 2}
    tree.laws[()][1] = sp.OfferLaw.dirac(1)
    with pytest.raises(ValueError):
        sp.verify_pruned_tree_exact(tree, logits, {0}, sampling, 7, np.random.default_rng(1))


def test_q048_unsigned_products_and_rejection():
    rng = np.random.default_rng(5)
    word = 1 << 64
    edges = [0, 1, 2**32 - 1, 2**32, 2**32 + 1, 2**48, word - 2, word - 1]
    for a, b in itertools.chain(itertools.product(edges, repeat=2),
                                rng.bit_generator.random_raw((1000, 2))):
        assert fixed.q048_mul_high(a, b) == (int(a) * int(b)) >> 64
    for n in [1, 2, 3, 7, 2**48 - 1, 2**48, 2**52 - 1, 2**52]:
        assert fixed.q048_mod_threshold(n) == word % n
        assert fixed.q048_ordinal_below([0, word - 1], n) == (
            (n - 1, 2) if word % n else (0, 1))
    assert fixed.q048_ordinal_below([0, 0, (word + 1) // 3 + 1], 3) == (1, 3)
    for n in [0, -1, 2**52 + 1, 1.5]:
        with pytest.raises(ValueError):
            fixed.q048_mod_threshold(n)
    for words in [[], [0, 0], [-1], [word], [0.0]]:
        with pytest.raises(ValueError):
            fixed.q048_ordinal_below(words, 3)
    with pytest.raises(ValueError):
        fixed.q048_mul_high(-1, 1)


def test_q048_publish_and_endpoint_roundtrip():
    scale = fixed.Q048_SCALE
    rng = np.random.default_rng(44)
    for weights in ([1], [0, 3, 5, 0], [1e308, 1e308, 1e-300],
                    [1 - 7 * 2.75 / scale] + [2.75 / scale] * 7,
                    [1 - 2**-10, 2**-11, 2**-12, 2**-12, 0],
                    *rng.dirichlet(np.full(63, .02), size=100)):
        weights = np.asarray(weights)
        ref = weights / weights.max()
        ref /= ref.sum()
        counts = fixed.quantize_q048(weights)
        assert counts.dtype == np.uint64 and sum(counts.tolist()) == scale
        np.testing.assert_array_equal(counts > 0, weights > 0)
        assert np.abs(counts / scale - ref).sum() / 2 <= 1e-11
        packed = fixed.q048_encode_cdf(counts)
        assert tuple(arr.dtype for arr in packed) == (np.uint32, np.uint16, np.bool_)
        np.testing.assert_array_equal(fixed.q048_decode_cdf(*packed), counts.cumsum()[:-1])
    tails = [2.75 / scale] * 7
    saturated = fixed.quantize_q048([1 - sum(tails)] + tails)
    assert saturated.tolist() == [scale - 14] + [2] * 7
    counts = [0, 1, 2**16, scale - 2**16 - 1, 0, 0]
    hi, lo, full = fixed.q048_encode_cdf(counts)
    assert hi.tolist() == [0, 0, 1, 0, 0] and lo.tolist() == [0, 1, 1, 0, 0]
    assert full.tolist() == [False, False, False, True, True]
    assert fixed.q048_decode_cdf(hi, lo, full).tolist() == [0, 1, 2**16 + 1, scale, scale]
    for weights in ([], [0, 0], [-1, 2], [np.nan], [np.inf], [[1]]):
        with pytest.raises(ValueError):
            fixed.quantize_q048(weights)
    with pytest.raises(ValueError):
        fixed.q048_decode_cdf([0], [1], [True])


def test_q048_selection_and_sampling_boundaries():
    maximum = (1 << 64) - 1
    assert [fixed.q048_select([0, 2, 0, 1, 0], i) for i in range(3)] == [1, 1, 3]
    assert fixed.q048_select([maximum - 1, 1], maximum - 1) == 1
    for counts, ordinal in (([0], 0), ([1], 1), ([1], -1), ([], 0), ([1, -1], 0),
                            ([maximum, 1], 0), ([1.0], 0), ([[1]], 0)):
        with pytest.raises(ValueError):
            fixed.q048_select(counts, ordinal)
    scale = fixed.Q048_SCALE
    target = [scale // 4, scale // 4, scale // 2]
    offers = [([2], [scale]), ([0], [scale])]
    masses, miss, residual = fixed.q048_offer_masses([2, 0], target, offers)
    assert masses.dtype == residual.dtype == np.uint64
    assert masses.tolist() == [scale // 2, scale // 4]
    assert miss == scale // 4 and residual.tolist() == [0, scale, 0]
    for raw, token in ((0, 0), (2**62 - 1, 0), (2**62, 1), (2**63, 2), (maximum, 2)):
        for _ in range(2):
            assert fixed.q048_sample_verify([2, 0], target, offers, [raw]) == (token, 1)
    assert fixed.q048_sample_verify([], target, [], [maximum]) == (2, 1)


def _q048_reference_tickets(weights, budget):
    total = sum(weights)
    exact = [Fraction(w * budget, total) for w in weights]
    out = list(map(int, exact))
    order = sorted(range(len(out)), key=lambda i: (out[i] - exact[i], i))
    for i in order[:budget - sum(out)]:
        out[i] += 1
    return out


def test_q048_hamilton_and_residual():
    scale = fixed.Q048_SCALE
    assert fixed.q048_hamilton_renorm([1] * 3).tolist() == [scale // 3 + 1] + [scale // 3] * 2
    for weights in ([0, 1], [1, 3, 5], [scale - 4, 2, 1],
                    [2**40 - 3, 1, 0], [2**40 - 2, 1, 1], [2**40, 1, 1]):
        result = fixed.q048_hamilton_renorm(weights, sum(weights))
        assert result.tolist() == _q048_reference_tickets(weights, scale)
        np.testing.assert_array_equal(result > 0, np.asarray(weights) > 0)
    for weights, total in (([0], 0), ([1], 2), ([scale, 1], None), ([-1, 2], 1)):
        with pytest.raises(ValueError):
            fixed.q048_hamilton_renorm(weights, total)
    r = np.array([0, 1, scale - 1], np.uint64)
    excess, total, residual = fixed.q048_residual_split(r, [3, 0, scale - 3])
    assert total == 3 and excess.tolist() == [0, 1, 2]
    assert residual.tolist() == _q048_reference_tickets([0, 1, 2], scale)
    excess, total, residual = fixed.q048_residual_split(r, r)
    assert not total and not excess.any() and not residual.any()


def test_q048_score_limits_slack():
    scale = fixed.Q048_SCALE
    x = [scale - 31, 31]  # Upper bound is exactly 32.
    for room, expected in ((31, [0, 0]), (32, [2, 0]), (86, [2, 0]), (87, [2, 1]),
                           (239, [2, 1]), (240, [2, 2])):
        q = [scale - 8 - room, room + 8]
        limits = fixed.q048_score_limits(x, q, fixed.Q048_DITHER - 1)
        assert limits.dtype == np.uint8 and limits.tolist() == expected
        assert fixed.q048_score_limits(x, q, fixed.Q048_DITHER).tolist() == [2, 2]


def test_q048_conditional_offer_validation():
    scale = fixed.Q048_SCALE
    target = [scale, 0]
    single = ([0], [scale])
    masked = ([0, 1], [0, scale])
    masses, miss, residual = fixed.q048_offer_masses([0, 1], target, [single, masked])
    assert masses.tolist() == [scale, 0] and miss == 0 and not residual.any()
    for tokens, laws in (([0], []), ([1], [single]), ([0], [masked]),
                         ([0, 0], [single, single]), ([0], [([0, 0], [scale, 0])]),
                         ([0], [([0], [scale - 1])]), ([0], [([0, 2], [scale, 0])]),
                         ([0, 1], [single, ([0, 1], [1, scale - 1])])):
        with pytest.raises(ValueError):
            fixed.q048_offer_masses(tokens, target, laws)


def test_q048_integrated_adaptive_offers():
    """Sum every two-draw path, including low-mass, masked and target-only atoms."""
    scale = fixed.Q048_SCALE
    rng = np.random.default_rng(279)
    for trial in range(500):
        concentration = (.01, .2, 1, 10)[trial % 4]
        target = fixed.quantize_q048(rng.dirichlet([concentration] * 4))
        first = fixed.quantize_q048(rng.dirichlet([concentration] * 3))
        if trial % 10 == 0:
            target = np.array([scale - 3, 1, 1, 1], dtype=np.uint64)
            first = np.array([scale - 2, 1, 1], dtype=np.uint64)
        integrated = [0] * 4
        for a, qa in enumerate(first.tolist()):
            if not qa:
                continue
            ids = [i for i in range(3) if i != a]
            second = fixed.quantize_q048(rng.dirichlet([concentration] * 2))
            laws = [(range(3), first), (ids, second)]
            for b, qb in zip(ids, second.tolist()):
                if not qb:
                    continue
                masses, miss, residual = fixed.q048_offer_masses((a, b), target, laws)
                assert sum(masses.tolist()) + miss == scale
                assert sum(residual.tolist()) == (scale if miss else 0)
                tickets = _q048_reference_tickets(residual.tolist(), miss) if miss else [0] * 4
                tickets[a] += int(masses[0])
                tickets[b] += int(masses[1])
                for i, count in enumerate(tickets):
                    integrated[i] += qa * qb * count
                raw = int(rng.bit_generator.random_raw())
                token = fixed.q048_select(tickets, raw >> 16)
                for _ in range(2):
                    assert fixed.q048_sample_verify((a, b), target, laws, [raw]) == (token, 1)
        assert sum(integrated) == scale**3
        error = sum(abs(t - q * scale**2) for t, q in zip(integrated, target.tolist()))
        assert error / (2 * scale**3) <= 1e-10


def test_q048_zero_ticket_draw():
    scale = fixed.Q048_SCALE
    # Target [scale-2, 0, 2]: token 1 has ZERO target mass and must NEVER be accepted.
    offers = [([0], [scale]), ([1, 2], [1, scale - 1])]
    masses, miss, residual = fixed.q048_offer_masses([0, 1], [scale - 2, 1, 1], offers)
    assert masses.tolist() == [scale - 2, 2]
    assert miss == 0 and not residual.any()
    masses, miss, residual = fixed.q048_offer_masses([0, 1], [scale - 2, 0, 2], offers)
    assert masses.tolist() == [scale - 2, 0]
    assert miss == 2 and residual.tolist() == [0, 0, scale]
    # Exact zero-support counterexample: target=[0, 0, S], draws=[0, 1] must NEVER emit 1.
    zero_offers = [([0, 2], [1, scale - 1]), ([1, 2], [1, scale - 1])]
    masses, miss, residual = fixed.q048_offer_masses([0, 1], [0, 0, scale], zero_offers)
    assert masses.tolist() == [0, 0] and miss == scale and residual.tolist() == [0, 0, scale]
    for raw in (0, 1, (1 << 63), (1 << 64) - 1):
        assert fixed.q048_sample_verify([0, 1], [0, 0, scale], zero_offers, [raw]) == (2, 1)


@pytest.mark.parametrize("mode", list(sp.DecodeMode))
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_binary_fork_table(mode, width):
    for confidence in range(16):
        assert sp.root_confidence_bin(confidence / 16) == confidence
        for override in (False, True):
            parents = sp.select_binary_fork_parents(
                width, confidence, mode=mode, allow_m4_coupled_fork=override)
            expected = list(range(-1, width - 1))
            if width == 4 and confidence < 6 and (mode != sp.DecodeMode.COUPLED or override):
                expected[-1] = 0
            if width == 8 and confidence < 15:
                expected[5 + (confidence >= 7) + (confidence >= 12)] = 0
            assert parents == tuple(expected)
            topology = sp.validate_at_most_one_binary_fork(parents)
            assert topology.width == width and topology.depth2_bonus == 0.0
            if parents.count(0) == 2:
                cut = parents.index(0, 2)
                assert topology.fork_node == topology.fork_depth == 0
                assert topology.branch_lengths == (cut, width - cut + 1)
            else:
                assert topology.fork_node is topology.fork_depth is None
                assert topology.branch_lengths == (width,)
    assert sp.root_confidence_bin(1.) == 15 and sp.continuation_value(1.5) == 2.5


def test_binary_fork_invalid():
    for parents in ((), (0,), (-1, -1), (-1, 1), (-1, 0, 3), (-1, False),
                    (-1, 0, 0, 0), (-1, 0, 0, 1, 1), (-1, 0, 1, 1, 2, 2)):
        with pytest.raises(ValueError):
            sp.validate_at_most_one_binary_fork(parents)
    for bad in (True, -1, 3.5, 16):
        with pytest.raises(ValueError):
            sp.select_binary_fork_parents(4, bad)
        with pytest.raises(ValueError):
            sp.select_binary_fork_parents(bad, 4)
    for bad in (-1, np.nan, np.inf):
        with pytest.raises(ValueError):
            sp.root_confidence_bin(bad)
        with pytest.raises(ValueError):
            sp.continuation_value(bad)
    for tokens in ((0, 1, 1), (3, 1, 2), (0, 1, 4)):
        tree = sp.CandidateTree(tokens, (-1, 0, 0), {}, 4, "test", 1.)
        with pytest.raises(ValueError):
            sp.validate_at_most_one_binary_fork(tree, vocab_size=4, terminal_ids=(3,))


@pytest.mark.parametrize("mode", list(sp.DecodeMode))
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_binary_fork_planning(mode, width):
    queried = []
    def row_fn(path):
        queried.append(path)
        return sp.DraftRow(np.arange(5), np.zeros(5), np.log(5))

    tree = sp.plan_binary_fork_tree(
        row_fn, 0, mode, width, lambda token: token == 4,
        gumbel_fn=lambda depth, ids: sp.gumbel_field(42, depth, ids), rng=np.random.default_rng(1))
    assert queried.count(()) == 1 and len(set(queried)) == len(queried)
    assert tree.parents == sp.select_binary_fork_parents(width, 3, mode=mode)
    assert 4 not in tree.tokens
    assert tree.forecast_el == pytest.approx(sum(.2 ** len(path) for path in tree.paths))
    for path, laws in tree.laws.items():
        children = [token for token, parent in zip(tree.tokens, tree.parents)
                    if parent >= 0 and tree.paths[parent] == path]
        assert len(laws) == len(children)
        for j, law in enumerate(laws):
            if mode == sp.DecodeMode.REJECTION:
                expected = np.array([int(t != 4 and t not in children[:j]) for t in law.ids])
                np.testing.assert_allclose(law.probs, expected / expected.sum(), atol=1e-12)
            else:
                assert law.kind == "dirac" and law.ids.tolist() == [children[j]]
    decision = sp.verify_tree_exact(
        tree, np.zeros((width, 5)), sp.SamplingConfig(mode, seed=42, terminal_ids=(4,)),
        0, np.random.default_rng(3), vocab_size=5)
    assert decision.path_nodes[0] == 0 and decision.mass_error < 1e-12


@pytest.mark.parametrize("mode", list(sp.DecodeMode))
def test_binary_fork_exhaustion(mode):
    def row_fn(path):
        ids = np.array([4]) if path else np.arange(5)
        return sp.DraftRow(ids, np.zeros(len(ids)), np.log(len(ids)))

    options = dict(gumbel_fn=lambda depth, ids: np.zeros(len(ids)), rng=np.random.default_rng(2))
    tree = sp.plan_binary_fork_tree(row_fn, 0, mode, 8, lambda t: t == 4, **options)
    assert tree.parents == (-1, 0, 0) and tree.tokens[1] != tree.tokens[2]
    single = sp.plan_binary_fork_tree(row_fn, 0, mode, 8, lambda t: t != 0, **options)
    assert single.parents == (-1, 0)
    terminal = sp.plan_binary_fork_tree(row_fn, 4, mode, 8, lambda t: t == 4, **options)
    assert terminal.tokens == (4,) and terminal.forecast_el == 1.


def test_soundness_regressions_p0_p1_p2():
    # P0 #1: Swapped orig_rows / forged layout must be rejected on construction.
    layout = build_split_journal_layout((-1, -1), (0, 1), (0, 1), (True, True),
                                        num_visits=2, cut_visit=1)
    with pytest.raises(ValueError):
        replace(layout, orig_rows=(1, 0))

    # P0 #2: Public stage views are read-only; re-entrant abort cannot repopulate closed tx.
    tx = SplitJournalTransaction(layout, 1, 1, 2)
    assert not tx.kv_stage.flags.writeable and not tx.raw_stage.flags.writeable

    class ReentrantAbort:
        def __array__(self, dtype=None, copy=None):
            tx.abort()
            return np.array([1.0], dtype=np.float64)

    with pytest.raises(RuntimeError):
        tx.write_early(0, 0, ReentrantAbort(), [1.0])
    assert not tx.kv_stage.view(np.uint8).any()

    # P0 #2 (quarantine): If an internal buffer fails to wipe, remaining buffers still wipe.
    tx2 = SplitJournalTransaction(layout, 1, 1, 2)
    tx2.write_early(0, 0, [5.0], [7.0])
    raw_view = tx2.raw_stage.view(np.uint8)
    tx2._kv_stage.flags.writeable = False
    receipt = tx2.wipe()
    assert not receipt.all_zero and not raw_view.any()
    with pytest.raises(RuntimeError):
        tx2.write_early(0, 0, [1.0], [1.0])

    # P1 #4: Ill-conditioned FP64 residual subtraction replays cleanly in exact arithmetic.
    p = [0.0, 0.25, 0.75, 0.0]
    q1 = [0.375, 0.125, 0.5, 0.0]
    q2 = [0.0, math.nextafter(1.0 / 3.0, 0.0), 2.0 / 3.0, 2.0 ** -53]
    masses, miss, residual, err, kl = sp.residual_sibling_coupling_fp64(
        [0, 3], p, [(range(4), q1), (range(4), q2)])
    assert masses.tolist() == [0.0, 0.0] and miss == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(residual, [0.0, 2.0 / 3.0, 1.0 / 3.0, 0.0], atol=1e-15)
    assert err <= 1e-14 and kl == 0.0

    # P1 #5: Full-retained vs pruned verification agrees on numerically exhausted residual.
    tree = sp.CandidateTree(
        (2, 0, 3), (-1, 0, 0),
        {(): [sp.OfferLaw(np.arange(4), np.array([0.375, 0.375, 0.25, 0.0])),
              sp.OfferLaw(np.arange(4), np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 ** -54]))]},
        3, "test", 1.0)
    logits = np.tile(np.array([-1000.0, 0.0, 0.0, -1000.0]), (3, 1))
    cfg = sp.SamplingConfig("rejection", temperature=1.0, top_p=1.0)
    dec_all, pend_all = sp.verify_pruned_tree_exact(
        tree, logits, {0, 1, 2}, cfg, 0, np.random.default_rng(18))
    dec_root, pend_root = sp.verify_pruned_tree_exact(
        tree, {0: logits[0]}, {0}, cfg, 0, np.random.default_rng(18))
    assert dec_all.emitted == dec_root.emitted and pend_all is None and pend_root is None

    # P1 #6: Wide-vocab compensated CDF selection preserves <= 1e-14 TVD at V=248,320.
    vocab = 248_320
    ids = np.arange(vocab, dtype=np.intp)
    probs = np.full(vocab, 1.0 / vocab, dtype=np.float64)
    from selkie.speculate.sibling_coupling import _sample_compensated_cdf
    quarter = vocab // 4
    # Exact threshold 0.25 must land at quarter (not shifted by O(V*eps) cumsum drift).
    assert _sample_compensated_cdf(ids, probs, math.nextafter(0.25, 0.0)) == quarter - 1
    assert _sample_compensated_cdf(ids, probs, 0.25) == quarter

    # P1 #7: Shortened or aliased committed buffer rejected atomically.
    tx3 = SplitJournalTransaction(layout, 1, 1, 2)
    tx3.write_early(0, 0, [3.0], [4.0])
    tx3.write_late(1, 0, [3.0], [4.0])
    saved_kv = tx3.committed_kv.tobytes()
    tx3.committed_hist3 = tx3.committed_hist3[:, :, :2, :]
    with pytest.raises(ValueError):
        tx3.commit_path(0, (0,), window_size=2)
    assert tx3.committed_kv.tobytes() == saved_kv

    # P1 #8: PairedWideHiddenBus rejects invalid ancestry, NaN, and read-only wipe cleanly.
    bus = sp.PairedWideHiddenBus(2, 4, 3)
    rows = np.ones((2, 4, 3), dtype=np.float32)
    bus.stage_target_rows(rows)
    with pytest.raises(ValueError):
        bus.repair_and_publish([[0, 2], [0]], parents=(-1, 0, 1, 2))
    bus._target_rows[1, 0, 0] = np.nan
    with pytest.raises(ValueError):
        bus.repair_and_publish([[0], [0]])
    assert not bus.published and not bus.draft_wide_hidden.view(np.uint8).any()
    bus._target_rows.flags.writeable = False
    w_rec = bus.wipe()
    assert not w_rec.all_zero and not bus.draft_wide_hidden.view(np.uint8).any()

    # P1 #9: Ordered target storage rejects FP32 DeltaNet operand.
    pair = qwen4_speculative_pair(Qwen4Config.tiny())
    plan = sp.build_paired_storage_plan_v3(pair)
    bad_visits = []
    mutated = False
    for visit in pair.target.visits:
        new_ops = []
        for op in visit.ops:
            if not mutated and op.op is OpKind.Linear and op.outputs and op.outputs[0].name.endswith(".a"):
                op = replace(op, outputs=(replace(op.outputs[0], dtype="f32"),))
                mutated = True
            new_ops.append(op)
        bad_visits.append(replace(visit, ops=tuple(new_ops)))
    assert mutated
    bad_target = replace(pair.target, visits=tuple(bad_visits))
    bad_pair = replace(pair, target=bad_target)
    with pytest.raises(VerificationError):
        sp.validate_paired_storage_plan_v3(bad_pair, plan)

    # P2 #10 & #11: Boolean tokens, terminal root, and draw-invariant continuation forecast.
    with pytest.raises(ValueError):
        sp.validate_at_most_one_binary_fork(
            sp.CandidateTree((0, True), (-1, 0), {}, 2, "test", 1.0), vocab_size=4)
    with pytest.raises(ValueError):
        sp.verify_pruned_tree_exact(
            sp.CandidateTree((4,), (-1,), {}, 1, "test", 1.0),
            {0: np.zeros(5)}, {0}, sp.SamplingConfig(terminal_ids=(4,)), 0, None)
    logits_75_25 = np.log([0.75, 0.25])
    row = sp.DraftRow(np.array([0, 1]), logits_75_25, 0.0)
    forecasts = {
        sp.plan_binary_fork_tree(
            lambda p: row, 0, sp.DecodeMode.REJECTION, 2, lambda t: False,
            rng=np.random.default_rng(s), temperature=1.0, nucleus=False,
        ).forecast_el
        for s in range(32)
    }
    assert len(forecasts) == 1

    # P2 #13: q048_score_limits tied-max / zero-mass and mixed uint64/int token indexing.
    scale = fixed.Q048_SCALE
    assert fixed.q048_score_limits([0.5, 0.5], [scale // 2, scale // 2], 0).tolist() == [2, 0]
    assert fixed.q048_score_limits([0.5, 0.5, 0.0], [scale // 2, scale // 2, 0], 0).tolist() == [2, 0, 0]
    tok, used = fixed.q048_sample_verify(
        [np.uint64(0), 1], [scale // 2, scale // 4, scale // 4],
        [([0], [scale]), ([1], [scale])], [0])
    assert tok == 0 and used == 1
