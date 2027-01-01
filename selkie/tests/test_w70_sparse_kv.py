"""Wave 70 CPU numerics, online proposal filtration and CUDA source contracts."""
from contextlib import ExitStack
from dataclasses import replace
from itertools import product
import math

import numpy as np
import pytest

from selkie.backends.cuda_cute import cascade_attn as attn, compact_moe as moe
from selkie.contracts import VerificationError
from selkie.lower import execution_plan as ep, prefix_tree
from selkie.speculate.router import Action, AdaptiveRouter
from selkie.speculate.session import TieredSpeculator
from selkie.speculate.types import (
    Capabilities, DecodeMode, DraftRow, RoundCostModel, SamplingConfig, WipeReceipt,
)
from selkie.speculate.verifier import offer_masses_q, target_nucleus
from selkie.verifier import verify_execution_plan_static_isolation
from selkie.w70 import (
    FP8PageIndex, decode_e4m3fn, encode_e4m3fn_ceil, encode_e4m3fn_floor,
    verify_box_enclosure,
)
from .test_cuda_cute import _check_cuda_source


def test_all_fp8_codes_and_adjacent_intervals():
    codes = np.arange(256, dtype=np.uint8)
    values = decode_e4m3fn(codes)
    np.testing.assert_array_equal(values[[0, 1, 7, 8, 56, 126]], [0, 2**-9, 7*2**-9, 2**-6, 1, 448])
    np.testing.assert_array_equal(values[128:], -values[:128])
    assert np.signbit(values[128])
    assert np.flatnonzero(np.isnan(values)).tolist() == [127, 255]
    finite = np.isfinite(values)
    for encode in (encode_e4m3fn_floor, encode_e4m3fn_ceil):
        assert encode(values).dtype == np.uint8
        np.testing.assert_array_equal(encode(values[finite]), codes[finite])
    grid = np.unique(values[finite])
    for x in ((grid[1:] + grid[:-1]) / 2, np.nextafter(grid[1:], -np.inf),
              np.nextafter(grid[:-1], np.inf),
              np.nextafter(grid[:-1].astype(np.longdouble), np.inf)):
        np.testing.assert_array_equal(decode_e4m3fn(encode_e4m3fn_floor(x)), grid[:-1])
        np.testing.assert_array_equal(decode_e4m3fn(encode_e4m3fn_ceil(x)), grid[1:])


@pytest.mark.parametrize("group", [1, 4, 8])
def test_enclosure_random_heavy_tails_cancellation_and_overflow(group):
    rng = np.random.default_rng(917)
    keys = rng.normal(size=(10, 64, 2, 128))
    keys[1] = np.clip(rng.standard_t(2, size=keys[1].shape), -400, 400)
    keys[2, 17, 0] = 448
    keys[3] = np.tile([448., -448.], 64)
    keys[4:9, 3, 1, 17] = [1000., -1e5, np.nan, np.inf, -np.inf]
    keys = keys.reshape(-1, 2, 128)
    idx = FP8PageIndex(1, 10, 2, 128, window=64)
    idx.commit_tokens(keys)
    assert np.flatnonzero(idx.overflow_mask[0, :, 1]).tolist() == list(range(4, 9))
    assert not idx.overflow_mask[0, :, 0].any()
    for q in (rng.normal(size=(group * 2, 128)), np.ones((group * 2, 128)) * 1e90):
        q[0, 1] = np.nextafter(q[0, 0], 0.)
        scores = idx.box_scores(0, q)
        assert np.isfinite(scores[:, :group]).all()
        assert np.isposinf(scores[4:9, group:]).all()
        assert verify_box_enclosure(q, keys, scores) == 0
        scores[2, 0] = -np.inf
        assert verify_box_enclosure(q, keys, scores) == 1
        assert idx.select_pages(0, q, 639, 1)[1].tolist() == list(range(4, 9))


@pytest.mark.parametrize("layers,heads,nbytes", [(36, 8, 37748736), (48, 4, 25165824)])
def test_box_payload(layers, heads, nbytes):
    idx = FP8PageIndex(layers, 512, heads, 128)
    assert idx.box_bytes(num_pages=512) == nbytes == idx.k_min_fp8.nbytes + idx.k_max_fp8.nbytes
    assert idx.overhead_pct_bf16_kv() == 0.78125
    assert idx.k_min_fp8.shape == (layers, 512, heads, 128)
    assert idx.overflow_mask.dtype == bool


def test_sealing_transactions_and_physical_wipe():
    idx = FP8PageIndex(2, 4, 2, 8)
    keys = np.random.default_rng(33).normal(size=(2, 192, 2, 8))
    keys[0, 33, 0, 7] = np.nan
    buffers = (idx.k_min_fp8, idx.k_max_fp8, idx.overflow_mask, idx._tail)
    for left, right, sealed in ((0, 63, 0), (63, 64, 1), (64, 129, 2)):
        idx.commit_tokens(keys[:, left:right])
        assert (idx.sealed_pages, idx.committed_len) == (sealed, right)
        assert all(not a[:, sealed:].any() for a in buffers[:3])
    before = [a.tobytes() for a in buffers]
    epoch = idx.epoch
    idx.begin_speculative()
    idx.stage_draft_tokens(keys[:, :1])
    idx.stage_draft_tokens(keys[:, 1:100])
    staged = list(idx._staged)
    assert before == [a.tobytes() for a in buffers]
    with pytest.raises(RuntimeError):
        idx.commit_tokens(keys)
    idx.rollback_speculative()
    assert all(not a.any() for a in staged) and not idx._staged
    assert (idx.committed_len, idx.sealed_pages, idx.epoch) == (129, 2, epoch)
    assert before == [a.tobytes() for a in buffers]
    idx.begin_speculative()
    idx.stage_draft_tokens(-keys[:, :64])
    alias = idx._staged[0]
    idx.commit_speculative(keys[:, 129:])
    assert not alias.any() and idx.sealed_pages == 3 and idx.committed_len == 192
    other = FP8PageIndex(2, 4, 2, 8)
    other.commit_tokens(keys)
    for name in ("k_min_fp8", "k_max_fp8", "overflow_mask", "_tail"):
        np.testing.assert_array_equal(getattr(idx, name), getattr(other, name))
    with pytest.raises(ValueError):
        idx.commit_tokens(keys)
    idx.begin_speculative()
    idx.stage_draft_tokens(keys)
    buffers += tuple(idx._staged)
    receipt = idx.wipe()
    assert receipt.all_zero and receipt.wiped_bytes == sum(a.nbytes for a in buffers)
    assert not any(a.any() for a in buffers) and idx.epoch == idx.committed_len == 0
    assert keys[:, 1].any()


@pytest.mark.parametrize("group", [4, 8])
def test_specialized_needle_head_beats_group_mean(group):
    idx = FP8PageIndex(1, 12, 2, 128)
    keys = np.zeros((12, 64, 2, 128))
    keys[5, 31, 0, 0] = 40.
    keys[2, :, 0, 1] = 20.
    keys[4, 31, 1, 0] = 30.
    keys = keys.reshape(-1, 2, 128)
    idx.commit_tokens(keys)
    q = np.eye(128)[[0] + [1] * (group - 1) + [0] * group]
    scores = idx.box_scores(0, q)
    assert verify_box_enclosure(q, keys, scores) == 0
    assert scores[:, :group].mean(axis=1).argmax() == 2
    assert [x.tolist() for x in idx.select_pages(0, q, len(keys)-1, 1)] == [[5], [4]]


@pytest.mark.parametrize("r", [0, 8, 16])
def test_eligible_pages_order_and_visibility(r):
    idx = FP8PageIndex(1, 24, 1, 1, top_r=r)
    keys = np.zeros((24, 64, 1, 1))
    keys[[15, 19, 20, 21]] = np.array([2, 4, 6, 8])[:, None, None, None]
    idx.commit_tokens(keys.reshape(-1, 1, 1))
    pos = 24 * 64 - 1
    selected, = idx.select_pages(0, [[1]], pos)
    expected = [*range(r - 2), 15, 19] if r else []
    assert selected.tolist() == expected
    visible = idx.visible_positions(0, [*expected, *expected], pos)
    union = set(range(16)) | set(range(pos-255, pos+1))
    for page in expected:
        union.update(range(page*64, (page+1)*64))
    assert visible.tolist() == sorted(union)
    assert not idx.select_pages(0, [[1]], 271, 8)[0].size
    assert idx.select_pages(0, [[1]], 272, 8)[0].tolist() == [0]
    assert idx.visible_positions(0, [0], 20).tolist() == list(range(21))


def test_ewma_needle_shift_and_wipe():
    costs = RoundCostModel({1: 1., 4: 1., 8: 1.}, {4: 3*.504, 8: 7*.504})
    for gamma in (None, .88):
        router = AdaptiveRouter(costs, online_stop=True, ewma_gamma=gamma, r4_escape_margin=.1)
        action = Action("R3", 8, 4.528, 8.)
        for _ in range(200):
            router.observe(action, range(8))
        assert not router.should_escape_r4()
        assert router.should_escape_r4(.01)
        for _ in range(15):
            router.observe(action, [0])
        counts, = router._counts.values()
        if gamma:
            assert counts.dtype == np.float64
            assert counts[0, 0] / counts[1, 0] == pytest.approx(gamma**15)
            assert router.estimate("R3", 8, 2.55) < 2
        else:
            assert counts.dtype == np.int64 and counts[1, 0] == 215
            assert router.estimate("R3", 8, 2.55) > 7
        assert router.should_escape_r4() == bool(gamma)
        assert router.choose({}).route == ("R4" if gamma else "R3")
        router.observe_bonus_margin(1.)
        router.observe_bonus_margin(.01)
        assert router._bonus_margin_ema == pytest.approx(.8812)
        assert router.should_escape_r4()
        assert router.wipe().all_zero and not counts.any()
        assert router._bonus_margin_ema is None and not router.should_escape_r4()


def test_step_threshold_and_calibration():
    router = AdaptiveRouter(RoundCostModel({1: 1., 4: 1.}, {4: 3*.504}), stop_a=2., stop_b=-1.)
    assert router.step_breakeven_prob(1, []) == pytest.approx(.504)
    assert router.step_breakeven_prob(2, [.2]) == pytest.approx(6 * .504 / 1.504)
    assert not router.should_continue_draft(2, 1., [.2])
    assert router.step_breakeven_prob(2, [.5], draft_step_ms=.1,
                                       verify_cost_fn=lambda m: m) == pytest.approx(3*1.1/2.1)
    assert router.predict_step_prob(.5) == .5
    assert router.predict_step_prob(1e8) == 1. and router.predict_step_prob(-1e8) == 0.
    assert router.predict_step_prob(None, pre_draw_top1=.2) == .2
    for bad in (dict(ewma_gamma=0.), dict(ewma_gamma=1.2), dict(stop_a=0.),
                dict(stop_b=np.nan), dict(bonus_margin_ema_gamma=-1.)):
        with pytest.raises(ValueError):
            AdaptiveRouter(**bad)


_COSTS = RoundCostModel({1: 1., 2: 1., 4: 1.}, {4: 1.2})
_CAPS = Capabilities(4, (), (1, 2, 4), 3, 4, "none")


class _Target:
    capabilities = _CAPS

    def __init__(self, logits):
        self.logits = logits
        self.trees = []

    def verify_tree(self, tree, **kwargs):
        self.trees.append(tree.tokens)
        return tree, np.stack([self.logits(t) for t in tree.tokens])

    def commit_path(self, handle, path_nodes, emitted):
        assert tuple(handle.tokens[i] for i in path_nodes[1:]) == emitted[:-1]

    def wipe(self):
        self.trees.clear()
        return WipeReceipt(0, True, 0)


class _Draft:
    capabilities = _CAPS

    def __init__(self, logits):
        self.logits = logits
        self.calls = []
        self.rounds = self.releases = 0

    def on_prefill(self, *args):
        pass

    def prepare_round(self, root, pos, shortlist):
        self.rounds += 1

        def row(path):
            self.calls.append(path)
            logits = self.logits(path)
            return DraftRow(np.arange(len(logits)), logits, 0.)
        return row

    def on_target_commit(self, *args):
        pass

    def release_round(self):
        self.releases += 1

    def wipe(self):
        self.calls.clear()
        return WipeReceipt(0, True, 0)


def _session(target, draft=None, **kwargs):
    return TieredSpeculator(_Target(target), draft, costs=_COSTS, use_tier0=False,
                            online_stop=True, ewma_gamma=.88, **kwargs)


@pytest.mark.parametrize("mode", list(DecodeMode))
def test_pre_draw_stop_and_escape_without_preparing(mode):
    draft = _Draft(lambda path: np.zeros(4))
    with _session(lambda token: np.zeros(4), draft, draft_step_ms=.6,
                  r4_escape_margin=.1) as session:
        session.start_episode([1], SamplingConfig(mode))
        session.generate(2)
        assert draft.rounds == draft.releases == 1 and draft.calls == [()]
        assert [r.route for r in session.telemetry.rounds] == ["R4", "R4"]
        assert [r.cost_ms for r in session.telemetry.rounds] == [1.6, 1.]
        router = session.router
        assert router.should_escape_r4()
    assert not router.should_escape_r4()
    receipt = session.audit_isolation()
    assert receipt.all_zero and not receipt.cross_episode_matches


@pytest.mark.parametrize("mode", list(DecodeMode))
def test_full_chain_and_canonical_output(mode):
    def target(token):
        return np.roll([3., 1., 0., -1.], token + 1)

    draft = _Draft(lambda path: target((path or (0,))[-1]) * 10)
    sampling = SamplingConfig(mode, seed=314, top_p=1.)
    with _session(target, draft, draft_step_ms=.1) as session:
        session.start_episode([0], sampling)
        output = session.generate(31)
        assert session.target.trees[0] == (0, 1, 2, 3)
        assert draft.calls[:3] == [(), (1,), (1, 2)]
        assert session.telemetry.rounds[0].cost_ms == 1.3
        assert max(r.kl_mbpb for r in session.telemetry.rounds) <= 1e-12
        assert max(r.mass_error for r in session.telemetry.rounds) < 1e-12
    assert session.audit_isolation().all_zero
    if mode != DecodeMode.REJECTION:
        with _session(target) as serial:
            serial.start_episode([0], sampling)
            assert output == serial.generate(31)


@pytest.mark.parametrize("mode", list(DecodeMode))
def test_terminal_offer_kept_without_expansion(mode):
    draft = _Draft(lambda path: np.array([0., 0., 0., 100.]))
    with _session(lambda t: np.array([0., 0., 0., 100.]), draft, draft_step_ms=.1) as session:
        session.start_episode([0], SamplingConfig(mode, terminal_ids=(3,)))
        assert session.generate(10) == (3,)
        assert session.target.trees == [(0, 3)] and draft.calls == [()]


def test_early_miss_uses_committed_bonus_row_and_censors_unoffered_depths():
    def target(token):
        return np.array([.01, 0., -1., -2.]) if token == 0 else np.array([0., 100., 0., 0.])

    draft = _Draft(lambda path: np.array([0., 100., 0., 0.]))
    with _session(target, draft, draft_step_ms=.1, r4_escape_margin=.1) as session:
        session.start_episode([0])
        assert session.generate(2) == (0, 0)
        assert session.target.trees == [(0, 1, 1, 1), (0,)]
        assert draft.rounds == 1 and session.router._bonus_margin == .01
    # Two offered edges occupy a four-row bucket. Both match, so the third
    # depth stays unobserved despite the spare row.
    draft = _Draft(lambda path: np.zeros(4) if len(path) == 2 else np.array([0., 100., 0., 0.]))
    with _session(target, draft, draft_step_ms=.3, stop_b=-10.) as session:
        session.start_episode([1])
        assert session.generate(4) == (1, 1, 1, 1)
        counts, = session.router._counts.values()
        assert session.target.trees[0] == (1, 1, 1)
        assert counts[1, 2] == 0 and counts[0, 1] > 0


def _proposal(path):
    # Step two stops after a zero, continues after a one. Step three always stops.
    q = [.75, .25] if not path else [.8, .2] if path == (1,) else [.5, .5]
    return .8 * np.log(q)


def _logits(token):
    return .8 * np.log([.375, .3125, .1875, .125])


def test_rejection_enumerate_adaptive_chain_and_filtration(monkeypatch):
    sampling = SamplingConfig(DecodeMode.REJECTION, top_p=1.)
    p = target_nucleus(_logits(0), .8, 1.)
    # Integrate both emitted tokens, restarting at the exact target after a
    # correction or stop. A proposal with positive residual cannot be accepted.
    joint = np.zeros((4, 4))
    with _session(_logits, _Draft(_proposal), draft_step_ms=.4) as session:
        session.start_episode([0], sampling)
        gate = session.router.should_continue_draft
        events = []

        def traced(j, *args, **kwargs):
            events.append(("gate", j))
            return gate(j, *args, **kwargs)

        monkeypatch.setattr(session.router, "should_continue_draft", traced)

        class FixedDraw:
            def choice(self, ids, p):
                events.append(("draw", len(events)//2 + 1))
                return next(draws)

        session._proposal_rng = FixedDraw()
        for path in ((0,), (1, 0), (1, 1)):
            draws = iter(path)
            events.clear()
            with ExitStack() as stack:
                action, tree, _ = session._draft_tree(session.router.choose({}), stack)
                assert tree.tokens[1:] == path
                assert events == [(kind, j) for j in range(1, len(path)+1)
                                  for kind in ("gate", "draw")] + [("gate", len(path)+1)]
                assert action.width == (2 if len(path) == 1 else 4)
                assert action.cost == pytest.approx(1 + .4 * (len(path) + 1))
                weight = 1.
                emitted = []
                for j, token in enumerate(path):
                    law, = tree.laws[path[:j]]
                    weight *= law.probs[law.ids == token].item()
                    masses, miss, err, kl, residual = offer_masses_q([token], p, [law])
                    assert err < 1e-12 and kl <= 1e-12
                    conditional = miss * residual
                    conditional[token] += masses[0]
                    emitted.append(conditional)
                contribution = np.outer(emitted[0], p)
                if len(path) > 1:
                    contribution[path[0]] = emitted[0][path[0]] * emitted[1]
                joint += weight * contribution
    expected = np.outer(p, p)
    assert abs(joint - expected).max() < 1e-12 and abs(joint.sum() - 1.) < 1e-12
    assert abs(np.sum(expected * np.log(expected / joint))) * 372.70415 <= 1e-12


def test_rejection_seeded_chi_square():
    with _session(_logits, _Draft(_proposal), draft_step_ms=.4) as session:
        session.start_episode([0], SamplingConfig(DecodeMode.REJECTION, seed=9, top_p=1.))
        output = session.generate(4096)
        assert sum(len(t) > 1 for t in session.target.trees) > 1000
        counts = np.bincount(output, minlength=4)
        expected = len(output) * target_nucleus(_logits(0), .8, 1.)
        assert np.sum((counts - expected)**2 / expected) < 16.27  # df=3, 99.9%


def test_serial_rounds_age_out_adversarial_span():
    router = AdaptiveRouter(_COSTS, SamplingConfig(DecodeMode.REJECTION),
                            verify_widths=(1, 2, 4), online_stop=True,
                            ewma_gamma=.88, draft_step_ms=.4)
    for _ in range(20):
        router.observe(Action("R3", 2, 1.4, 1.), [0])
    assert router.should_escape_r4()
    for _ in range(30):
        router.observe(Action("R4", 1, 1., 1.), [0])
    assert not router.should_escape_r4()


@pytest.mark.parametrize("rows", [1, 16, 512])
def test_exact_compact_layout_bindings_and_source_keys(rows):
    plan = moe.plan_tiles(rows, 128, 8)
    n = plan.route_capacity
    cap = (n + (plan.bm - 1) * min(plan.E, n)) // plan.bm
    seen = set()
    for exact, skip in product((False, True), repeat=2):
        opts = dict(D=64, I_DIM=128, exact_verify=exact, allow_sentinel_skip=skip)
        result = moe.build_compact_moe_plan(plan, **opts)
        source, table, tape = result.source, result.table, result.tape
        assert source == moe.emit_compact_moe_source(plan, **opts)
        _check_cuda_source(source)
        moe.verify_no_atomics(source)
        seen.add(result.source_key)
        names = [op.op_id for epoch in tape.epochs for op in epoch.ops]
        if exact:
            assert names == ["compact", "thick_gu", "activate", "thick_down", "combine"]
            assert all(k.classify_cutoff is None and k.run_owner is None for k in tape.kernels)
            assert "constexpr int CUT=0;" in source and f"LARGE_CAP={cap}," in source
            assert "row>=0" in source and "mma16(" in source and "count>CUT" in source
            assert table.large_tiles.nbytes == math.ceil(cap*12 / 128) * 128
            assert all(op.grid[1] == cap for e in tape.epochs for op in e.ops
                       if op.op_id.startswith("thick"))
        else:
            assert len(names) == 7
        assert table.large_tiles.offset + table.large_tiles.nbytes == table.projected.offset
        assert table.projected.offset % 128 == 0
        assert f"+{table.projected.offset}ULL" in source
        assert table.projected.offset + table.projected.nbytes == table.slot.nbytes
        assert (table.slot.slot_id, 0, table.nbytes) in result.wipe_contract.wipe_spans
        ep.verify_execution_plan(tape, strict_wipes=True, wipe_contract=result.wipe_contract)
        verify_execution_plan_static_isolation(tape)
        bindings = result.kernel_bindings(dict.fromkeys(names, 1), gate_up=16, down=32,
                                          reference_check=lambda: True)
        assert set(bindings) == set(names)
        if skip:
            for snippet in ("base + skipped != n", "t->inverse_perm()[s]=-1",
                            "s<n && e!=E", "row*K<t->input_routes", "int slot = inv[s]",
                            "if(slot >= 0)", "projected[Index(slot)*STRIDE+d]"):
                assert snippet in source
    assert len(seen) == 4
    with pytest.raises(VerificationError):
        moe.build_compact_moe_plan(plan, D=64, I_DIM=64, exact_verify=True, device_conditionals=True)
    with pytest.raises(VerificationError):
        moe.emit_compact_moe_source(plan, D=63, I_DIM=64, exact_verify=True)


def test_compact_exhaustive_padding_and_invalid_routes():
    for ids in product(range(-1, 4), repeat=4):
        for skip in (False, True):
            info = moe.simulate_compact_moe_routing(ids, 2, 2, 2, allow_sentinel_skip=skip)
            if any(t < 0 or t > (2 if skip else 1) for t in ids):
                assert info["routes"] == info["runs"] == info["large"] == info["small"] == 0
                continue
            order = sorted((i for i in range(4) if ids[i] != 2), key=ids.__getitem__)
            assert info["routes"] == len(order) and info["skipped"] == 4 - len(order)
            assert info["sorted_routes"].tolist() == order
            assert info["inverse_perm"].tolist() == [
                order.index(i) if i in order else -1 for i in range(4)]
    # Leading padding must not make the final live row inaccessible to combine.
    info = moe.simulate_compact_moe_routing([2, 2, 1, 0, -1, -1], 2, 2, 2, allow_sentinel_skip=True)
    assert info["inverse_perm"].tolist() == [-1, -1, 1, 0, -1, -1]


def test_root_uses_mma_independent_of_peers():
    for siblings in (0, 1, 7, 8, 15, 16, 47):
        for peers in ([], [1, 2, 1], [0, 1, 0, 3] * 10):
            ids = [0] * (siblings + 1) + peers
            info = moe.simulate_compact_moe_routing(ids, len(ids), 4, 1, exact_verify=True)
            assert info["has_small"] == info["small"] == 0
            assert info["large_tiles"][:, 2].sum() == len(ids)
            assert info["run_experts"][info["large_tiles"][0, 0]] == 0
            assert info["inverse_perm"][0] == 0
            assert info["large"] == sum(math.ceil(n/16) for n in info["counts"])


def test_live_moe_packing_and_scatter():
    active = np.array([0, 1, 3, 4])
    live = np.arange(4) < active[:, None]
    x = np.arange(4*4*3).reshape(4, 4, 3)
    ids = np.full((4, 4, 2), 4)
    ids[live] = [2, 0]
    weights = np.where(live[:, :, None], [.4, .6], np.nan)
    px, pi, pw, total, offsets = moe.pack_live_moe_rows(x, ids, weights, active, E=4, K=2)
    assert total == 8 and offsets.tolist() == [0, 0, 1, 4, 8]
    assert all(a.flags.c_contiguous for a in (px, pi, pw))
    assert np.isfinite(pw).all() and (pi < 4).all()
    out = moe.unpack_live_moe_rows(px, active, 4, 4)
    np.testing.assert_array_equal(out[live], x[live])
    assert not out[~live].any()
    for bad in ([-1, 1, 3, 4], [0, 1, 3, 5], [1, 1, 3, 4]):
        with pytest.raises(VerificationError):
            moe.pack_live_moe_rows(x, ids, weights, bad, E=4, K=2)


@pytest.mark.parametrize("poison", [np.nan, np.inf, 1e6])
def test_tree_free_active_rows_and_committed_suffix(poison):
    rng = np.random.default_rng(70)
    q = rng.normal(size=(3, 4, 4, 8))
    pk, pv = rng.normal(size=(2, 17, 2, 8))
    sk, sv = rng.normal(size=(2, 3, 7, 2, 8))
    active = np.array([0, 2, 4])
    live = np.arange(4) < active[:, None]
    oracle = attn.cascade_prefix_attn_reference
    baseline = np.asarray(oracle(q, pk, pv, sk, sv))
    q[~live] = poison
    got = np.asarray(oracle(q, pk, pv, sk, sv, active_m=active, prefix_kv_splits=16))
    assert np.isfinite(got).all() and not got[~live].any()
    np.testing.assert_allclose(got[live], baseline[live], atol=1e-14)


def test_strict_active_source_and_tree_plan():
    plan = prefix_tree.plan_tree([-1], [0], [0], 128, None, 1, profile=prefix_tree.L4_SM89,
                                 H=32, KV=8, D=128)
    default = attn.lower_prefix_tree_plan(plan, arch="sm89")
    strict = attn.lower_prefix_tree_plan(plan, arch="sm89", strict_active_m=True)
    assert default["source_key"] != strict["source_key"]
    assert "tree && active_m ?" in default["source"]
    source = strict["source"]
    _check_cuda_source(source)
    assert "tree && active_m ?" not in source
    assert "return active_m ? min(M,max(0,active_m[stream])) : M;" in source
    assert "bool q_live = z<end && (z/G%M) < live_count(tree,active_m,z/(M*G),M);" in source
    assert "copy16(queries+sector(r,i%L), q_live ? q+offset : q, q_live);" in source
    assert "dst[0]=candidate[r]<0 ? 0.f" in source and "dst[1]=candidate[r]<0 ? 0.f" in source
    assert "candidate[r]>=0 && mass[r]>0 ? make_float2" in source


@pytest.mark.parametrize("kv,batch,sk", [(8, 1, 16), (4, 1, 32), (8, 4, 16), (4, 4, 16)])
def test_prefix_binding_splits(kv, batch, sk):
    assert attn.select_prefix_bound_splits(32768, kv, batch) == sk
    assert attn.select_prefix_bound_splits(1000, 8, 4) == 4
    opts = dict(arch="sm100", n_heads=32, kv_heads=kv, head_dim=128,
                committed_prefix_len=32768, tail_and_cand_len=67, max_batch=batch, max_verify_m=4)
    desc = attn.lower_prefix_bound_cascade(**opts)
    assert desc["partial_shape"] == (kv, sk, batch*4*(32//kv), 130)
    assert desc["partial_bytes"] == 4 * sk * batch * 4 * 32 * 130 < 16 * 2**20
    assert (desc["max_prefix_len"], desc["max_suffix_len"]) == (32768, 67)
    first, second = desc["kernels"]
    assert first["grid"][:2] == (kv, sk) and second["grid"] == (kv, batch, 1)
    assert all(k["name"].endswith("_active_m") for k in desc["kernels"])
    assert f"SK={sk};" in desc["source"] and "bool q_live" in desc["source"]
    _check_cuda_source(desc["source"])
    override = attn.lower_prefix_bound_cascade(**opts, prefix_kv_splits=8, strict_active_m=False)
    assert override["prefix_kv_splits"] == 8 and "bool q_live" not in override["source"]


def test_atomic_commit_rollback_on_mid_seal_failure(monkeypatch):
    idx = FP8PageIndex(1, 4, 2, 8)
    prefix = np.ones((1, 63, 2, 8), dtype=np.float32)
    idx.commit_tokens(prefix)
    snap_min = idx.k_min_fp8.copy()
    snap_max = idx.k_max_fp8.copy()
    snap_ovf = idx.overflow_mask.copy()
    snap_tail = idx._tail.copy()
    orig_seal = idx._seal
    calls = 0

    def fail_second(a):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected seal failure")
        return orig_seal(a)

    monkeypatch.setattr(idx, "_seal", fail_second)
    idx.begin_speculative()
    idx.stage_draft_tokens(np.full((1, 4, 2, 8), 2., dtype=np.float32))
    with pytest.raises(RuntimeError, match="injected seal failure"):
        idx.commit_speculative(np.full((1, 65, 2, 8), 3., dtype=np.float32))
    assert calls == 2
    assert idx.committed_len == 63 and idx.sealed_pages == 0 and idx.epoch == 1
    assert not idx._speculating and not idx._staged
    np.testing.assert_array_equal(idx.k_min_fp8, snap_min)
    np.testing.assert_array_equal(idx.k_max_fp8, snap_max)
    np.testing.assert_array_equal(idx.overflow_mask, snap_ovf)
    np.testing.assert_array_equal(idx._tail, snap_tail)


def test_extended_precision_query_enclosure():
    if np.finfo(np.longdouble).eps >= np.finfo(np.float64).eps:
        pytest.skip("platform lacks extended-precision longdouble")
    idx = FP8PageIndex(1, 1, 1, 1)
    keys = np.full((1, 64, 1, 1), 448., dtype=np.float64)
    idx.commit_tokens(keys)
    q = np.array([[np.longdouble(2.) ** -1075]], dtype=np.longdouble)
    scores = idx.box_scores(0, q)
    assert verify_box_enclosure(q, keys, scores) == 0


def test_r4_recovers_after_hard_span_and_respects_r2():
    costs = RoundCostModel({1: 1., 4: 1., 8: 1.}, {4: 3 * .504, 8: 7 * .504})
    router = AdaptiveRouter(costs, verify_widths=(1, 4, 8), ewma_gamma=.88, online_stop=True,
                            draft_step_ms=.504, r4_probe_interval=8)
    r3 = Action("R3", 4, 1. + 3 * .504, 2.)
    for _ in range(10):
        router.observe(r3, (0,))
    assert router.should_escape_r4()
    r4 = Action("R4", 1, 1., 1.)
    escaped = []
    for _ in range(10):
        router.observe(r4, (0,))
        escaped.append(router.should_escape_r4())
    # Must recover within r4_probe_interval rounds instead of permanent lockout.
    assert not all(escaped) and False in escaped
    # R2 observations are also respected by should_escape_r4.
    r2_router = AdaptiveRouter(costs, verify_widths=(1, 4, 8), ewma_gamma=.88, online_stop=True,
                               draft_step_ms=.504)
    r2 = Action("R2", 4, 1. + 3 * .504, 2.)
    for _ in range(10):
        r2_router.observe(r2, (0,))
    assert r2_router.should_escape_r4(route="R2")


def test_bucketed_verify_cost_and_actual_draft_eval_accounting():
    costs = RoundCostModel({1: 11.82, 4: 13.79, 8: 16.02}, {4: 1.63, 8: 1.58})
    router = AdaptiveRouter(costs, verify_widths=(1, 4, 8), online_stop=True, draft_step_ms=.5)
    # j=1 moves from bucket 1 -> bucket 4 (delta_v = 13.79 - 11.82 = 1.97).
    assert router.step_breakeven_prob(1, []) == pytest.approx((.5 + (13.79 - 11.82)) / 11.82)
    # j=2 stays inside bucket 4 (delta_v = 0.0).
    assert router.step_breakeven_prob(2, [.9]) == pytest.approx(
        (1.9 / .9) * .5 / (.5 + 13.79))
    # Actual draft evaluations charged when depth 3 stops after calling row().
    def target(token):
        return np.array([0., 100., 0., 0.])

    draft = _Draft(lambda path: np.zeros(4) if len(path) == 2 else np.array([0., 100., 0., 0.]))
    with _session(target, draft, draft_step_ms=.3, stop_b=-10.) as session:
        session.start_episode([1])
        session.generate(3)
        assert len(draft.calls) == 3
        assert session.target.trees[0] == (1, 1, 1)
        assert session.telemetry.rounds[0].cost_ms == pytest.approx(1. + 3 * .3)


def test_greedy_bonus_margin_escape_with_argmax_target():
    class ArgmaxCompliantTarget(_Target):
        def __init__(self, logits):
            super().__init__(logits)
            self.return_argmax_calls = []

        def verify_tree(self, tree, *, return_taps, return_argmax):
            self.return_argmax_calls.append(return_argmax)
            self.trees.append(tree.tokens)
            rows = np.stack([self.logits(t) for t in tree.tokens])
            return tree, np.argmax(rows, axis=1) if return_argmax else rows

    target = ArgmaxCompliantTarget(lambda t: np.array([.01, 0., -1., -2.]) if t == 0
                                   else np.array([0., 100., 0., 0.]))
    draft = _Draft(lambda path: np.array([0., 100., 0., 0.]))
    with TieredSpeculator(target, draft, costs=_COSTS, use_tier0=False,
                          online_stop=True, ewma_gamma=.88,
                          draft_step_ms=.1, r4_escape_margin=.1) as session:
        session.start_episode([0])
        assert session.generate(2) == (0, 0)
        assert target.return_argmax_calls == [False, False]
        assert session.router._bonus_margin == pytest.approx(.01)
        assert [r.route for r in session.telemetry.rounds] == ["R3", "R4"]


def test_exact_moe_table_verifier_and_scalar_cascade_strict_and_v3_reject():
    plan = moe.plan_tiles(16, 128, 8)
    res = moe.build_compact_moe_plan(plan, D=64, I_DIM=64, exact_verify=True)
    moe.verify_compact_moe_table(plan, res.table, exact_verify=True)
    with pytest.raises(VerificationError):
        moe.verify_compact_moe_table(plan, res.table, exact_verify=False)
    with pytest.raises(VerificationError):
        moe.verify_compact_moe_table(
            plan, replace(res.table, slot=replace(res.table.slot, nbytes=res.table.nbytes - 128)),
            exact_verify=True)
    src = attn.emit_cascade_prefix_attn_source("sm89", n_heads=32, kv_heads=8,
                                               head_dim=128, prefix_kv_splits=4,
                                               strict_active_m=True)
    scalar = src.split("void tensor_cascade(")[0]
    assert "bool r_live = z/G%M < live_count(tree,active_m,z/(M*G),M);" in scalar
    assert "p[0]=!r_live ? 0.f :" in scalar and "p[1]=r_live ? mass[r] : 0.f;" in scalar
    tree_plan = prefix_tree.plan_tree([-1], [0], [0], 128, None, 1,
                                      profile=prefix_tree.L4_SM89, H=32, KV=8, D=128)
    with pytest.raises(ValueError, match="strict_active_m"):
        attn.lower_prefix_tree_plan(tree_plan, arch="sm89", abi=3, strict_active_m=True)
