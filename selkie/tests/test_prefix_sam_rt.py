"""Tests for C++20 Shared Prefix SAM, Renewal Water-Filling, Track 20 Width 1..16 & SpecCtrl Bridge."""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np
import pytest

from selkie.speculate.prefix_sam_bridge import SPEC_CTRL_BYTES, SPEC_CTRL_HEADER, SPEC_CTRL_ROW, SPEC_R_MAX
from selkie.backends.metal4.whole_m5u_serving import default_m5u_whole_chip_fabric
from selkie.backends.selkie_rt import SelkieRtSession
from selkie.backends.selkie_rt.build_ext import build_tracked_ext
from selkie.runtime import frozen_plan_from_fabric
from selkie.speculate import (
    DecodeMode,
    DraftRow,
    SamplingConfig,
    gumbel_field,
    plan_binary_fork_tree,
    select_binary_fork_parents,
    validate_at_most_one_binary_fork,
    verify_tree_exact,
)
from selkie.speculate import q048_verify as q048
from selkie.speculate.prefix_sam_bridge import (
    SAM_ABSTAIN_TOKEN,
    PrefixStreamRequest,
    audit_tree_q048_exactness,
    build_hybrid_prefix_tree,
    clamp_stream_max_nodes,
    effective_ctx_end,
    plan_and_draft_prefix_wave,
)
from selkie.speculate.sibling_coupling import residual_sibling_coupling_exact

PLAN = frozen_plan_from_fabric(default_m5u_whole_chip_fabric())
VOCAB = 200058
TERMINAL_IDS = (199998, 199999, 200006)


@pytest.fixture(scope="module")
def ext():
    return build_tracked_ext()


def _make_32k_prefix(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.integers(10, 50000, size=32768, dtype=np.int32)
    # Valid token 0 inside continuation.
    arr[100:108] = [42, 43, 44, 0, 77, 0, 88, 99]
    # Sparse MoE terminal tokens (199998, 199999, 200006) inside prefix.
    arr[200:207] = [500, 501, 502, 503, 504, 199998, 506]
    arr[300:306] = [600, 601, 602, 199999, 604, 605]
    arr[400:406] = [700, 701, 702, 703, 200006, 705]
    # Unique suffix at exact end == n - 1 (avail_len == 0).
    arr[32764:32768] = [99001, 99002, 99003, 99004]
    return arr


def test_arena_budget_zero_alloc_and_wipe_isolation(ext):
    req_32k = ext.prefix_sam_required_bytes(32768)
    assert req_32k <= 3_803_264  # <= 3.63 MiB
    assert ext.prefix_sam_required_bytes(0) == 0

    prefix = _make_32k_prefix()
    with SelkieRtSession(
        PLAN,
        tracked=True,
        arena_bytes=16 << 20,
        terminal_ids=TERMINAL_IDS,
        vocab_size=VOCAB,
        prefix_sam_max_tokens=32768,
    ) as s:
        stats0 = s.prefix_sam_stats()
        assert stats0["enabled"] and not stats0["built"]
        assert stats0["bytes"] == req_32k

        # Build from contiguous int32 buffer (zero C++ heap allocs).
        meta = s.prefix_sam_build(prefix)
        assert s.last_alloc_count() == 0
        assert meta["prefix_len"] == 32768
        assert meta["used_states"] <= 2 * 32768 + 1
        assert meta["num_edges"] <= 3 * 32768 + 1
        assert meta["bytes"] == req_32k

        # Token 0 preserved; unused tail padded with -1 (NEVER 0).
        d0 = s.prefix_sam_draft(0, [42, 43, 44], depth=8)
        assert s.last_alloc_count() == 0
        assert d0["match_len"] == 3 and d0["draft_len"] == 8
        assert d0["tokens"][:5] == (0, 77, 0, 88, 99)
        assert d0["padded_tokens"][:5] == (0, 77, 0, 88, 99)

        # Sparse MoE terminals stop copy immediately before terminal token.
        d1 = s.prefix_sam_draft(1, [500, 501, 502], depth=8)
        assert s.last_alloc_count() == 0
        assert d1["match_len"] == 3 and d1["draft_len"] == 2
        assert d1["tokens"] == (503, 504)
        assert d1["padded_tokens"] == (503, 504, -1, -1, -1, -1, -1, -1)

        d2 = s.prefix_sam_draft(2, [600, 601, 602], depth=6)
        assert d2["match_len"] == 3 and d2["draft_len"] == 0
        assert d2["tokens"] == ()
        assert d2["padded_tokens"] == (-1,) * 6

        d3 = s.prefix_sam_draft(3, [700, 701, 702], depth=6)
        assert d3["match_len"] == 3 and d3["draft_len"] == 1
        assert d3["tokens"] == (703,)

        # Match at end == n - 1 -> match_len == 4, draft_len == 0!
        dend = s.prefix_sam_draft(4, [99001, 99002, 99003, 99004], depth=8)
        assert dend["match_len"] == 4 and dend["draft_len"] == 0
        assert dend["match_end"] == 32767
        assert dend["padded_tokens"] == (SAM_ABSTAIN_TOKEN,) * 8

        # Static isolation per-stream retirement: wipe ONLY cursors[1], shared prefix intact!
        st_before = s.prefix_sam_stats()
        assert (st_before["cursor_nonzero_mask"] & (1 << 0)) != 0
        assert (st_before["cursor_nonzero_mask"] & (1 << 1)) != 0
        ret = s.prefix_sam_retire_stream(1)
        assert s.last_alloc_count() == 0
        assert ret["clean"] and ret["verify_zero_u64"] == 0 and ret["stream_id"] == 1
        st_after = s.prefix_sam_stats()
        assert (st_after["cursor_nonzero_mask"] & (1 << 1)) == 0
        assert (st_after["cursor_nonzero_mask"] & (1 << 0)) != 0
        # Peer streams still match the immutable shared prefix identically.
        d5 = s.prefix_sam_draft(5, [42, 43, 44], depth=5)
        assert d5["tokens"] == (0, 77, 0, 88, 99)

        # Prefix rebuild wipes old prefix cleanly (zero cross-prefix leakage).
        s.prefix_sam_build([801, 802, 803, 804, 805, 806])
        assert s.last_alloc_count() == 0
        assert s.prefix_sam_draft(0, [42, 43, 44], depth=4)["match_len"] == 0
        assert s.prefix_sam_draft(0, [801, 802, 803], depth=4)["tokens"] == (804, 805, 806)

    report = s.close()
    assert report["all_clean"]
    assert report["verify_zero_u64"] == 0
    assert report["allocation_count"] == 0
    assert report["arena"]["verified_zero"]
    assert report["arena"]["verify_zero_u64"] == 0
    assert report["arena"]["allocation_count"] == 0


def test_context_clamp_and_avail_len_cap(ext):
    # Verify effective_ctx_end & clamp_stream_max_nodes under suffix_kv=True/False.
    assert effective_ctx_end(9216, 4096, shared_prefix_cap=8192, suffix_kv=True) == 5120
    assert effective_ctx_end(9216, 4096, shared_prefix_cap=8192, suffix_kv=False) == 9216
    assert clamp_stream_max_nodes(5119, 5120) == 1
    assert clamp_stream_max_nodes(5117, 5120) == 3
    assert clamp_stream_max_nodes(4500, 5120) == 16

    prefix = _make_32k_prefix()
    with SelkieRtSession(
        PLAN,
        tracked=True,
        terminal_ids=TERMINAL_IDS,
        vocab_size=VOCAB,
        prefix_sam_max_tokens=32768,
    ) as s:
        s.prefix_sam_build(prefix)
        # Stream 0 at ctx_end - 1: clamped to M_0 == 1 even with a 15-token SAM match.
        # Stream 1 matches end == n - 1 (match_len=4, draft_len=0): sam_used == 0.
        # Streams 2..15 have real SAM matches or neural hazards.
        streams = []
        for sid in range(16):
            if sid == 0:
                q = prefix[500:516].tolist()
                base_pos = 5119  # ctx_end - 1
            elif sid == 1:
                q = [99001, 99002, 99003, 99004]
                base_pos = 4200
            elif sid < 8:
                q = prefix[600 + sid * 30 : 616 + sid * 30].tolist()
                base_pos = 4200
            else:
                q = [190000 + sid, 190001 + sid, 190002 + sid]
                base_pos = 4200
            streams.append(
                {
                    "stream_id": sid,
                    "active": True,
                    "base_pos": base_pos,
                    "max_nodes": 16,
                    "query": q,
                    "neural_hazards": [0.54] * 15,
                }
            )
        wave = s.prefix_sam_plan_wave(streams, max_budget=128, ctx_end=5120)
        assert s.last_alloc_count() == 0
        plan = wave["plan"]
        assert plan["m_s"][0] == 1
        assert wave["drafts"][1]["match_len"] == 4 and wave["drafts"][1]["draft_len"] == 0
        assert plan["sam_used_s"][1] == 0
        # Soft neural floor M_s >= 2 when h_{s,1} >= 0.50 and bucket fits 2*B_live.
        for sid in range(1, 16):
            assert plan["m_s"][sid] >= 2
        assert plan["live_rows"] <= plan["bucket_rows"] <= 128


def test_anti_starvation_fairness_and_hysteresis(ext):
    # 8 high-confidence SAM whales + 8 neural streams with h1=0.54.
    streams = []
    for sid in range(16):
        if sid < 8:
            streams.append(
                {
                    "stream_id": sid,
                    "active": True,
                    "base_pos": 1000,
                    "max_nodes": 16,
                    "sam_match_len": 14,
                    "sam_draft_len": 15,
                    "hazard": [0.96] * 15,
                }
            )
        else:
            streams.append(
                {
                    "stream_id": sid,
                    "active": True,
                    "base_pos": 1000,
                    "max_nodes": 16,
                    "sam_match_len": 0,
                    "sam_draft_len": 0,
                    "hazard": [0.54] * 15,
                }
            )
    p_fair = ext.plan_prefix_waterfill(streams, max_budget=128, fairness_alpha=0.25)
    assert ext.last_waterfill_alloc_count() == 0
    p_unfair = ext.plan_prefix_waterfill(streams, max_budget=128, fairness_alpha=0.0, neural_floor_h1=1.0)
    assert ext.last_waterfill_alloc_count() == 0
    # Anti-starvation: every neural stream gets >= 2, and alpha=0.25 allocates strictly more to neural streams.
    assert min(p_fair["m_s"][8:]) >= 2
    assert sum(p_fair["m_s"][8:]) > sum(p_unfair["m_s"][8:])

    # Promotion hysteresis (+3%): prevents moving r64 -> r128 when improvement is tiny (< 3%).
    borderline = [
        {
            "stream_id": sid,
            "active": True,
            "base_pos": 1000,
            "max_nodes": 16,
            "hazard": [0.70] * 15,
        }
        for sid in range(16)
    ]
    p_no_hyst = ext.plan_prefix_waterfill(borderline, max_budget=128, prev_bucket=64, promo_hysteresis=0.0)
    p_hyst = ext.plan_prefix_waterfill(borderline, max_budget=128, prev_bucket=64, promo_hysteresis=0.20)
    assert p_hyst["bucket_rows"] <= p_no_hyst["bucket_rows"]


def test_binary_fork_width_1_to_16_and_q048_zero_kl(ext):
    # Track 20 default still rejects width 16; allow_wide=True unlocks 1..16 cleanly.
    with pytest.raises(ValueError):
        select_binary_fork_parents(16, 4)
    for w in range(1, 17):
        parents = select_binary_fork_parents(w, 4, mode=DecodeMode.REJECTION, allow_wide=True)
        topo = validate_at_most_one_binary_fork(parents)
        assert topo.width == w
        if w == 8:
            assert topo.fork_node == 0
        elif w not in (4,):
            assert topo.fork_node is None

    # plan_binary_fork_tree works across widths 1..16 with allow_wide=True.
    def row_fn(path):
        return DraftRow(np.arange(8), np.array([2.2, 1.8, 1.1, 0.5, 0.1, -0.2, -0.5, -1.0]), 3.0)

    for w in (3, 5, 6, 7, 9, 12, 16):
        tree = plan_binary_fork_tree(
            row_fn, 0, DecodeMode.REJECTION, w, lambda t: t == 7,
            rng=np.random.default_rng(11), allow_wide=True,
        )
        assert len(tree.tokens) == w and 7 not in tree.tokens

    # Exact Q0.48 zero-KL audit on:
    # (a) SAM -> Neural mid-chain handoff (M=12, 5 SAM Dirac + 6 Neural)
    # (b) Hybrid Track-20 M=8 Binary Fork (Child 1 = SAM Dirac, Child 2 = Neural excluding t_sam & terminals)
    vocab_small = 6
    target_logits = np.array([2.0, 1.4, 1.1, 0.6, 0.2, -0.5], dtype=np.float64)
    target_probs = np.exp(target_logits - np.max(target_logits))
    target_probs /= target_probs.sum()

    def small_row_fn(path):
        return DraftRow(np.arange(vocab_small), np.array([1.7, 1.5, 1.0, 0.4, 0.1, -0.4]), 2.8)

    # (a) Mid-chain handoff tree (M=12).
    chain_parents = tuple(range(-1, 11))
    chain_tree = build_hybrid_prefix_tree(
        root_token=0,
        width=12,
        parents=chain_parents,
        sam_tokens=(1, 2, 3, 1, 2),
        route="sam_neural_hybrid",
        forecast_el=7.5,
        vocab_size=vocab_small,
        terminal_ids=(5,),
        row_fn=small_row_fn,
        sampling=SamplingConfig(DecodeMode.REJECTION, temperature=1.0, top_p=1.0),
        rng=np.random.default_rng(17),
    )
    assert chain_tree.source_tags[:6] == ("root", "sam", "sam", "sam", "sam", "sam")
    assert all(tag == "neural" for tag in chain_tree.source_tags[6:])
    audit_chain = audit_tree_q048_exactness(chain_tree, [target_probs] * len(chain_tree.tokens))
    assert audit_chain["passed"] and audit_chain["max_kl_mbpb"] == 0.0 and audit_chain["errors"] == 0

    # (b) Hybrid Track-20 M=8 Binary Fork: Child 1 = SAM Dirac(0), Child 2 zeroes token 0 & terminal 5!
    fork_parents = select_binary_fork_parents(8, 4, mode=DecodeMode.REJECTION, allow_wide=True)
    fork_tree = build_hybrid_prefix_tree(
        root_token=1,
        width=8,
        parents=fork_parents,
        sam_tokens=(0, 2, 3, 4),
        route="binary_fork",
        forecast_el=4.2,
        vocab_size=vocab_small,
        terminal_ids=(5,),
        row_fn=small_row_fn,
        sampling=SamplingConfig(DecodeMode.REJECTION, temperature=1.0, top_p=1.0),
        rng=np.random.default_rng(23),
    )
    root_laws = fork_tree.laws[()]
    assert len(root_laws) == 2
    assert root_laws[0].kind == "dirac" and root_laws[0].ids.tolist() == [0]
    # Child 2 MUST have zero probability on t_sam (0) AND terminal (5)!
    c2_law = root_laws[1]
    assert c2_law.probs[c2_law.ids == 0].sum() == 0.0
    assert c2_law.probs[c2_law.ids == 5].sum() == 0.0
    assert c2_law.probs.sum() == pytest.approx(1.0, abs=1e-14)
    audit_fork = audit_tree_q048_exactness(fork_tree, [target_probs] * len(fork_tree.tokens))
    assert audit_fork["passed"] and audit_fork["max_kl_mbpb"] == 0.0 and audit_fork["errors"] == 0

    # Exact full-enumeration marginal check over all Child-2 draws under Q0.48:
    # sum_{c2} q2(c2) * E[emitted | (t_sam, c2)] == target_q EXACTLY (0.0 mBPB KL)!
    scale = q048.Q048_SCALE
    target_q = q048.quantize_q048(target_probs)
    p_frac = tuple(Fraction(int(c), scale) for c in target_q.tolist())
    q1_law = ((0,), (Fraction(1),))
    q2_counts = q048.quantize_q048(c2_law.probs)
    q2_frac = tuple(Fraction(int(c), scale) for c in q2_counts.tolist())
    q2_law = (tuple(int(i) for i in c2_law.ids), q2_frac)
    integrated = [Fraction(0)] * vocab_small
    for tok2, prob2 in zip(q2_law[0], q2_law[1]):
        if prob2 == 0:
            continue
        m_ex, miss_ex, res_ex = residual_sibling_coupling_exact([0, tok2], p_frac, [q1_law, q2_law])
        integrated[0] += prob2 * m_ex[0]
        integrated[tok2] += prob2 * m_ex[1]
        for v in range(vocab_small):
            integrated[v] += prob2 * miss_ex * res_ex[v]
    assert tuple(integrated) == p_frac  # Exact zero-bias / 0.0 mBPB KL identity!

    # Verify with verify_tree_exact across all 3 modes (GREEDY, COUPLED, REJECTION).
    logits_mat = np.tile(target_logits, (len(fork_tree.tokens), 1))
    for mode in (DecodeMode.GREEDY, DecodeMode.COUPLED, DecodeMode.REJECTION):
        cfg = SamplingConfig(mode=mode, temperature=1.0, top_p=1.0, seed=9, terminal_ids=(5,))
        t_mode = build_hybrid_prefix_tree(
            root_token=1,
            width=8,
            parents=fork_parents,
            sam_tokens=(0, 2, 3, 4),
            route="binary_fork",
            forecast_el=4.2,
            vocab_size=vocab_small,
            terminal_ids=(5,),
            row_fn=small_row_fn,
            sampling=cfg,
            rng=np.random.default_rng(31),
            gumbel_fn=lambda d, ids: gumbel_field(9, 100 + d, ids),
        )
        dec = verify_tree_exact(t_mode, logits_mat, cfg, 100, np.random.default_rng(33), vocab_size=vocab_small)
        assert dec.kl_mbpb == 0.0 and dec.mass_error <= 1e-14


def test_end_to_end_bridge_spec_ctrl_and_f0_invariance(ext):
    prefix = _make_32k_prefix()
    vocab_small = 100000

    def row_fn(path):
        ids = np.array([11, 12, 13, 14, 15, 16, 17, 18], dtype=np.intp)
        logits = np.array([2.1, 1.6, 1.2, 0.9, 0.5, 0.2, 0.0, -0.3], dtype=np.float64)
        return DraftRow(ids, logits, float(np.logaddexp.reduce(logits)))

    with SelkieRtSession(
        PLAN,
        tracked=True,
        terminal_ids=TERMINAL_IDS,
        vocab_size=VOCAB,
        prefix_sam_max_tokens=32768,
    ) as s:
        s.prefix_sam_build(prefix)
        reqs = []
        for sid in range(16):
            if sid < 8:
                recent = tuple(int(x) for x in prefix[1000 + sid * 40 : 1016 + sid * 40])
            else:
                recent = (170000 + sid, 170001 + sid, 170002 + sid)
            reqs.append(
                PrefixStreamRequest(
                    stream_id=sid,
                    root_token=int(recent[-1]),
                    base_pos=4096 + sid,
                    recent_tokens=recent,
                    neural_hazards=(0.54,) * 15,
                    row_fn=row_fn,
                    allow_binary_fork=(sid == 8),
                    root_top1_prob=0.35 if sid == 8 else 0.70,
                    fork_child2_mass=0.25 if sid == 8 else 0.0,
                )
            )
        # Joint F0-measurability: different RNG seeds MUST freeze identical (bucket, M_s, route_s, parents)!
        frozen_sigs = set()
        last_wave = None
        for seed in range(8):
            wave = plan_and_draft_prefix_wave(
                s,
                reqs,
                prefix_len=4096,
                max_ctx=9216,
                vocab_size=VOCAB,
                terminal_ids=TERMINAL_IDS,
                shared_prefix_cap=8192,
                suffix_kv=True,
                sampling=SamplingConfig(DecodeMode.REJECTION, temperature=0.8, top_p=0.95),
                rng=np.random.default_rng(seed),
            )
            sig = (
                wave.bucket_rows,
                tuple(sorted(wave.m_by_stream.items())),
                tuple(sorted(wave.route_by_stream.items())),
                tuple((k, wave.trees_by_stream[k].parents) for k in sorted(wave.trees_by_stream)),
            )
            frozen_sigs.add(sig)
            last_wave = wave
        assert len(frozen_sigs) == 1
        assert last_wave is not None
        assert len(last_wave.spec_ctrl_bytes) == SPEC_CTRL_BYTES == 9024
        data = last_wave.spec_ctrl_bytes
        version, bucket, live, _, flags, prefix, *_ = SPEC_CTRL_HEADER.unpack_from(data)
        assert (version, bucket, live) == (1, last_wave.bucket_rows, last_wave.live_rows)
        assert prefix == 4096 and flags & 1
        for r in range(live):
            pos, token, *_ = SPEC_CTRL_ROW.unpack_from(data, (r-SPEC_R_MAX)*SPEC_CTRL_ROW.size)
            assert 0 <= token < VOCAB and token not in TERMINAL_IDS
            assert pos < last_wave.ctx_end


def test_latency_and_workload_throughput_gate(ext):
    prefix = _make_32k_prefix(seed=101)
    rng = np.random.default_rng(202)
    with SelkieRtSession(
        PLAN,
        tracked=True,
        terminal_ids=TERMINAL_IDS,
        vocab_size=VOCAB,
        prefix_sam_max_tokens=32768,
    ) as s:
        build_meta = s.prefix_sam_build(prefix)
        assert build_meta["build_us"] <= 5000.0  # comfortably fast on any CPU

        # B=32 mixed 50/50 workload latency benchmark in pure C++20.
        streams_b32 = []
        for sid in range(32):
            if sid < 16:
                pos = int(rng.integers(20, 32700))
                q = prefix[pos : pos + 16].tolist()
            else:
                q = rng.integers(60000, 180000, size=16).tolist()
            streams_b32.append(
                {
                    "stream_id": sid,
                    "active": True,
                    "base_pos": 4096,
                    "max_nodes": 16,
                    "query": q,
                    "neural_hazards": [0.54] * 15,
                }
            )
        # Warmup + measure 500 waves.
        s.prefix_sam_bench_wave(streams_b32, 50, max_budget=128, ctx_end=8192)
        bench = s.prefix_sam_bench_wave(streams_b32, 500, max_budget=128, ctx_end=8192)
        assert bench["heap_allocs_total"] == 0
        assert bench["p95_us"] <= 15.0, f"p95_us={bench['p95_us']:.3f} > 15.0 us"

        # Verify all_novel 0.0% regression & mixed >= +20% net tok/s lift using solo M5U anchors.
        anchors = {16: 47.49, 32: 58.61, 64: 63.3315, 128: 86.64}
        novel_streams_b32 = [
            {
                "stream_id": sid,
                "active": True,
                "base_pos": 4096,
                "max_nodes": 16,
                "query": [180000 + sid, 180100 + sid, 180200 + sid],
                "neural_hazards": [0.54] * 15,
            }
            for sid in range(32)
        ]
        wf_novel_b32 = s.prefix_sam_plan_wave(novel_streams_b32, max_budget=128, ctx_end=8192)["plan"]
        u4_novel_el = 32 * sum(0.54 ** d for d in range(4))
        u4_novel_toks = u4_novel_el / (anchors[128] * 1e-3)
        wf_novel_toks = wf_novel_b32["total_expected_tokens"] / (anchors[wf_novel_b32["bucket_rows"]] * 1e-3)
        assert wf_novel_toks >= u4_novel_toks  # 0.0% regression on all_novel!

        mixed_streams_b32 = [
            {
                "stream_id": sid,
                "active": True,
                "base_pos": 4096,
                "max_nodes": 16,
                "query": (
                    prefix[1000 + sid * 100 : 1016 + sid * 100].tolist()
                    if sid < 16
                    else [180000 + sid, 180100 + sid, 180200 + sid]
                ),
                "neural_hazards": [0.54] * 15,
            }
            for sid in range(32)
        ]
        wf_mixed_b32 = s.prefix_sam_plan_wave(mixed_streams_b32, max_budget=128, ctx_end=8192)["plan"]
        u4_mixed_el = 16 * sum(0.96 ** d for d in range(4)) + 16 * sum(0.54 ** d for d in range(4))
        u4_mixed_toks = u4_mixed_el / (anchors[128] * 1e-3)
        wf_mixed_toks = wf_mixed_b32["total_expected_tokens"] / (anchors[wf_mixed_b32["bucket_rows"]] * 1e-3)
        assert (wf_mixed_toks / u4_mixed_toks - 1.0) >= 0.20
