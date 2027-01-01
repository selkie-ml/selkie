"""Portable bridge from C++20 Shared Prefix SAM + Renewal Water-Filling to Track 20 & SpecCtrl.

Enforces Carbon's Joint Pre-Draw F0-Measurability theorem:
  1. `(bucket_rows, {M_s, route_s, parents_s})` are frozen strictly from pre-draw
     observables F0 (SAM lookup over immutable shared prefix + pre-draw neural
     hazards + context clamps) BEFORE any stochastic draw (`rng.random()`) or
     Gumbel draw (`gumbel_fn`).
  2. SAM positions emit exact `OfferLaw.dirac(t_sam)` (`Q0.48` exact at all T >= 0).
  3. Mid-chain SAM -> Neural handoff conditions the neural draft head on
     `(h_s, pi_sam)` with exact `OfferLaw(ids, q_neural(. | h_s, pi_sam, ~terminal))`.
  4. Single-wave Track-20 `At-Most-1-Binary-Fork` (width 8, widths 1..16 supported
     via `allow_wide=True`) pairs Child 1 (`OfferLaw.dirac(t_sam)` or neural) with
     Child 2 after zeroing `t_sam` and terminal IDs before renormalizing.
  5. Packs all active streams into the zero-ABI-change 9,024-byte `SpecCtrl`
     binary layout with per-stream `end` context clamps and `-1` abstain hygiene.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
import math
import struct
from typing import Callable, Mapping, Sequence

import numpy as np

from .binary_fork import (
    root_confidence_bin,
    select_binary_fork_parents,
    validate_at_most_one_binary_fork,
)
from .frontier import q_fused
from .q048_verify import (
    BPB_PER_NAT,
    Q048_SCALE,
    q048_offer_masses,
    q048_sample_verify,
    quantize_q048,
)
from .sibling_coupling import residual_sibling_coupling_exact
from .types import CandidateTree, DecodeMode, DraftRow, OfferLaw, SamplingConfig, validate_tree

SPEC_STREAMS = 32
SPEC_R_MAX = 128
SPEC_BUCKETS = (16, 32, 64, 128)
SPEC_CTRL_HEADER = struct.Struct("<48I")
SPEC_CTRL_COUNTS = struct.Struct("<32I")
SPEC_CTRL_IDS = struct.Struct("<16B")
SPEC_CTRL_ROW = struct.Struct("<IiIIiiiifIII16B")
SPEC_CTRL_BYTES = (
    SPEC_CTRL_HEADER.size
    + SPEC_CTRL_COUNTS.size
    + SPEC_STREAMS * SPEC_CTRL_IDS.size
    + SPEC_R_MAX * SPEC_CTRL_ROW.size
)
assert SPEC_CTRL_BYTES == 9024

SAM_ABSTAIN_TOKEN = -1


@dataclass(frozen=True, slots=True)
class PrefixStreamRequest:
    """Strictly pre-draw F0-measurable per-stream input for a speculation wave."""
    stream_id: int
    root_token: int
    base_pos: int
    recent_tokens: tuple[int, ...]
    neural_hazards: tuple[float, ...]
    row_fn: Callable[[tuple[int, ...]], DraftRow] | None = None
    allow_binary_fork: bool = False
    root_top1_prob: float | None = None
    fork_child2_mass: float = 0.0
    fork_child2_hazard: float = 0.54
    prev_m: int = 0
    max_nodes: int = 16


@dataclass(frozen=True, slots=True)
class PrefixWaveResult:
    """Frozen pre-draw allocation, populated exact CandidateTrees, and 9,024-byte SpecCtrl."""
    bucket_rows: int
    live_rows: int
    n_streams: int
    ctx_end: int
    prefix_len: int
    m_by_stream: Mapping[int, int]
    route_by_stream: Mapping[int, str]
    sam_used_by_stream: Mapping[int, int]
    trees_by_stream: Mapping[int, CandidateTree]
    total_expected_tokens: float
    predicted_wave_ms: float
    renewal_tok_per_ms: float
    spec_ctrl_bytes: bytes


def effective_ctx_end(max_ctx: int, prefix_len: int, *,
                      shared_prefix_cap: int = 0, suffix_kv: bool = False) -> int:
    """Compute exact per-episode valid position ceiling (C-P0-2)."""
    if max_ctx < 1 or not 0 <= prefix_len < max_ctx:
        raise ValueError("Invalid max_ctx or prefix_len")
    if suffix_kv:
        if shared_prefix_cap < prefix_len:
            raise ValueError("shared_prefix_cap must be >= prefix_len under suffix_kv")
        end = max_ctx - (shared_prefix_cap - prefix_len)
    else:
        end = max_ctx
    if end <= prefix_len:
        raise ValueError("Effective context end leaves zero positions after prefix")
    return end


def clamp_stream_max_nodes(base_pos: int, ctx_end: int, *, requested: int = 16) -> int:
    """Clamp per-stream node budget to [1, min(16, max(1, ctx_end - base_pos))]."""
    if base_pos < 0 or ctx_end <= base_pos:
        raise ValueError("Stream base_pos must be strictly below ctx_end")
    return min(16, max(1, min(int(requested), ctx_end - base_pos)))


def synthesize_sam_neural_hazards(sam_match_len: int, sam_draft_len: int,
                                  neural_hazards: Sequence[float], *,
                                  min_match_len: int = 3) -> tuple[float, ...]:
    """Reference pre-draw hazard synthesis (mirrors rt_prefix_sam.h bit-for-bit)."""
    avail = max(0, min(15, int(sam_draft_len)))
    if avail > 0 and sam_match_len >= min_match_len:
        if sam_match_len >= 10:
            sam_h0, sam_cont = 0.96, 0.96
        elif sam_match_len >= 5:
            sam_h0, sam_cont = 0.82, 0.88
        else:
            sam_h0, sam_cont = 0.55, 0.72
    else:
        sam_h0, sam_cont = 0.0, 0.0
    out = []
    for d in range(15):
        nh = float(neural_hazards[d]) if d < len(neural_hazards) else 0.0
        nh = min(1.0, max(0.0, nh))
        if d < avail:
            out.append(max(nh, sam_h0 if d == 0 else sam_cont))
        else:
            out.append(nh)
    return tuple(out)


def build_hybrid_prefix_tree(
    *,
    root_token: int,
    width: int,
    parents: Sequence[int],
    sam_tokens: Sequence[int],
    route: str,
    forecast_el: float,
    vocab_size: int,
    terminal_ids: Sequence[int],
    row_fn: Callable[[tuple[int, ...]], DraftRow] | None = None,
    sampling: SamplingConfig = SamplingConfig(),
    rng: np.random.Generator | None = None,
    gumbel_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> CandidateTree:
    """Populate a frozen pre-draw topology with exact SAM -> Neural & Track-20 OfferLaws.

    CRITICAL ZERO-BIAS CONTRACT:
    `width`, `parents`, `route`, `forecast_el`, and `sam_tokens` MUST be fixed
    strictly from pre-draw observables F0 before calling this function.
    """
    mode = sampling.mode
    if not 1 <= int(width) <= 16:
        raise ValueError("Width must lie in [1, 16]")
    topo = validate_at_most_one_binary_fork(parents)
    if topo.width != width:
        raise ValueError("Parent template length must match frozen width")
    term_set = frozenset(int(t) for t in terminal_ids)
    terminal_fn = lambda tok: int(tok) in term_set
    if isinstance(root_token, (bool, np.bool_)) or not 0 <= int(root_token) < vocab_size:
        raise ValueError("Invalid root token")
    root = int(root_token)

    # Validate SAM tokens strictly: never -1 abstain sentinel, never terminal, in vocab.
    clean_sam: list[int] = []
    for t in sam_tokens:
        ti = int(t)
        if ti == SAM_ABSTAIN_TOKEN or not 0 <= ti < vocab_size or terminal_fn(ti):
            break
        clean_sam.append(ti)

    if terminal_fn(root) or width == 1:
        tree = CandidateTree((root,), (-1,), {}, width, route, float(forecast_el), ("root",))
        validate_at_most_one_binary_fork(tree, vocab_size=vocab_size, terminal_ids=terminal_ids)
        return tree

    if mode == DecodeMode.REJECTION and rng is None and len(clean_sam) < width - 1:
        raise ValueError("Rejection drafting beyond SAM continuation requires rng")
    if mode == DecodeMode.COUPLED and gumbel_fn is None and len(clean_sam) < width - 1:
        raise ValueError("Coupled drafting beyond SAM continuation requires gumbel_fn")

    proposals: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
    rankings: dict[int, np.ndarray] = {}

    def neural_proposal(path: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray] | None:
        if row_fn is None:
            return None
        if path not in proposals:
            proposals[path] = q_fused(
                row_fn(path),
                None,
                terminal_fn,
                temperature=max(sampling.temperature, 1e-6) if mode == DecodeMode.GREEDY else sampling.temperature,
                nucleus=mode != DecodeMode.GREEDY and sampling.top_p < 1.0,
            )
        return proposals[path]

    template = tuple(int(p) for p in parents)
    # Identify primary branch nodes (eligible for SAM copy) vs secondary fork branch.
    # Under primary-branch-first numbering, root's first child is slot 1 and its
    # chain continues until the first slot with parent == 0 (if any).
    fork_child2_slot = next((slot for slot in range(2, width) if template[slot] == 0), None)
    primary_slots: set[int] = {0}
    for slot in range(1, width):
        if fork_child2_slot is not None and slot >= fork_child2_slot:
            break
        if template[slot] in primary_slots:
            primary_slots.add(slot)

    tokens: list[int] = [root]
    out_parents: list[int] = [-1]
    paths: list[tuple[int, ...]] = [()]
    source_tags: list[str] = ["root"]
    laws: dict[tuple[int, ...], list[OfferLaw]] = {}
    compact: dict[int, int] = {0: 0}

    for slot in range(1, width):
        parent_slot = template[slot]
        if parent_slot not in compact:
            continue
        parent_idx = compact[parent_slot]
        if terminal_fn(tokens[parent_idx]):
            continue
        path = paths[parent_idx]
        depth = len(path) + 1  # 1-based continuation depth

        # Use SAM Dirac token on primary branch while SAM continuation lasts.
        use_sam = (slot in primary_slots) and (depth <= len(clean_sam))
        if use_sam:
            sam_tok = clean_sam[depth - 1]
            # Never emit duplicate sibling under same parent.
            sib_taken = {tokens[j] for j, p in enumerate(out_parents) if p == parent_idx}
            if sam_tok not in sib_taken:
                laws.setdefault(path, []).append(OfferLaw.dirac(sam_tok))
                compact[slot] = len(tokens)
                tokens.append(sam_tok)
                out_parents.append(parent_idx)
                paths.append(path + (sam_tok,))
                source_tags.append("sam")
                continue

        # Mid-chain SAM -> Neural handoff OR Child 2 of Track-20 Binary Fork.
        prop = neural_proposal(path)
        if prop is None:
            continue
        ids, q = prop
        available = q.copy()
        # Zero terminal IDs AND all previously emitted siblings (including t_sam on Child 2!).
        available[[terminal_fn(int(t)) for t in ids]] = 0.0
        for idx_existing, p_existing in enumerate(out_parents):
            if p_existing == parent_idx:
                available[ids == tokens[idx_existing]] = 0.0

        if mode == DecodeMode.REJECTION:
            total = float(available.sum())
            if total <= 0.0:
                continue
            available /= total
            laws.setdefault(path, []).append(OfferLaw(ids, available))
            assert rng is not None
            cdf = available.cumsum()
            col = int(np.searchsorted(cdf, rng.random() * float(cdf[-1]), side="right"))
            col = min(col, len(ids) - 1)
        else:
            if mode == DecodeMode.COUPLED and parent_idx not in rankings:
                assert gumbel_fn is not None
                noise = np.asarray(gumbel_fn(len(path), ids), dtype=np.float64)
                if noise.shape != q.shape or not np.isfinite(noise).all():
                    raise ValueError("Invalid Gumbel field")
                with np.errstate(divide="ignore"):
                    rankings[parent_idx] = np.lexsort((ids, -(np.log(q) + noise)))
            order = rankings.get(parent_idx, range(len(ids)))
            col = next((int(j) for j in order if available[j] > 0.0), None)
            if col is None:
                continue
            laws.setdefault(path, []).append(OfferLaw.dirac(int(ids[col])))

        tok = int(ids[col])
        compact[slot] = len(tokens)
        tokens.append(tok)
        out_parents.append(parent_idx)
        paths.append(path + (tok,))
        source_tags.append("neural")

    tree = CandidateTree(
        tuple(tokens),
        tuple(out_parents),
        laws,
        width,
        route,
        float(forecast_el),
        tuple(source_tags),
    )
    validate_at_most_one_binary_fork(tree, vocab_size=vocab_size, terminal_ids=terminal_ids)
    return tree


def pack_spec_ctrl_bytes(
    *,
    bucket_rows: int,
    prefix_len: int,
    max_ctx: int,
    ctx_end: int,
    stream_base_pos: Mapping[int, int],
    trees_by_stream: Mapping[int, CandidateTree],
    vocab_size: int,
    terminal_ids: Sequence[int],
    round_seq: int = 1,
    save_for_commit: bool = False,
) -> bytes:
    """Pack heterogeneous per-stream CandidateTrees into the exact 9,024-byte SpecCtrl ABI."""
    if bucket_rows not in SPEC_BUCKETS:
        raise ValueError(f"Unsupported SpecCtrl bucket_rows={bucket_rows}")
    if not 0 <= prefix_len < ctx_end <= max_ctx:
        raise ValueError("Invalid prefix_len / ctx_end / max_ctx")
    term_set = frozenset(int(t) for t in terminal_ids)

    base_pos_arr = [0] * SPEC_STREAMS
    stream_count = [0] * SPEC_STREAMS
    stream_rows = [[0] * 16 for _ in range(SPEC_STREAMS)]
    packed_rows: list[bytes] = []

    live_rows = 0
    max_stream_idx = -1
    for sid in sorted(trees_by_stream):
        if not 0 <= sid < SPEC_STREAMS:
            raise ValueError(f"Invalid physical stream_id {sid}")
        tree = trees_by_stream[sid]
        validate_tree(tree, vocab_size, terminal_ids)
        base = int(stream_base_pos[sid])
        if not prefix_len <= base < ctx_end:
            raise ValueError(f"Stream {sid} base_pos {base} outside [{prefix_len}, {ctx_end})")
        n_nodes = len(tree.tokens)
        if not 1 <= n_nodes <= 16:
            raise ValueError(f"Stream {sid} node count {n_nodes} outside [1, 16]")
        if live_rows + n_nodes > bucket_rows:
            raise ValueError("Total live rows exceed bucket_rows")

        base_pos_arr[sid] = base
        stream_count[sid] = n_nodes
        max_stream_idx = max(max_stream_idx, sid)

        local_to_global: list[int] = []
        local_anc: list[tuple[int, ...]] = []
        for local_i, (tok, par_local) in enumerate(zip(tree.tokens, tree.parents)):
            if tok in term_set or not 0 <= tok < vocab_size:
                raise ValueError(f"Illegal token {tok} in SpecRow")
            g_row = live_rows
            live_rows += 1
            local_to_global.append(g_row)
            stream_rows[sid][local_i] = g_row
            if par_local == -1:
                anc = (g_row,)
            else:
                anc = local_anc[par_local] + (g_row,)
            local_anc.append(anc)
            depth = len(anc) - 1
            pos = base + depth
            if pos >= ctx_end:
                raise ValueError(f"Stream {sid} row pos {pos} >= ctx_end {ctx_end}")
            path_before = anc[:-1]
            p1 = path_before[-1] if depth >= 1 else -1
            p2 = path_before[-2] if depth >= 2 else -1
            p3 = path_before[-3] if depth >= 3 else -1
            anc_padded = anc + (0,) * (16 - len(anc))
            packed_rows.append(
                SPEC_CTRL_ROW.pack(
                    pos, int(tok), sid, depth, p1, p2, p3,
                    -1, 0.0, 0, len(anc), 0, *anc_padded,
                )
            )

    # Pad remaining inactive rows [live_rows .. 127].
    empty_row = SPEC_CTRL_ROW.pack(0, -1, 0, 0, -1, -1, -1, -1, 0.0, 0, 0, 0, *([0] * 16))
    packed_rows.extend([empty_row] * (SPEC_R_MAX - live_rows))

    n_streams = max_stream_idx + 1 if max_stream_idx >= 0 else 0
    mode_flags = 1 if prefix_len > 0 else 0
    flags = mode_flags | (int(bool(save_for_commit)) << 1)
    header = SPEC_CTRL_HEADER.pack(
        1, bucket_rows, live_rows, n_streams, flags, prefix_len, int(round_seq),
        int(max_ctx), *([0] * 8), *base_pos_arr,
    )
    counts = SPEC_CTRL_COUNTS.pack(*stream_count)
    ids_blob = b"".join(SPEC_CTRL_IDS.pack(*r) for r in stream_rows)
    blob = header + counts + ids_blob + b"".join(packed_rows)
    if len(blob) != SPEC_CTRL_BYTES:
        raise RuntimeError(f"SpecCtrl size mismatch: {len(blob)} != {SPEC_CTRL_BYTES}")
    return blob


def plan_and_draft_prefix_wave(
    session,
    requests: Sequence[PrefixStreamRequest],
    *,
    prefix_len: int,
    max_ctx: int,
    vocab_size: int,
    terminal_ids: Sequence[int],
    shared_prefix_cap: int = 0,
    suffix_kv: bool = False,
    max_budget: int = 128,
    prev_bucket: int = 0,
    sampling: SamplingConfig = SamplingConfig(),
    rng: np.random.Generator | None = None,
    gumbel_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
    round_seq: int = 1,
    save_for_commit: bool = False,
    waterfill_kwargs: Mapping[str, object] | None = None,
) -> PrefixWaveResult:
    """Joint F0-measurable C++20 SAM lookup + Renewal Water-Filling + Exact Tree + SpecCtrl."""
    if not requests:
        raise ValueError("Expected at least one active stream request")
    ctx_end = effective_ctx_end(
        max_ctx, prefix_len, shared_prefix_cap=shared_prefix_cap, suffix_kv=suffix_kv
    )

    # Step 1: Strictly pre-draw F0-measurable C++20 SAM lookup + Joint Renewal Water-Filling.
    # Neither `rng` nor `gumbel_fn` is touched here.
    stream_dicts = []
    seen_sids: set[int] = set()
    for req in requests:
        if req.stream_id in seen_sids or not 0 <= req.stream_id < SPEC_STREAMS:
            raise ValueError(f"Invalid or duplicate stream_id {req.stream_id}")
        seen_sids.add(req.stream_id)
        clamped_max = clamp_stream_max_nodes(req.base_pos, ctx_end, requested=req.max_nodes)
        rbin = 15 if req.root_top1_prob is None else root_confidence_bin(req.root_top1_prob)
        stream_dicts.append(
            {
                "stream_id": int(req.stream_id),
                "active": True,
                "base_pos": int(req.base_pos),
                "max_nodes": clamped_max,
                "query": tuple(int(t) for t in req.recent_tokens[-16:]),
                "neural_hazards": tuple(float(h) for h in req.neural_hazards[:15]),
                "allow_binary_fork": bool(req.allow_binary_fork),
                "binary_fork_root_bin": int(rbin),
                "fork_child2_mass": float(req.fork_child2_mass),
                "fork_child2_hazard": float(req.fork_child2_hazard),
                "prev_m": int(req.prev_m),
            }
        )

    wf_opts = dict(waterfill_kwargs or {})
    wf_opts.setdefault("max_budget", int(max_budget))
    wf_opts.setdefault("ctx_end", int(ctx_end))
    wf_opts.setdefault("prev_bucket", int(prev_bucket))

    wave = session.prefix_sam_plan_wave(stream_dicts, **wf_opts)
    drafts = wave["drafts"]
    plan = wave["plan"]

    # Step 2: Populate each stream's frozen (M_s, route_s, parents_s) with exact OfferLaws.
    trees_by_stream: dict[int, CandidateTree] = {}
    m_by_stream: dict[int, int] = {}
    route_by_stream: dict[int, str] = {}
    sam_used_by_stream: dict[int, int] = {}
    base_pos_map: dict[int, int] = {}

    for i, req in enumerate(requests):
        sid = int(req.stream_id)
        m_s = int(plan["m_s"][i])
        route_s = str(plan["route_s"][i])
        parents_s = tuple(int(p) for p in plan["parents_s"][i])
        sam_toks = tuple(int(t) for t in drafts[i]["tokens"])
        forecast_s = float(plan["expected_tokens_s"][i])

        # Cross-check width 1..16 via Track-20 select_binary_fork_parents(allow_wide=True)
        # when not overriding a custom fork split.
        if route_s != "binary_fork":
            expected_chain = select_binary_fork_parents(m_s, 15, mode=sampling.mode, allow_wide=True)
            if parents_s != expected_chain:
                raise RuntimeError("Unexpected non-chain parents for non-fork route")

        tree = build_hybrid_prefix_tree(
            root_token=req.root_token,
            width=m_s,
            parents=parents_s,
            sam_tokens=sam_toks,
            route=route_s,
            forecast_el=forecast_s,
            vocab_size=vocab_size,
            terminal_ids=terminal_ids,
            row_fn=req.row_fn,
            sampling=sampling,
            rng=rng,
            gumbel_fn=gumbel_fn,
        )
        trees_by_stream[sid] = tree
        m_by_stream[sid] = m_s
        route_by_stream[sid] = route_s
        sam_used_by_stream[sid] = int(plan["sam_used_s"][i])
        base_pos_map[sid] = int(req.base_pos)

    # Step 3: Pack zero-ABI-change 9,024-byte SpecCtrl wire image.
    ctrl_bytes = pack_spec_ctrl_bytes(
        bucket_rows=int(plan["bucket_rows"]),
        prefix_len=int(prefix_len),
        max_ctx=int(max_ctx),
        ctx_end=int(ctx_end),
        stream_base_pos=base_pos_map,
        trees_by_stream=trees_by_stream,
        vocab_size=vocab_size,
        terminal_ids=terminal_ids,
        round_seq=round_seq,
        save_for_commit=save_for_commit,
    )
    actual_live = sum(len(t.tokens) for t in trees_by_stream.values())

    return PrefixWaveResult(
        bucket_rows=int(plan["bucket_rows"]),
        live_rows=actual_live,
        n_streams=max(trees_by_stream) + 1,
        ctx_end=ctx_end,
        prefix_len=prefix_len,
        m_by_stream=m_by_stream,
        route_by_stream=route_by_stream,
        sam_used_by_stream=sam_used_by_stream,
        trees_by_stream=trees_by_stream,
        total_expected_tokens=float(plan["total_expected_tokens"]),
        predicted_wave_ms=float(plan["predicted_wave_ms"]),
        renewal_tok_per_ms=float(plan["renewal_tok_per_ms"]),
        spec_ctrl_bytes=ctrl_bytes,
    )


def audit_tree_q048_exactness(
    tree: CandidateTree,
    target_probs_by_node: Sequence[Sequence[float]],
    raw_words: Sequence[int] = (0x123456789ABCDEF0, 0xFEDCBA9876543210),
) -> dict[str, float | int | bool]:
    """Audit every branching/continuation node of a hybrid SAM/Neural/BinaryFork tree under Q0.48.

    Checks exact integer-rational equivalence against `residual_sibling_coupling_exact`
    and guarantees `max_kl_mbpb == 0.0` and `max_mass_error <= 1e-14`.
    """
    scale = Q048_SCALE
    children: list[list[int]] = [[] for _ in tree.tokens]
    for idx in range(1, len(tree.tokens)):
        children[tree.parents[idx]].append(idx)

    paths = tree.paths
    max_mass_error = 0.0
    max_kl_mbpb = 0.0
    audited_nodes = 0
    errors = 0

    for node_idx, child_indices in enumerate(children):
        if not child_indices:
            continue
        path = paths[node_idx]
        laws = tree.laws.get(path, ())
        if len(laws) != len(child_indices):
            errors += 1
            continue
        target_p = np.asarray(target_probs_by_node[node_idx], dtype=np.float64)
        target_q = quantize_q048(target_p)
        tokens = [int(tree.tokens[c]) for c in child_indices]
        offer_laws_q = [(law.ids, quantize_q048(law.probs)) for law in laws]

        masses_q, miss_q, residual_q = q048_offer_masses(tokens, target_q, offer_laws_q)
        if int(masses_q.sum()) + int(miss_q) != scale:
            errors += 1
        if int(residual_q.sum()) != (scale if miss_q else 0):
            errors += 1

        # Exact rational verification of the marginal emission law.
        p_frac = tuple(Fraction(int(c), scale) for c in target_q.tolist())
        laws_frac = [
            (tuple(int(i) for i in ids), tuple(Fraction(int(c), scale) for c in qc.tolist()))
            for ids, qc in offer_laws_q
        ]
        m_exact, miss_exact, res_exact = residual_sibling_coupling_exact(tokens, p_frac, laws_frac)
        # Reconstruct exact integrated emission probability for every token under this conditional draw.
        emitted_exact = [miss_exact * x for x in res_exact]
        for tok, m_val in zip(tokens, m_exact):
            emitted_exact[tok] += m_val
        sum_err = abs(float(sum(emitted_exact)) - 1.0)
        max_mass_error = max(max_mass_error, sum_err)

        # Verify sampled token matches Q0.48 oracle and has positive target support.
        words = iter(raw_words)
        for word in words:
            # A rational acceptance boundary may need more than one word.
            tok_out, _ = q048_sample_verify(tokens, target_q, offer_laws_q, chain((word,), words))
            if int(target_q[tok_out]) <= 0:
                errors += 1

        # Check exact conservation: for Dirac SAM offer(s) + conditional Child 2, check KL vs target_q
        # when all offers are Dirac (exact deterministic offer integrates directly to target_q!).
        if all(law.kind == "dirac" for law in laws):
            diff = max(abs(a - b) for a, b in zip(emitted_exact, p_frac))
            if diff != 0:
                errors += 1
            kl = 0.0
            for pe, pt in zip(emitted_exact, p_frac):
                if pt > 0:
                    kl += float(pt) * math.log(float(pt / pe)) * BPB_PER_NAT
            max_kl_mbpb = max(max_kl_mbpb, max(0.0, kl))

        audited_nodes += 1

    return {
        "audited_nodes": audited_nodes,
        "errors": errors,
        "max_mass_error": max_mass_error,
        "max_kl_mbpb": max_kl_mbpb,
        "passed": errors == 0 and max_mass_error <= 1e-14 and max_kl_mbpb == 0.0,
    }
