"""Single-pass and split cascade NAX attention with stream-grouped suffixes.

Pass 1 tiles flattened query rows across all streams over canonical Split-K chunks
of ``[canon_lo, ctl.prefix)`` in ``SHARED_PREFIX_RO`` and writes FP32 partials
``(num[128], peak, mass)`` into ``Arena.cascade_partial`` (Slot 6 tail).
Canonical Split-K bounds depend only on ``(ctl.prefix, W, z.sliding, SK)``,
guaranteeing 0-ULP cross-stream row invariance, while per-tile leading-tile skip
avoids reading fully masked prefix tiles on deep suffixes.

Pass 2 groups rows strictly within each stream (``CASCADE_R_TILE = min(16 // G, 16)``),
merges the Pass-1 Split-K partials with the sink using a ``mass > 0.0f`` guarded
online LSE monoid with a finite empty sentinel, accumulates
the stream-private suffix via NAX, and finishes any remaining edge + speculative
tree keys. The concurrent variant computes private partials alongside Pass 1
and performs the same fold in a separate merge kernel.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
import re

from selkie.lower.execution_plan import AccessMode, ByteSpan
from selkie.hw_knowledge import M5U_REALIZED_BW_GBS

from .inkling_ms_spec_moe_hybrid import SPEC_BUCKETS
from .inkling_ms_spec_unified_gqa import UnifiedGQAStrategy, choose_unified_sk

CASCADE_SK_MAX = 8
CASCADE_PARTIAL_STRIDE = 130  # 128 f32 numerator + 1 f32 peak + 1 f32 mass (520 B)
CASCADE_Q_MACROS = (16, 32)
CASCADE_ALLOWED_SKS = (1, 2, 4, 8)
CASCADE_DEFAULT_SKS = (2, 4, 8)
CASCADE_TG_LIMIT_BYTES = 32768
CASCADE_P1_PLANE_BASE = 0
CASCADE_PRIV_PLANE_BASE = 4
CASCADE_P1_CONC_MAX = 4
CASCADE_PRIV_ALLOWED_SKS = (0, 1, 2, 4)
CASCADE_PRIV_DEFAULT_SKS = (1, 2, 4)
CASCADE_P1_CONC_SKS = (0, 1, 2, 4)


@dataclass(frozen=True, slots=True)
class AttentionStrategy:
    mode: str
    q_macro: int
    sk_p1: int
    sk_priv: int
    skip_p1: bool
    r_part: float
    estimated_us: float
    candidate_costs_us: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class CascadeSpanSpec:
    """Effects relative to the single Slot-6 binding at byte offset zero."""
    p1: tuple[ByteSpan, ...]
    priv: tuple[ByteSpan, ...]
    merge: tuple[ByteSpan, ...]


@dataclass(frozen=True, slots=True)
class CascadeLaunchSpec:
    stage: str
    kernel_suffix: str
    grid: tuple[int, int, int]
    threads: int
    concurrent_group: int
    partial_spans: tuple[ByteSpan, ...]


def _ceildiv(n: int, d: int) -> int:
    return (n + d - 1) // d


def _require_pos_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def effective_prefix_span(prefix: int, pos_min: int, pos_max: int, *, sliding: bool, window: int) -> int:
    """Largest intersection of a causal key interval with [0, prefix).

    For committed prefixes the earliest root has the greatest overlap. If
    positions straddle the prefix, the maximum occurs at its last key.
    """
    if any(type(x) is not int or x < 0 for x in (prefix, pos_min, pos_max)) or pos_max < pos_min:
        raise ValueError("expected a nonnegative prefix and ordered positions")
    if not isinstance(sliding, bool):
        raise ValueError("sliding must be a boolean")
    if sliding:
        _require_pos_int(window, "window")
    end = min(pos_max + 1, max(pos_min + 1, prefix))
    start = max(0, end - window) if sliding else 0
    return max(0, min(prefix, end) - start)


def small_m_strategy(rows, prefix, suffix, cores, dram_bw_gbs=M5U_REALIZED_BW_GBS[2]):
    """Select a shared G=3 decode scan from the logical tile and target.

    Keep the measured split floors through 4096+256 keys (including a
    partially filled suffix). Scale longer scans by bytes per core. The
    16-way winners fill 1.6 waves on the 80-core profile.
    """
    _require_pos_int(cores, "cores")
    _require_pos_int(rows, "rows")
    if (any(type(n) is not int or n < 0 for n in (prefix, suffix))
            or not isfinite(dram_bw_gbs) or dram_bw_gbs <= 0):
        raise ValueError("invalid small-row context or bandwidth")
    if not prefix or rows not in (1, 2, 4, 8):
        return None
    winner = UnifiedGQAStrategy.for_rows(rows)
    keys = (prefix + suffix) * (cores / 80) * (M5U_REALIZED_BW_GBS[2] / dram_bw_gbs)
    # Scale by whole context windows so a little spare capacity in the
    # last window does not change the calibrated splits.
    windows = max(1, int(keys / 4352 + .5))
    sk = choose_unified_sk(4352 * windows, cores=cores, m_rows=rows,
                           min_waves=1.6, variant=winner.variant)
    return UnifiedGQAStrategy.for_rows(rows, sk=sk, use_external_parts=True)


def choose_attention_strategy(
    P_eff: int, S_min: int, S_max: int, Q_tiles: int, KV_heads: int, cores: int, *,
    group: int = 3, q_rows: int | None = None,
    q_macro_candidates: tuple[int, ...] = CASCADE_Q_MACROS,
    p1_sk_candidates: tuple[int, ...] = (1, 2, 4),
    priv_sk_candidates: tuple[int, ...] = CASCADE_PRIV_DEFAULT_SKS,
    kv_tile: int = 64, partial_words: int = CASCADE_PARTIAL_STRIDE, head_dim: int = 128,
    launch_us: float = 2.0, barrier_us: float = 2.1,
    partial_bw_gbs: float = 4000.0, kv_bw_gbs: float = 440.0,
    tile_compute_us: float = 4.05, bw_conc_cap: float = 1.0,
    prefix_tile_us: float = 3.6, stream_setup_us: float = 2.1,
    merge_base_us: float = 1.8, merge_split_us: float = 1.6,
) -> AttentionStrategy:
    """Price one stream grid and every legal pair of split grids in microseconds.

    Like sim.epoch_us, bound the sibling epoch by each grid's wave time,
    aggregate core work and shared memory demand. The single kernel never
    splits its stream grid. Times are estimates, not GPU timings.

    M5 Ultra S1D calibration (80 cores). The 32-query prefix reuses staged
    KV across both halves (289.3 us / 80 wave-tiles). The fastest private
    grid reads an extra 50.3 MB in ~114 us. The merge fit uses the B32
    intercept (~9 us including issue over four waves) and ~1.6 us per fold.
    The B32 vs B16 merge delta at four prefix splits is ~1.3 us over ~6
    planes of 0.8 MB extra each. This estimates effective cached plane
    bandwidth, not DRAM peak. Issue and barrier are separate timing inputs.
    Diagnostics are ordered cheapest first, with ties favoring fewer launches.
    """
    if any(type(x) is not int or x < 0 for x in (P_eff, S_min, S_max)) or S_min > S_max:
        raise ValueError("expected nonnegative prefix and ordered suffix lengths")
    for name, size in (("Q_tiles", Q_tiles), ("KV_heads", KV_heads), ("cores", cores),
                       ("group", group), ("kv_tile", kv_tile), ("partial_words", partial_words),
                       ("head_dim", head_dim)):
        _require_pos_int(size, name)
    if group > 4:
        raise ValueError("group must be in [1, 4]")
    timings = (launch_us, barrier_us, tile_compute_us, prefix_tile_us, stream_setup_us,
               merge_base_us, merge_split_us)
    if (any(not isfinite(x) or x <= 0 for x in (partial_bw_gbs, kv_bw_gbs, bw_conc_cap))
            or bw_conc_cap > 1 or any(not isfinite(x) or x < 0 for x in timings)):
        raise ValueError("invalid bandwidth, concurrency cap or timing")
    for options, legal in ((q_macro_candidates, CASCADE_Q_MACROS),
                           (p1_sk_candidates, CASCADE_P1_CONC_SKS[1:]),
                           (priv_sk_candidates, CASCADE_PRIV_DEFAULT_SKS)):
        if any(type(x) is not int or x not in legal for x in options):
            raise ValueError("unsupported cascade candidate")
    rows = Q_tiles * min(16 // group, 16) if q_rows is None else _require_pos_int(q_rows, "q_rows")
    stream_grid = KV_heads * Q_tiles
    pre_tiles = _ceildiv(P_eff, kv_tile) if P_eff > 0 else 0
    priv_tiles = _ceildiv(S_max, kv_tile) if S_max > 0 else 0
    single_tiles = _ceildiv(P_eff + S_max, kv_tile) if P_eff + S_max > 0 else 0
    kv_us = 2 * head_dim / (1000 * kv_bw_gbs)
    plane_us = partial_words * 4 * rows * group * KV_heads / (1000 * partial_bw_gbs)

    def compute(grid: int, t_cta: float) -> tuple[float, float]:
        return _ceildiv(grid, cores) * t_cta, grid * t_cta / cores

    def stream_compute(tiles: int, splits: int) -> tuple[float, float]:
        if not tiles:
            return 0.0, 0.0
        grid = stream_grid * splits
        # S1D private (long - short) / additional wave-tiles at 3.2, 6.4
        # and 12.8 groups/core gives ~4.05, 3.4 and 2.9 us. Amortize
        # exposed tile latency over queued groups up to the isolated rate.
        # The residual per wave is ~2.1 us for stream setup.
        tile_us = min(tile_compute_us, 2.4 + 6.4 * cores / grid)
        return compute(grid, stream_setup_us + tiles * tile_us / splits)

    # The longest stream determines wave time. Estimate ragged KV traffic
    # at the midpoint, with no private reads for an empty suffix.
    priv_dram = stream_grid * (S_min + S_max) / 2 * kv_us
    single_comp, _ = stream_compute(single_tiles, 1)
    single = launch_us + max(single_comp, stream_grid * P_eff * kv_us + priv_dram)
    candidates = [("single_pass", single, 0, 0, 1)]
    macros = dict.fromkeys(q_macro_candidates if P_eff else q_macro_candidates[:1])
    prefixes = dict.fromkeys(p1_sk_candidates if P_eff else (0,))
    # An empty private span still needs a writer for the empty plane.
    private = {s: stream_compute(priv_tiles, s) for s in priv_sk_candidates if s <= max(1, priv_tiles)}
    merge_us = merge_base_us * _ceildiv(stream_grid, cores)
    def prefix_compute(q: int, grid: int, splits: int) -> tuple[float, float]:
        if q == 32:
            # At saturating occupancy with both 16-query halves live, q32 reuses
            # staged KV at prefix_tile_us. Under-occupied or half-empty q32
            # CTAs expose unhidden 2-half barrier/staging latency vs q16.
            y_tiles = max(1, grid // (KV_heads * splits))
            live_halves = max(1.0, min(2.0, rows * group / (16.0 * y_tiles)))
            tile_us = prefix_tile_us * max(1.0, 2.0 * cores / grid) * (2.0 / live_halves)
        else:
            # Penalize grids leaving GPU cores idle (e.g. 64 CTAs on 80 cores).
            tile_us = tile_compute_us * max(1.0, cores / grid)
        # In a single wave the slowest split sets latency. Charge only
        # actual tiles to aggregate work, including a fractional last wave.
        latency, work = compute(grid, pre_tiles * tile_us / splits)
        if grid <= cores:
            latency = _ceildiv(pre_tiles, splits) * tile_us
        return latency, work

    for q in macros:
        pre_grid = KV_heads * _ceildiv(rows * group, q)
        pre_dram = pre_grid * P_eff * kv_us
        dram = max(pre_dram, priv_dram) + min(pre_dram, priv_dram) / bw_conc_cap
        if P_eff:
            v_comp_fused, _ = stream_compute(priv_tiles, 1)
            for p in CASCADE_ALLOWED_SKS:
                if p > pre_tiles or p > CASCADE_SK_MAX:
                    continue
                p_comp, _ = prefix_compute(q, pre_grid * p, p)
                p1_cost = max(p_comp, pre_dram) + plane_us * p
                # cascade_suffix completes accumulate64 before starting the
                # fold. A single wave cannot pipeline these across CTAs.
                scan = max(v_comp_fused, priv_dram)
                body = scan + merge_us if stream_grid <= cores else max(scan, merge_us)
                p2_cost = body + (plane_us + merge_split_us) * p
                fused_cost = p1_cost + p2_cost + 2 * launch_us + barrier_us
                candidates.append((f"cascade_fused_q{q}_p{p}", fused_cost, q, p, 0))
        for p in prefixes:
            if p > pre_tiles:
                continue
            p_comp, p_work = prefix_compute(q, pre_grid * p, p) if p else (0.0, 0.0)
            for s, (v_comp, v_work) in private.items():
                if p + s > CASCADE_SK_MAX:
                    continue
                comp = max(p_comp, v_comp, p_work + v_work)
                planes = p + s
                epoch = max(comp, dram) + plane_us * planes
                merge = merge_us + (plane_us + merge_split_us) * planes
                overhead = (2 + bool(p)) * launch_us + barrier_us
                cost = epoch + merge + overhead
                candidates.append((f"cascade_conc_q{q}_p{p}_s{s}", cost, q, p, s))
    candidates.sort(key=lambda item: item[1])
    best_name, cost, q, p, s = candidates[0]
    mode = best_name.split("_q", 1)[0] if q else "single_pass"
    return AttentionStrategy(
        mode, q, p, s, p == 0,
        partial_words * s / S_max if mode == "cascade_conc" and S_max > 0 else 0.0, cost,
        tuple((name, us) for name, us, *_ in candidates),
    )


def cascade_partial_elements(max_rows: int, n_heads: int, max_sk: int = CASCADE_SK_MAX) -> int:
    """Number of float32 elements in ``Arena.cascade_partial``."""
    _require_pos_int(max_rows, "max_rows")
    _require_pos_int(n_heads, "n_heads")
    _require_pos_int(max_sk, "max_sk")
    if max_sk > 32:
        raise ValueError("max_sk must be in [1, 32]")
    return max_sk * max_rows * n_heads * CASCADE_PARTIAL_STRIDE


def cascade_partial_bytes(max_rows: int, n_heads: int, max_sk: int = CASCADE_SK_MAX) -> int:
    """Byte footprint of ``Arena.cascade_partial`` at the tail of Slot 6."""
    return 4 * cascade_partial_elements(max_rows, n_heads, max_sk)


def cascade_plane_bytes(max_rows: int, n_heads: int) -> int:
    """Stride between planes at allocation RMAX, independent of live rows."""
    return cascade_partial_bytes(max_rows, n_heads, 1)


def validate_cascade_split(sk_p1: int, sk_priv: int) -> tuple[int, int]:
    """The legacy eight-plane prefix is legal only without a private writer."""
    if type(sk_priv) is not int or sk_priv not in CASCADE_PRIV_ALLOWED_SKS:
        raise ValueError("sk_priv must be 0, 1, 2 or 4")
    if type(sk_p1) is not int or sk_p1 not in (0, *CASCADE_ALLOWED_SKS):
        raise ValueError("unsupported sk_p1 split count")
    if (sk_priv and sk_p1 > CASCADE_P1_CONC_MAX) or sk_p1 + sk_priv > CASCADE_SK_MAX:
        raise ValueError("sk_p1 and sk_priv must fit disjoint cascade planes")
    return sk_p1, sk_priv


def _plane_spans(max_rows: int, n_heads: int, offset: int, first: int, count: int,
                 access: AccessMode) -> tuple[ByteSpan, ...]:
    stride = cascade_plane_bytes(max_rows, n_heads)
    # 16 rows * 130 floats * 4 bytes = 65 cache lines per head.
    if stride % 128:
        raise ValueError("cascade plane stride must be 128-byte aligned")
    if type(offset) is not int or offset < 0:
        raise ValueError("cascade_partial_offset must be a nonnegative integer")
    if access not in (AccessMode.WRITE, AccessMode.READ):
        raise ValueError("cascade partials require read or write access")
    lo = offset + first * stride
    return (ByteSpan(lo, lo + count * stride, access),) if count else ()


def cascade_p1_spans(max_rows: int, n_heads: int, sk_p1: int, *,
                     cascade_partial_offset: int = 0,
                     access: AccessMode = AccessMode.WRITE) -> tuple[ByteSpan, ...]:
    validate_cascade_split(sk_p1, 0)
    return _plane_spans(max_rows, n_heads, cascade_partial_offset, CASCADE_P1_PLANE_BASE, sk_p1, access)


def cascade_priv_spans(max_rows: int, n_heads: int, sk_priv: int, *,
                       cascade_partial_offset: int = 0,
                       access: AccessMode = AccessMode.WRITE) -> tuple[ByteSpan, ...]:
    validate_cascade_split(0, sk_priv)
    return _plane_spans(max_rows, n_heads, cascade_partial_offset, CASCADE_PRIV_PLANE_BASE, sk_priv, access)


def cascade_merge_spans(max_rows: int, n_heads: int, sk_p1: int, sk_priv: int, *,
                        cascade_partial_offset: int = 0) -> tuple[ByteSpan, ...]:
    validate_cascade_split(sk_p1, sk_priv)
    return (cascade_p1_spans(max_rows, n_heads, sk_p1, cascade_partial_offset=cascade_partial_offset,
                             access=AccessMode.READ)
            + cascade_priv_spans(max_rows, n_heads, sk_priv, cascade_partial_offset=cascade_partial_offset,
                                 access=AccessMode.READ))


def cascade_partial_spans(max_rows: int, n_heads: int, sk_p1: int, sk_priv: int, *,
                          cascade_partial_offset: int = 0) -> CascadeSpanSpec:
    validate_cascade_split(sk_p1, sk_priv)
    return CascadeSpanSpec(
        cascade_p1_spans(max_rows, n_heads, sk_p1, cascade_partial_offset=cascade_partial_offset),
        cascade_priv_spans(max_rows, n_heads, sk_priv, cascade_partial_offset=cascade_partial_offset),
        cascade_merge_spans(max_rows, n_heads, sk_p1, sk_priv, cascade_partial_offset=cascade_partial_offset),
    )


def cascade_arena_fields(
    c,
    max_rows: int | None = None,
    nax_cascade: bool = True,
    *,
    max_batch: int | None = None,
    max_sk: int = CASCADE_SK_MAX,
) -> tuple[tuple[str, str, int], ...]:
    """Return the Slot-6 ``Arena`` tail field tuple for cascade partials."""
    if not isinstance(nax_cascade, bool):
        raise ValueError("nax_cascade must be a boolean")
    if max_rows is None:
        if max_batch is None:
            raise ValueError("cascade_arena_fields requires max_rows or max_batch")
        _require_pos_int(max_batch, "max_batch")
        max_rows = max_batch * 4
    else:
        _require_pos_int(max_rows, "max_rows")
    if not nax_cascade:
        return ()
    if max_sk < CASCADE_SK_MAX:
        raise ValueError(f"max_sk must be >= CASCADE_SK_MAX ({CASCADE_SK_MAX}) to cover all cascade policies")
    return (("float", "cascade_partial", cascade_partial_elements(max_rows, c.n_heads, max_sk)),)


def cascade_policy(rows_cap: int, sliding: bool) -> tuple[int, int]:
    """Return live-M5U-settled ``(q_macro, sk)`` for ``(rows_cap, sliding)``.

    Within any fixed ``(rows_cap, sliding)`` tape, canonical Split-K bounds
    depend solely on ``(prefix, W, sliding, sk)``, guaranteeing 0-ULP
    cross-stream row invariance across arbitrary peer stream positions.
    """
    if rows_cap not in SPEC_BUCKETS or not isinstance(sliding, bool):
        raise ValueError("unsupported speculative row bucket or sliding flag")
    if rows_cap == 16:
        return (16, 8)
    if rows_cap == 32:
        return (32, 8)
    if rows_cap == 64:
        return (32, 4)
    # rows_cap == 128: live M5U falsifier proved SK=2 beats SK=4 on 3/3 sliding
    # cases (-0.15..-0.54 ms; 5.30x vs stock on staggered) while SK=4 wins global.
    return (32, 2) if sliding else (32, 4)


select_cascade_policy = cascade_policy


def spec_private_attn_row_tile(c) -> int:
    """Number of rows whose grouped queries fit one 16-query NAX tile."""
    if c.kv_heads <= 0 or c.n_heads % c.kv_heads:
        raise ValueError("private attention requires evenly grouped query heads")
    group = c.n_heads // c.kv_heads
    if not 1 <= group <= 4:
        raise ValueError("private attention requires 1 to 4 query heads per KV head")
    return min(16 // group, 16)


def cascade_private_attn_tiles(rows_cap: int, max_batch: int, r_tile: int) -> int:
    """Tight upper bound on stream-grouped Pass-2 tiles for any ``max_batch in 1..32``."""
    if (rows_cap not in SPEC_BUCKETS
            or isinstance(max_batch, bool) or not isinstance(max_batch, int)
            or not 1 <= max_batch <= 32
            or isinstance(r_tile, bool) or not isinstance(r_tile, int) or r_tile < 1):
        raise ValueError("unsupported speculative row bucket, batch or attention tile")
    return min(rows_cap, (rows_cap + (r_tile - 1) * min(rows_cap, max_batch)) // r_tile)


def cascade_tg_bytes(*, pass_num: int, q_macro: int = 16, group: int = 3) -> int:
    """Exact static threadgroup memory in bytes for Pass-1 and Pass-2 cascade kernels."""
    if pass_num not in (1, 2):
        raise ValueError("pass_num must be 1 or 2")
    if pass_num == 1:
        if q_macro == 16:
            # query[16*128](half) + kv_accum(16384) + prob[16*64](half) + scores[16*64](f32)
            # + band[80*16](bf16) + factor/peaks/masses[16](f32) + bad_by_group[4](uint)
            return 16 * 128 * 2 + 64 * 128 * 2 + 16 * 64 * 2 + 16 * 64 * 4 + 80 * 16 * 2 + (3 * 16 + 4) * 4
        if q_macro == 32:
            # query[32*128](half) + kv_accum(16384) + prob0[16*64](half) + scores_prob1(4096)
            # + factor/peaks/masses[32](f32) + bad_by_group[4](uint)
            return 32 * 128 * 2 + 64 * 128 * 2 + 16 * 64 * 2 + 16 * 64 * 4 + (3 * 32 + 4) * 4
        raise ValueError("q_macro must be 16 or 32")
    if isinstance(group, bool) or not isinstance(group, int) or not 1 <= group <= 4:
        raise ValueError("group must be in [1, 4]")
    r_tile = min(16 // group, 16)
    return cascade_tg_bytes(pass_num=1, q_macro=16) + (r_tile + 2) * 4


def cascade_attn_launches(
    c,
    rows_cap: int,
    max_batch: int,
    sliding: bool,
    *,
    policy_override: tuple[int, int] | None = None,
) -> tuple[tuple[str, tuple[int, int, int], int], ...]:
    """Return ``((kernel_suffix, grid_3d, threads), ...)`` for Pass 1 + Pass 2."""
    r_tile = spec_private_attn_row_tile(c)
    group = c.n_heads // c.kv_heads
    q_macro, sk = cascade_policy(rows_cap, sliding) if policy_override is None else policy_override
    if q_macro not in CASCADE_Q_MACROS or sk not in CASCADE_ALLOWED_SKS or sk > CASCADE_SK_MAX:
        raise ValueError("unsupported cascade (q_macro, sk) policy")
    p1_grid = (c.kv_heads, _ceildiv(rows_cap * group, q_macro), sk)
    p2_tiles = cascade_private_attn_tiles(rows_cap, max_batch, r_tile)
    p2_grid = (c.kv_heads, p2_tiles, 1)
    return (
        (f"nax_cascade_p1_q{q_macro}_sk{sk}", p1_grid, 128),
        (f"nax_cascade_p2_sk{sk}", p2_grid, 128),
    )


cascade_launch_specs = cascade_attn_launches


def cascade_kernel_tg_bytes(kernel_name: str, group: int = 3) -> int:
    """Static threadgroup storage for a launch suffix or complete Metal name."""
    name = kernel_name.removeprefix("ms_")
    prefix = re.fullmatch(r"nax_cascade_p1_q(16|32)_sk[1248]", name)
    if prefix:
        return cascade_tg_bytes(pass_num=1, q_macro=int(prefix[1]))
    stream_bytes = cascade_tg_bytes(pass_num=2, group=group)
    if re.fullmatch(r"nax_cascade_p2_merge_p[0124]_s[124]", name):
        return stream_bytes - cascade_tg_bytes(pass_num=1, q_macro=16)
    if re.fullmatch(r"nax_cascade_(single|priv_sk[124]|p2_sk[1248])", name):
        return stream_bytes
    raise ValueError(f"unknown cascade kernel {kernel_name!r}")


def cascade_split_launch_specs(
    c, rows_cap: int, max_batch: int, strategy: AttentionStrategy, *,
    max_rows: int, cascade_partial_offset: int = 0, require_aligned_128: bool = True,
) -> tuple[CascadeLaunchSpec, ...]:
    """Use the allocation's RMAX for every plane stride, even on small tapes."""
    _require_pos_int(rows_cap, "rows_cap")
    if _require_pos_int(max_batch, "max_batch") > 32:
        raise ValueError("max_batch must be at most 32")
    if type(max_rows) is not int or max_rows < rows_cap or max_rows % 16:
        raise ValueError("allocation max_rows must cover rows_cap and be a multiple of 16")
    if require_aligned_128 and cascade_partial_offset % 128:
        raise ValueError("cascade_partial_offset must be 128-byte aligned")
    r_tile = spec_private_attn_row_tile(c)
    # Same tight ragged bound as cascade_private_attn_tiles, also for large grids.
    tiles = (rows_cap + (r_tile - 1) * min(max_batch, rows_cap)) // r_tile
    kv = c.kv_heads
    grid = (kv, tiles, 1)
    p, s = validate_cascade_split(strategy.sk_p1, strategy.sk_priv)
    q = strategy.q_macro
    if strategy.skip_p1 != (p == 0):
        raise ValueError("skip_p1 must agree with sk_p1")
    if strategy.mode == "single_pass":
        if (q, p, s) != (0, 0, 1):
            raise ValueError("invalid single_pass strategy")
        return (CascadeLaunchSpec("single", "nax_cascade_single", grid, 128, 0, ()),)
    if strategy.mode == "cascade_fused":
        if q not in CASCADE_Q_MACROS or not p or s != 0:
            raise ValueError("invalid cascade_fused strategy")
        spans = cascade_partial_spans(max_rows, c.n_heads, p, 0, cascade_partial_offset=cascade_partial_offset)
        y = _ceildiv(rows_cap * (c.n_heads // kv), q)
        return (
            CascadeLaunchSpec("p1", f"nax_cascade_p1_q{q}_sk{p}", (kv, y, p), 128, 0, spans.p1),
            CascadeLaunchSpec("p2", f"nax_cascade_p2_sk{p}", grid, 128, 1, spans.merge),
        )
    if strategy.mode != "cascade_conc" or q not in CASCADE_Q_MACROS or not s:
        raise ValueError("invalid cascade_conc strategy")
    spans = cascade_partial_spans(max_rows, c.n_heads, p, s, cascade_partial_offset=cascade_partial_offset)
    launches = []
    if p:
        y = _ceildiv(rows_cap * (c.n_heads // kv), q)
        launches.append(CascadeLaunchSpec("p1", f"nax_cascade_p1_q{q}_sk{p}", (kv, y, p), 128, 0, spans.p1))
    launches.append(CascadeLaunchSpec("priv", f"nax_cascade_priv_sk{s}", (kv, tiles, s), 128, 0, spans.priv))
    launches.append(CascadeLaunchSpec("merge", f"nax_cascade_p2_merge_p{p}_s{s}", grid, 128, 1, spans.merge))
    return tuple(launches)


def chunk_stream_tile(tile: str) -> str:
    """Single-stream tile body shared by private and cascade attention."""
    return f"""
    uint start = tile_idx * {tile};
    if (start >= ctl.live) return false;
    s = 0u;
    n = min({tile}, ctl.live - start);
    if (tid < n) tile_rows[tid] = start + tid;
    FENCE;
    return true;
"""


# The rows are contiguous. Scan the union of their windows, with both
# endpoints masked per query by accumulate64. This includes speculative KV.
CHUNK_STREAM_SPAN = r"""
    uint min_last = ctl.rows[tile_rows[0]].pos;
    uint max_last = min_last + n - 1u;
    return {uint2(first_key(min_last, sliding), max_last + 1u), min_last, max_last};
"""

_TREE_EDGES = r"""
        uint start = first_key(pos, z.sliding), left = max(start, ctl.prefix);
        if (left < span.x) edge(PASS, proj, row, head, lane, left, span.x, p);
        edge(PASS, proj, row, head, lane, max(start, span.y), pos + 1u, p);"""


def _cascade_helpers(chunk_prefill: bool) -> str:
    pos = "" if chunk_prefill else ", pos = ctl.rows[row].pos"
    return r"""
constant constexpr uint CASCADE_R_TILE = (16u / G) < 16u ? (16u / G) : 16u;
constant constexpr float CASCADE_NEG_MAX = -FLT_MAX;
static_assert(G >= 1u && G <= 4u && CASCADE_R_TILE >= 4u && CASCADE_R_TILE * G <= 16u);

union CascadeQ16KvAccum {
    half kv[64 * 128];
    float accum[16 * 128];
};
union CascadeQ32KvAccum {
    half kv[64 * 128];
    float accum[32 * 128];
};
union CascadeQ32ScoresProb {
    float scores[16 * 64];
    half prob1[16 * 64];
};
static_assert(sizeof(CascadeQ16KvAccum) == 16384u);
static_assert(sizeof(CascadeQ32KvAccum) == 16384u);
static_assert(sizeof(CascadeQ32ScoresProb) == 4096u);

inline ulong cascade_offset(uint part_idx, uint row, uint head) {
    return ((ulong(part_idx) * RMAX + row) * H + head) * 130ul;
}

// Mass-guarded online LSE monoid with a finite sentinel under fast math.
// Empty partitions carry (0.f, -FLT_MAX, 0.f); NaN propagates via bitwise checks.
inline void cascade_merge(thread Partial &p, float4 num, float peak, float mass) {
    if (is_nan_b(mass) || is_nan_b(peak)) {
        p.num = float4(NAN);
        p.peak = NAN;
        p.mass = NAN;
        return;
    }
    if (!(mass > 0.f)) return;
    if (!(p.mass > 0.f) && !is_nan_b(p.mass) && !is_nan_b(p.peak)) {
        p.num = num;
        p.peak = peak;
        p.mass = mass;
        return;
    }
    float next = fmax_nan(p.peak, peak);
    float keep = exp(p.peak - next), add = exp(peak - next);
    p.num = p.num * keep + num * add;
    p.mass = p.mass * keep + mass * add;
    p.peak = next;
}

// Dedicated shared-prefix K/V stager: zero private-cache branch or dead index math.
template<uint Plane>
inline bool stage64_prefix(constant Visit &z, device const uint *prefix,
                           threadgroup half *kv, uint head, uint base, uint nc, uint tid) {
    bool bad = false;
    constexpr uint Words = 4;
    uint len = z.sliding ? W : CAP;
    uint visits = z.sliding ? NS : NG;
    #pragma unroll
    for (uint j = 0; j < 16 / Words; j++) {
        uint word = (j * 128 + tid) * Words, c = word / 32;
        uint4 bits = 0;
        if (c < nc) {
            uint off = z.sliding ? ((base + c) % W) : (base + c);
            ulong idx = kv_index(0u, z.local, Plane, head, off, len, visits) + (word & 31u);
            bits = *reinterpret_cast<device const uint4*>(prefix + idx);
        }
        #pragma unroll
        for (uint k = 0; k < Words; k++) {
            half4 v = exact_half(bits[k]);
            if constexpr (Plane == 1)
                bad |= any((as_type<ushort4>(v) & ushort4(0x7c00)) == ushort4(0x7c00));
            *reinterpret_cast<threadgroup half4*>(kv + (word + k) * 4) = v;
        }
    }
    return bad;
}

inline bool cascade_decode_stream_tile(device SpecCtrl &ctl, uint tile_idx, uint tid,
                                       threadgroup uint *tile_rows, threadgroup uint *tg_meta,
                                       thread uint &s, thread uint &n) {""" + (
        chunk_stream_tile("CASCADE_R_TILE") if chunk_prefill else r"""
    LANES;
    if (warp == 0) {
        uint c = lane < ctl.n_streams ? ctl.stream_count[lane] : 0u;
        uint nt = (c + CASCADE_R_TILE - 1u) / CASCADE_R_TILE;
        uint off = simd_prefix_exclusive_sum(nt), total = simd_sum(nt);
        bool mine = tile_idx >= off && tile_idx < off + nt;
        uint owner = simd_max(mine ? lane : 0u);
        if (tile_idx < total) {
            uint count = simd_shuffle(c, ushort(owner));
            uint tiles = simd_shuffle(nt, ushort(owner));
            uint k = tile_idx - simd_shuffle(off, ushort(owner));
            uint q = count / tiles, rem = count % tiles, start = k * q + min(k, rem);
            n = q + uint(k < rem);
            if (lane < n) tile_rows[lane] = uint(ctl.stream_rows[owner][start + lane]);
            if (!lane) { tg_meta[0] = owner; tg_meta[1] = n; }
        } else if (!lane) { tg_meta[0] = 0; tg_meta[1] = 0; }
    }
    FENCE;
    n = tg_meta[1];
    if (!n) return false;
    s = tg_meta[0];
    return true;
""") + r"""}

struct CascadeSpan { uint2 keys; uint min_last, max_last; };
inline CascadeSpan cascade_stream_span(device SpecCtrl &ctl, bool sliding,
                                       threadgroup uint *tile_rows, uint s, uint n) {""" + (
        CHUNK_STREAM_SPAN if chunk_prefill else r"""
    uint lo = 0, hi = ctl.stream_base_pos[s], min_last = CTX, max_last = 0;
    for (uint j = 0; j < n; j++) {
        uint pos = ctl.rows[tile_rows[j]].pos;
        lo = max(lo, first_key(pos, sliding));
        min_last = min(min_last, pos);
        max_last = max(max_last, pos);
    }
    return {uint2(lo, max(lo, hi)), min_last, max_last};
""") + (r"""}

// Pass 1 owns every prefix key. Split the remaining committed and
// speculative keys together so each key belongs to exactly one plane.
inline uint2 cascade_private_span(device SpecCtrl &ctl, CascadeSpan range, uint s) {
    return uint2(max(ctl.prefix, range.keys.x), range.keys.y);
""" if chunk_prefill else r"""}

// A serial commit must not move the speculative tail into a half-probability
// tile or repartition all preceding split-K tiles. For one stream, group
// committed keys in complete 16-key blocks (one SpecRow ancestor array).
// The two short edges and all speculative keys use the same scalar fold.
inline uint2 cascade_private_span(device SpecCtrl &ctl, CascadeSpan range, uint s) {
    uint base = ctl.stream_base_pos[s], lo = min(base, max(ctl.prefix, range.keys.x));
    // Compile-time capacity keeps a row independent of other live slots.
    if constexpr (SPEC_STREAM_CAP > 1u) return uint2(lo, base);
    lo = min(base, ctl.prefix + ((lo - ctl.prefix + 15u) & ~15u));
    uint hi = base - ((base - ctl.prefix) & 15u);
    return uint2(lo, max(lo, hi));
""") + r"""}

template<uint SK>
inline void cascade_prefix16(INPUTS, device const bfloat *proj, uint3 g, uint tid,
                             threadgroup half *query, threadgroup CascadeQ16KvAccum &kv_accum,
                             threadgroup float *scores, threadgroup half *prob,
                             threadgroup bfloat *band, threadgroup float *factor,
                             threadgroup float *peaks, threadgroup float *masses,
                             threadgroup uint *bad_by_group) {
    LANES;
    uint first = g.y * 16u;
    if (first >= ctl.live * G) return;
    uint active_q = min(16u, ctl.live * G - first);
    uint hi = ctl.prefix;
    // Canonical lower bound depends solely on (prefix, W, sliding) for 0-ULP peer invariance.
    uint canon_lo = (z.sliding && hi + 1u > W) ? (hi + 1u - W) : 0u;
    uint tile_min_lo = hi, min_last = CTX, max_last = 0;
    for (uint r = first / G; r <= (first + active_q - 1u) / G; r++) {
        uint pos = ctl.rows[r].pos;
        tile_min_lo = min(tile_min_lo, first_key(pos, z.sliding));
        min_last = min(min_last, pos);
        max_last = max(max_last, pos);
    }
    uint tiles = (hi - canon_lo + 63u) / 64u;
    uint begin = tiles * g.z / SK, end = tiles * (g.z + 1u) / SK;
    uint m = tid / 8, part = tid % 8, qi = first + m;
    bool live = m < active_q;
    uint r = live ? qi / G : 0u, h = g.x * G + qi % G, last = 0, q_lo = 0;
    float rel[16] = {};
    if (live) {
        last = ctl.rows[r].pos;
        q_lo = first_key(last, z.sliding);
        for (uint d = 0; d < 16; d++) rel[d] = float(a.proj[r * P + A + h * 16 + d]);
    }
    for (uint j = part; j < 128; j += 8)
        query[m * 128 + j] = live ? half(float(a.proj[r * P + h * 128 + j])) : half(0);
    float peak = CASCADE_NEG_MAX, mass = 0.f;
    constexpr auto score_desc = matmul2d_descriptor(16, 64, 128, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 64, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroups<4>> dots;
    matmul2d<pv_desc, execution_simdgroups<4>> update;
    auto qt = tensor(query, dextents<int, 2>{128, 16}, array<int, 2>{1, 128});
    auto kt = tensor(kv_accum.kv, dextents<int, 2>{128, 64}, array<int, 2>{1, 128});
    auto st = tensor(scores, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
    auto pt = tensor(prob, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
    auto vt = tensor(kv_accum.kv, dextents<int, 2>{128, 64}, array<int, 2>{1, 128});
    auto acc = update.template get_destination_cooperative_tensor<decltype(pt), decltype(vt), float>();
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < acc.get_capacity(); j++) if (acc.is_valid_element(j)) acc[j] = 0.f;
    for (uint tile = begin; tile < end; tile++) {
        uint base = canon_lo + tile * 64u, nc = min(hi - base, 64u);
        if (base + nc <= tile_min_lo) continue;
        uint min_lag = min_last - (base + nc - 1u);
        bool bias_active = min_lag < z.extent;
        bool staged = bias_active && (max_last - min_last <= 16u);
        if (staged) {
            uint count = min(z.extent - min_lag, nc + max_last - min_last) * 16u;
            for (uint j = tid; j < count; j += 128u) band[j] = proj[min_lag * 16u + j];
        }
        stage64_prefix<0>(z, prefix, kv_accum.kv, g.x, base, nc, tid);
        FENCE;
        dots.run(qt, kt, st);
        FENCE;
        bool bad = stage64_prefix<1>(z, prefix, kv_accum.kv, g.x, base, nc, tid);
        bool vote = simd_any(bad);
        if (!lane) bad_by_group[warp] = uint(vote);
        float logits[8];
        bool valid_col[8];
        float tile_peak = CASCADE_NEG_MAX;
        uint any_valid = 0u;
        for (uint j = 0; j < 8; j++) {
            uint c = j * 8 + part, t = base + c;
            bool ok = live && c < nc && t >= q_lo;
            valid_col[j] = ok;
            float score = CASCADE_NEG_MAX;
            if (ok) {
                uint lag = last - t;
                float bias = 0.f;
                if (bias_active && lag < z.extent) {
                    if (staged) {
                        #pragma unroll
                        for (uint d = 0; d < 16; d++) bias += rel[d] * float(band[(lag - min_lag) * 16 + d]);
                    } else {
                        #pragma unroll
                        for (uint d = 0; d < 16; d++) bias += rel[d] * float(proj[lag * 16 + d]);
                    }
                    bias = float(bfloat(bias));
                }
                score = scores[m * 64 + c] * (rsqrt(128.f) / 16.f) + bias;
                tile_peak = any_valid ? fmax_nan(tile_peak, score) : score;
                any_valid = 1u;
            }
            logits[j] = score;
        }
        #pragma unroll
        for (ushort delta = 1; delta < 8; delta <<= 1) {
            uint peer_valid = simd_shuffle_xor(any_valid, delta);
            float peer_peak = simd_shuffle_xor(tile_peak, delta);
            if (peer_valid) {
                tile_peak = any_valid ? fmax_nan(tile_peak, peer_peak) : peer_peak;
                any_valid = 1u;
            }
        }
        float alpha = 1.f;
        if (any_valid) {
            float next;
            if (mass > 0.f || is_nan_b(mass) || is_nan_b(peak)) {
                next = fmax_nan(peak, tile_peak);
                alpha = exp2((peak - next) * 1.4426950408889634f);
            } else {
                next = tile_peak;
                alpha = 0.f;
            }
            peak = next;
            float subtotal = 0.f;
            for (uint j = 0; j < 8; j++) {
                float w = valid_col[j] ? exp2((logits[j] - peak) * 1.4426950408889634f) : 0.f;
                subtotal += w;
                prob[m * 64 + j * 8 + part] = half(w);
            }
            subtotal += simd_shuffle_xor(subtotal, ushort(1));
            subtotal += simd_shuffle_xor(subtotal, ushort(2));
            subtotal += simd_shuffle_xor(subtotal, ushort(4));
            mass = mass * alpha + subtotal;
        } else {
            for (uint j = 0; j < 8; j++) prob[m * 64 + j * 8 + part] = half(0);
        }
        if (!part) factor[m] = alpha;
        FENCE;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < acc.get_capacity(); j++) if (acc.is_valid_element(j))
            acc[j] *= factor[acc.get_multidimensional_index(j)[1]];
        if (bad_by_group[0] | bad_by_group[1] | bad_by_group[2] | bad_by_group[3]) {
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < acc.get_capacity(); j++) if (acc.is_valid_element(j)) {
                auto idx = acc.get_multidimensional_index(j);
                float u = 0.f;
                for (uint c = 0; c < nc; c++) {
                    float w = float(prob[idx[1] * 64 + c]);
                    if (w != 0.f) u += w * float(kv_accum.kv[c * 128 + idx[0]]);
                }
                acc[j] += u;
            }
        } else update.run(pt, vt, acc);
        FENCE;
    }
    if (!part) { peaks[m] = peak; masses[m] = mass; }
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < acc.get_capacity(); j++) if (acc.is_valid_element(j)) {
        auto idx = acc.get_multidimensional_index(j);
        kv_accum.accum[idx[1] * 128 + idx[0]] = acc[j];
    }
    FENCE;
    for (uint i = warp; i < active_q; i += 4) {
        uint index = first + i;
        ulong off = cascade_offset(g.z, index / G, g.x * G + index % G);
        for (uint j = 0; j < 4; j++) a.cascade_partial[off + lane * 4 + j] = kv_accum.accum[i * 128 + lane * 4 + j];
        if (!lane) {
            a.cascade_partial[off + 128] = peaks[i];
            a.cascade_partial[off + 129] = masses[i];
        }
    }
}

template<uint SK>
inline void cascade_prefix32(INPUTS, device const bfloat *proj, uint3 g, uint tid,
                             threadgroup half *query, threadgroup CascadeQ32KvAccum &kv_accum,
                             threadgroup CascadeQ32ScoresProb &scores_prob1,
                             threadgroup half *prob0, threadgroup float *factor,
                             threadgroup float *peaks, threadgroup float *masses,
                             threadgroup uint *bad_by_group) {
    LANES;
    uint first = g.y * 32u;
    if (first >= ctl.live * G) return;
    uint active_q = min(32u, ctl.live * G - first);
    uint hi = ctl.prefix;
    uint canon_lo = (z.sliding && hi + 1u > W) ? (hi + 1u - W) : 0u;
    uint tile_min_lo = hi, min_last = CTX;
    for (uint r = first / G; r <= (first + active_q - 1u) / G; r++) {
        uint pos = ctl.rows[r].pos;
        tile_min_lo = min(tile_min_lo, first_key(pos, z.sliding));
        min_last = min(min_last, pos);
    }
    uint tiles = (hi - canon_lo + 63u) / 64u;
    uint begin = tiles * g.z / SK, end = tiles * (g.z + 1u) / SK;
    uint m = tid / 8, part = tid % 8;
    uint qi0 = first + m, qi1 = qi0 + 16u;
    bool live0 = m < active_q, live1 = (m + 16u) < active_q;
    uint r0 = live0 ? qi0 / G : 0u, h0 = g.x * G + qi0 % G, last0 = 0, q_lo0 = 0;
    uint r1 = live1 ? qi1 / G : 0u, h1 = g.x * G + qi1 % G, last1 = 0, q_lo1 = 0;
    float rel0[16] = {}, rel1[16] = {};
    if (live0) {
        last0 = ctl.rows[r0].pos; q_lo0 = first_key(last0, z.sliding);
        for (uint d = 0; d < 16; d++) rel0[d] = float(a.proj[r0 * P + A + h0 * 16 + d]);
    }
    if (live1) {
        last1 = ctl.rows[r1].pos; q_lo1 = first_key(last1, z.sliding);
        for (uint d = 0; d < 16; d++) rel1[d] = float(a.proj[r1 * P + A + h1 * 16 + d]);
    }
    for (uint j = part; j < 128; j += 8) {
        query[m * 128 + j] = live0 ? half(float(a.proj[r0 * P + h0 * 128 + j])) : half(0);
        query[(m + 16) * 128 + j] = live1 ? half(float(a.proj[r1 * P + h1 * 128 + j])) : half(0);
    }
    float peak0 = CASCADE_NEG_MAX, mass0 = 0.f, peak1 = CASCADE_NEG_MAX, mass1 = 0.f;
    constexpr auto score_desc = matmul2d_descriptor(16, 64, 128, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(16, 128, 64, false, false, false,
                                                 matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_desc, execution_simdgroups<4>> dots;
    matmul2d<pv_desc, execution_simdgroups<4>> update;
    auto qt0 = tensor(query, dextents<int, 2>{128, 16}, array<int, 2>{1, 128});
    auto qt1 = tensor(query + 16 * 128, dextents<int, 2>{128, 16}, array<int, 2>{1, 128});
    auto kt = tensor(kv_accum.kv, dextents<int, 2>{128, 64}, array<int, 2>{1, 128});
    auto st = tensor(scores_prob1.scores, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
    auto pt0 = tensor(prob0, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
    auto pt1 = tensor(scores_prob1.prob1, dextents<int, 2>{64, 16}, array<int, 2>{1, 64});
    auto vt = tensor(kv_accum.kv, dextents<int, 2>{128, 64}, array<int, 2>{1, 128});
    auto acc0 = update.template get_destination_cooperative_tensor<decltype(pt0), decltype(vt), float>();
    auto acc1 = update.template get_destination_cooperative_tensor<decltype(pt1), decltype(vt), float>();
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < acc0.get_capacity(); j++) if (acc0.is_valid_element(j)) { acc0[j] = 0.f; acc1[j] = 0.f; }
    for (uint tile = begin; tile < end; tile++) {
        uint base = canon_lo + tile * 64u, nc = min(hi - base, 64u);
        if (base + nc <= tile_min_lo) continue;
        bool bias_active = (min_last - (base + nc - 1u)) < z.extent;
        stage64_prefix<0>(z, prefix, kv_accum.kv, g.x, base, nc, tid);
        FENCE;
        dots.run(qt0, kt, st);
        FENCE;
        {
            float logits[8];
            bool valid_col[8];
            float tile_peak = CASCADE_NEG_MAX;
            uint any_valid = 0u;
            for (uint j = 0; j < 8; j++) {
                uint c = j * 8 + part, t = base + c;
                bool ok = live0 && c < nc && t >= q_lo0;
                valid_col[j] = ok;
                float score = CASCADE_NEG_MAX;
                if (ok) {
                    uint lag = last0 - t;
                    float bias = 0.f;
                    if (bias_active && lag < z.extent) {
                        #pragma unroll
                        for (uint d = 0; d < 16; d++) bias += rel0[d] * float(proj[lag * 16 + d]);
                        bias = float(bfloat(bias));
                    }
                    score = scores_prob1.scores[m * 64 + c] * (rsqrt(128.f) / 16.f) + bias;
                    tile_peak = any_valid ? fmax_nan(tile_peak, score) : score;
                    any_valid = 1u;
                }
                logits[j] = score;
            }
            #pragma unroll
            for (ushort delta = 1; delta < 8; delta <<= 1) {
                uint peer_valid = simd_shuffle_xor(any_valid, delta);
                float peer_peak = simd_shuffle_xor(tile_peak, delta);
                if (peer_valid) {
                    tile_peak = any_valid ? fmax_nan(tile_peak, peer_peak) : peer_peak;
                    any_valid = 1u;
                }
            }
            float alpha = 1.f;
            if (any_valid) {
                float next;
                if (mass0 > 0.f || is_nan_b(mass0) || is_nan_b(peak0)) {
                    next = fmax_nan(peak0, tile_peak);
                    alpha = exp2((peak0 - next) * 1.4426950408889634f);
                } else {
                    next = tile_peak;
                    alpha = 0.f;
                }
                peak0 = next;
                float subtotal = 0.f;
                for (uint j = 0; j < 8; j++) {
                    float w = valid_col[j] ? exp2((logits[j] - peak0) * 1.4426950408889634f) : 0.f;
                    subtotal += w;
                    prob0[m * 64 + j * 8 + part] = half(w);
                }
                subtotal += simd_shuffle_xor(subtotal, ushort(1));
                subtotal += simd_shuffle_xor(subtotal, ushort(2));
                subtotal += simd_shuffle_xor(subtotal, ushort(4));
                mass0 = mass0 * alpha + subtotal;
            } else {
                for (uint j = 0; j < 8; j++) prob0[m * 64 + j * 8 + part] = half(0);
            }
            if (!part) factor[m] = alpha;
        }
        FENCE;
        dots.run(qt1, kt, st);
        FENCE;
        bool bad = stage64_prefix<1>(z, prefix, kv_accum.kv, g.x, base, nc, tid);
        bool vote = simd_any(bad);
        if (!lane) bad_by_group[warp] = uint(vote);
        {
            float logits[8];
            bool valid_col[8];
            float tile_peak = CASCADE_NEG_MAX;
            uint any_valid = 0u;
            for (uint j = 0; j < 8; j++) {
                uint c = j * 8 + part, t = base + c;
                bool ok = live1 && c < nc && t >= q_lo1;
                valid_col[j] = ok;
                float score = CASCADE_NEG_MAX;
                if (ok) {
                    uint lag = last1 - t;
                    float bias = 0.f;
                    if (bias_active && lag < z.extent) {
                        #pragma unroll
                        for (uint d = 0; d < 16; d++) bias += rel1[d] * float(proj[lag * 16 + d]);
                        bias = float(bfloat(bias));
                    }
                    score = scores_prob1.scores[m * 64 + c] * (rsqrt(128.f) / 16.f) + bias;
                    tile_peak = any_valid ? fmax_nan(tile_peak, score) : score;
                    any_valid = 1u;
                }
                logits[j] = score;
            }
            #pragma unroll
            for (ushort delta = 1; delta < 8; delta <<= 1) {
                uint peer_valid = simd_shuffle_xor(any_valid, delta);
                float peer_peak = simd_shuffle_xor(tile_peak, delta);
                if (peer_valid) {
                    tile_peak = any_valid ? fmax_nan(tile_peak, peer_peak) : peer_peak;
                    any_valid = 1u;
                }
            }
            float alpha = 1.f;
            if (any_valid) {
                float next;
                if (mass1 > 0.f || is_nan_b(mass1) || is_nan_b(peak1)) {
                    next = fmax_nan(peak1, tile_peak);
                    alpha = exp2((peak1 - next) * 1.4426950408889634f);
                } else {
                    next = tile_peak;
                    alpha = 0.f;
                }
                peak1 = next;
            }
            if (!part) factor[m + 16] = alpha;
            // Load-bearing barrier: retire all cross-warp reads of scores before writing prob1.
            FENCE;
            if (any_valid) {
                float subtotal = 0.f;
                for (uint j = 0; j < 8; j++) {
                    float w = valid_col[j] ? exp2((logits[j] - peak1) * 1.4426950408889634f) : 0.f;
                    subtotal += w;
                    scores_prob1.prob1[m * 64 + j * 8 + part] = half(w);
                }
                subtotal += simd_shuffle_xor(subtotal, ushort(1));
                subtotal += simd_shuffle_xor(subtotal, ushort(2));
                subtotal += simd_shuffle_xor(subtotal, ushort(4));
                mass1 = mass1 * alpha + subtotal;
            } else {
                for (uint j = 0; j < 8; j++) scores_prob1.prob1[m * 64 + j * 8 + part] = half(0);
            }
        }
        FENCE;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < acc0.get_capacity(); j++) if (acc0.is_valid_element(j)) {
            uint row = acc0.get_multidimensional_index(j)[1];
            acc0[j] *= factor[row];
            acc1[j] *= factor[row + 16];
        }
        if (bad_by_group[0] | bad_by_group[1] | bad_by_group[2] | bad_by_group[3]) {
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < acc0.get_capacity(); j++) if (acc0.is_valid_element(j)) {
                auto idx = acc0.get_multidimensional_index(j);
                float u0 = 0.f, u1 = 0.f;
                for (uint c = 0; c < nc; c++) {
                    float v = float(kv_accum.kv[c * 128 + idx[0]]);
                    float w0 = float(prob0[idx[1] * 64 + c]);
                    float w1 = float(scores_prob1.prob1[idx[1] * 64 + c]);
                    if (w0 != 0.f) u0 += w0 * v;
                    if (w1 != 0.f) u1 += w1 * v;
                }
                acc0[j] += u0; acc1[j] += u1;
            }
        } else {
            update.run(pt0, vt, acc0);
            update.run(pt1, vt, acc1);
        }
        FENCE;
    }
    if (!part) { peaks[m] = peak0; masses[m] = mass0; peaks[m + 16] = peak1; masses[m + 16] = mass1; }
    #pragma clang loop unroll(full)
    for (ushort j = 0; j < acc0.get_capacity(); j++) if (acc0.is_valid_element(j)) {
        auto idx = acc0.get_multidimensional_index(j);
        uint off = idx[1] * 128 + idx[0];
        kv_accum.accum[off] = acc0[j];
        kv_accum.accum[16 * 128 + off] = acc1[j];
    }
    FENCE;
    for (uint i = warp; i < active_q; i += 4) {
        uint index = first + i;
        ulong off = cascade_offset(g.z, index / G, g.x * G + index % G);
        for (uint j = 0; j < 4; j++) a.cascade_partial[off + lane * 4 + j] = kv_accum.accum[i * 128 + lane * 4 + j];
        if (!lane) {
            a.cascade_partial[off + 128] = peaks[i];
            a.cascade_partial[off + 129] = masses[i];
        }
    }
}

template<uint SK>
inline void cascade_suffix(INPUTS, device const bfloat *proj, uint3 g, uint tid,
                           threadgroup uint *tile_rows, threadgroup uint *tg_meta,
                           threadgroup half *query, threadgroup CascadeQ16KvAccum &kv_accum,
                           threadgroup float *scores, threadgroup half *prob,
                           threadgroup bfloat *band, threadgroup float *factor,
                           threadgroup float *peaks, threadgroup float *masses,
                           threadgroup uint *bad_by_group) {
    LANES;
    uint s = 0, n = 0;
    if (!cascade_decode_stream_tile(ctl, g.y, tid, tile_rows, tg_meta, s, n)) return;
    CascadeSpan range = cascade_stream_span(ctl, z.sliding, tile_rows, s, n);
    uint2 span = cascade_private_span(ctl, range, s);
    if (span.x < span.y) {
        // Nonempty private span: every live row attends to >= 1 valid key (finite peak, mass > 0).
        uint m = tid / 8, r = m < n * G ? tile_rows[m / G] : 0u;
        accumulate64(PASS, proj, g, tid, s, span, range.min_last, range.max_last, n * G, r, false,
                     query, kv_accum.kv, scores, prob, band, factor, peaks, masses, bad_by_group);
    }
    for (uint i = warp; i < n * G; i += 4) {
        uint row = tile_rows[i / G], head = g.x * G + i % G""" + pos + r""";
        Partial p = sink(a, row, head);
        for (uint sp = 0; sp < SK; sp++) {
            ulong off = cascade_offset(sp, row, head);
            float4 num;
            for (uint j = 0; j < 4; j++) num[j] = a.cascade_partial[off + lane * 4 + j];
            cascade_merge(p, num, a.cascade_partial[off + 128], a.cascade_partial[off + 129]);
        }
        if (span.x < span.y) {
            float4 num = *reinterpret_cast<threadgroup float4*>(kv_accum.accum + i * 128 + lane * 4);
            cascade_merge(p, num, peaks[i], masses[i]);
        }""" + ("" if chunk_prefill else _TREE_EDGES) + r"""
        finish_attention(a, row, head, lane, p);
    }
}
"""


def _split_helpers(chunk_prefill: bool) -> str:
    pos = "" if chunk_prefill else ", pos = ctl.rows[row].pos"
    return f"constant constexpr uint CASCADE_PRIV_PLANE_BASE = {CASCADE_PRIV_PLANE_BASE}u;\n" + r"""
template<uint SK_PRIV>
inline void cascade_priv_suffix(INPUTS, device const bfloat *proj, uint3 g, uint tid,
                                threadgroup uint *tile_rows, threadgroup uint *tg_meta, NAX_STORAGE) {
    LANES;
    uint s = 0, n = 0;
    if (!cascade_decode_stream_tile(ctl, g.y, tid, tile_rows, tg_meta, s, n)) return;
    CascadeSpan range = cascade_stream_span(ctl, z.sliding, tile_rows, s, n);
    uint2 keys = cascade_private_span(ctl, range, s);
    uint lo = keys.x, hi = keys.y;
    uint tiles = (hi - lo + 63u) / 64u;
    uint2 span = uint2(min(hi, lo + 64u * (tiles * g.z / SK_PRIV)),
                       min(hi, lo + 64u * (tiles * (g.z + 1u) / SK_PRIV)));
    bool active = span.x < span.y;
    if (active) {
        uint m = tid / 8, r = m < n * G ? tile_rows[m / G] : 0u;
        accumulate64(PASS, proj, g, tid, s, span, range.min_last, range.max_last, n * G, r, false, NAX_ARGS);
    }
    auto accum = reinterpret_cast<threadgroup float*>(kv);
    for (uint i = warp; i < n * G; i += 4) {
        ulong off = cascade_offset(CASCADE_PRIV_PLANE_BASE + g.z, tile_rows[i / G], g.x * G + i % G);
        for (uint j = 0; j < 4; j++)
            a.cascade_partial[off + lane * 4 + j] = active ? accum[i * 128 + lane * 4 + j] : 0.f;
        if (!lane) {
            a.cascade_partial[off + 128] = active ? peaks[i] : CASCADE_NEG_MAX;
            a.cascade_partial[off + 129] = active ? masses[i] : 0.f;
        }
    }
}

inline void cascade_merge_plane(device const Arena &a, uint plane, uint row, uint head,
                                uint lane, thread Partial &p) {
    ulong off = cascade_offset(plane, row, head);
    float4 num;
    for (uint j = 0; j < 4; j++) num[j] = a.cascade_partial[off + lane * 4 + j];
    cascade_merge(p, num, a.cascade_partial[off + 128], a.cascade_partial[off + 129]);
}

template<uint SK_P1, uint SK_PRIV>
inline void cascade_p2_merge(INPUTS, device const bfloat *proj, uint3 g, uint tid,
                             threadgroup uint *tile_rows, threadgroup uint *tg_meta) {
    LANES;
    uint s = 0, n = 0;
    if (!cascade_decode_stream_tile(ctl, g.y, tid, tile_rows, tg_meta, s, n)) return;""" + (
        "" if chunk_prefill else r"""
    CascadeSpan range = cascade_stream_span(ctl, z.sliding, tile_rows, s, n);
    uint2 span = cascade_private_span(ctl, range, s);""") + r"""
    for (uint i = warp; i < n * G; i += 4) {
        uint row = tile_rows[i / G], head = g.x * G + i % G""" + pos + r""";
        Partial p = sink(a, row, head);
        if constexpr (SK_P1 > 0) {
            for (uint sp = 0; sp < SK_P1; sp++)
                cascade_merge_plane(a, sp, row, head, lane, p);
        }
        for (uint sp = 0; sp < SK_PRIV; sp++)
            cascade_merge_plane(a, CASCADE_PRIV_PLANE_BASE + sp, row, head, lane, p);""" + (
        "" if chunk_prefill else _TREE_EDGES) + r"""
        finish_attention(a, row, head, lane, p);
    }
}

inline void cascade_single_pass(INPUTS, device const bfloat *proj, uint3 g, uint tid,
                                threadgroup uint *tile_rows, threadgroup uint *tg_meta, NAX_STORAGE) {
    LANES;
    uint s = 0, n = 0;
    if (!cascade_decode_stream_tile(ctl, g.y, tid, tile_rows, tg_meta, s, n)) return;
    CascadeSpan range = cascade_stream_span(ctl, z.sliding, tile_rows, s, n);
    uint m = tid / 8, r = m < n * G ? tile_rows[m / G] : 0u;
    accumulate64(PASS, proj, g, tid, s, range.keys, range.min_last, range.max_last, n * G, r, true, NAX_ARGS);
    auto accum = reinterpret_cast<threadgroup float*>(kv);
    for (uint i = warp; i < n * G; i += 4) {
        uint row = tile_rows[i / G], head = g.x * G + i % G;
        Partial p = {*reinterpret_cast<threadgroup float4*>(accum + i * 128 + lane * 4), peaks[i], masses[i]};
        finish_edges(PASS, proj, row, head, lane, range.keys, p);
    }
}
"""


def _stream_kernel(suffix: str, helper: str) -> str:
    return f"""
kernel void ms_nax_cascade_{suffix}(ATTN, GRID) {{
    alignas(16) threadgroup half query[16 * 128], kv[64 * 128], prob[16 * 64];
    alignas(16) threadgroup float scores[16 * 64];
    alignas(16) threadgroup bfloat band[80 * 16];
    threadgroup float factor[16], peaks[16], masses[16];
    threadgroup uint bad_by_group[4];
    threadgroup uint tile_rows[CASCADE_R_TILE], tg_meta[2];
    {helper}(PASS, proj, g, tid, tile_rows, tg_meta, NAX_ARGS);
}}
"""


def cascade_attention_msl(*, sk_values: tuple[int, ...] | None = None, chunk_prefill: bool = False) -> str:
    """Emit Metal 4.1 MSL for legacy, concurrent and single-pass NAX attention.

    Designed to be spliced inside ``_nax_attention()`` before ``#undef NAX_STORAGE``
    so it shares ``INPUTS``, ``PASS``, ``FENCE``, ``first_key``, ``exact_half``,
    ``edge``, ``sink``, ``finish_attention``, and ``accumulate64`` without any
    dependency on ``_NAX_PRIVATE``.
    """
    # Concurrent strategies can select one prefix plane even on the default tape.
    sks = CASCADE_ALLOWED_SKS if sk_values is None else tuple(sk_values)
    if not sks or any(type(sk) is not int or sk not in CASCADE_ALLOWED_SKS for sk in sks):
        raise ValueError("sk_values must be a nonempty subset of (1, 2, 4, 8)")
    parts = [_cascade_helpers(chunk_prefill)]
    for sk in dict.fromkeys(sks):
        parts.append(f"""
kernel void ms_nax_cascade_p1_q16_sk{sk}(ATTN, GRID) {{
    alignas(16) threadgroup half query[16 * 128], prob[16 * 64];
    alignas(16) threadgroup CascadeQ16KvAccum kv_accum;
    alignas(16) threadgroup float scores[16 * 64];
    alignas(16) threadgroup bfloat band[80 * 16];
    threadgroup float factor[16], peaks[16], masses[16];
    threadgroup uint bad_by_group[4];
    cascade_prefix16<{sk}>(PASS, proj, g, tid, query, kv_accum, scores, prob, band,
                           factor, peaks, masses, bad_by_group);
}}
kernel void ms_nax_cascade_p1_q32_sk{sk}(ATTN, GRID) {{
    alignas(16) threadgroup half query[32 * 128], prob0[16 * 64];
    alignas(16) threadgroup CascadeQ32KvAccum kv_accum;
    alignas(16) threadgroup CascadeQ32ScoresProb scores_prob1;
    threadgroup float factor[32], peaks[32], masses[32];
    threadgroup uint bad_by_group[4];
    cascade_prefix32<{sk}>(PASS, proj, g, tid, query, kv_accum, scores_prob1, prob0,
                           factor, peaks, masses, bad_by_group);
}}
kernel void ms_nax_cascade_p2_sk{sk}(ATTN, GRID) {{
    alignas(16) threadgroup half query[16 * 128], prob[16 * 64];
    alignas(16) threadgroup CascadeQ16KvAccum kv_accum;
    alignas(16) threadgroup float scores[16 * 64];
    alignas(16) threadgroup bfloat band[80 * 16];
    threadgroup float factor[16], peaks[16], masses[16];
    threadgroup uint bad_by_group[4];
    threadgroup uint tile_rows[CASCADE_R_TILE], tg_meta[2];
    cascade_suffix<{sk}>(PASS, proj, g, tid, tile_rows, tg_meta, query, kv_accum,
                         scores, prob, band, factor, peaks, masses, bad_by_group);
}}
""")
    parts.extend((_split_helpers(chunk_prefill), _stream_kernel("single", "cascade_single_pass")))
    for s in CASCADE_PRIV_DEFAULT_SKS:
        parts.append(_stream_kernel(f"priv_sk{s}", f"cascade_priv_suffix<{s}>"))
        for p in CASCADE_P1_CONC_SKS:
            parts.append(f"""
kernel void ms_nax_cascade_p2_merge_p{p}_s{s}(ATTN, GRID) {{
    threadgroup uint tile_rows[CASCADE_R_TILE], tg_meta[2];
    cascade_p2_merge<{p}, {s}>(PASS, proj, g, tid, tile_rows, tg_meta);
}}
""")
    return "".join(parts)


cascade_nax_msl = cascade_attention_msl


__all__ = (
    "AttentionStrategy",
    "CascadeSpanSpec",
    "CascadeLaunchSpec",
    "CASCADE_P1_PLANE_BASE",
    "CASCADE_PRIV_PLANE_BASE",
    "CASCADE_P1_CONC_MAX",
    "CASCADE_PRIV_ALLOWED_SKS",
    "CASCADE_PRIV_DEFAULT_SKS",
    "CASCADE_P1_CONC_SKS",
    "CASCADE_ALLOWED_SKS",
    "CASCADE_DEFAULT_SKS",
    "CASCADE_PARTIAL_STRIDE",
    "CASCADE_Q_MACROS",
    "CASCADE_SK_MAX",
    "CASCADE_TG_LIMIT_BYTES",
    "cascade_arena_fields",
    "cascade_attention_msl",
    "cascade_attn_launches",
    "cascade_kernel_tg_bytes",
    "cascade_launch_specs",
    "cascade_merge_spans",
    "cascade_nax_msl",
    "cascade_p1_spans",
    "cascade_partial_bytes",
    "cascade_partial_elements",
    "cascade_partial_spans",
    "cascade_plane_bytes",
    "cascade_policy",
    "cascade_priv_spans",
    "cascade_private_attn_tiles",
    "cascade_split_launch_specs",
    "cascade_tg_bytes",
    "choose_attention_strategy",
    "effective_prefix_span",
    "select_cascade_policy",
    "spec_private_attn_row_tile",
    "validate_cascade_split",
)
