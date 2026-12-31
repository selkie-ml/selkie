"""Resource pricing and disjoint partial spans for shared-prefix attention."""
from dataclasses import dataclass
from math import isfinite
import re

from selkie.lower.execution_plan import AccessMode, ByteSpan

SPEC_BUCKETS = (16, 32, 64, 128)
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
