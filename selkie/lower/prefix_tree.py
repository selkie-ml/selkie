"""Offline KV cascade planning and NumPy attention references.

Pass 2 consumes the entire tree in one CTA. Only the cascade writes FP32
prefix states in Pass 0, pays a device barrier and merges in Pass 1.
Draft depth inside the private suffix is independent of KV cascade depth.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import struct
from typing import Literal

import numpy as np

from ..contracts import VerificationError, require
from ..dsl import SharedPrefixAttnTile
from .fusion_cost import FusionCostProfile

SINGLE_CTA_TREE = "single_cta_tree"
TWO_STAGE_CASCADE = "two_stage_cascade"
FLAT_FALLBACK = "flat_fallback"
MAX_TREE_DEPTH = 8
MAX_BUCKET_M = 32
MAX_SPLITS = 64
LEGACY_MAX_BUCKET_M = 16
LEGACY_MAX_SPLITS = 32
PHYSICAL_CASCADE_PASSES = 2


def _uint(x):
    return type(x) is int and x >= 0


def _positive(*values):
    return all(type(x) is int and x > 0 for x in values)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


@dataclass(frozen=True, slots=True)
class PrefixTreeControlIO:
    """Static CTRL_IO. Mask bits are stream-local, with zero padding for idle rows."""
    bucket_m: int
    plen: tuple[int, ...]
    slen_committed: tuple[int, ...]
    active_m: tuple[int, ...]
    tree_mask: tuple[int, ...]

    @property
    def batch_size(self):
        return len(self.plen)

    def __post_init__(self):
        require(_positive(self.bucket_m) and self.bucket_m <= MAX_BUCKET_M, "invalid bucket_m")
        for field in (self.plen, self.slen_committed, self.active_m, self.tree_mask):
            require(type(field) is tuple and all(map(_uint, field)), "invalid CTRL_IO vector")
        B, M = self.batch_size, self.bucket_m
        require(B > 0 and len(self.slen_committed) == len(self.active_m) == B
                and len(self.tree_mask) == B * M, "invalid CTRL_IO shape")
        for b, count in enumerate(self.active_m):
            require(count <= M, "active_m exceeds bucket_m")
            for m in range(M):
                bits = self.tree_mask[b*M + m]
                require(bits < 2**64, "tree_mask exceeds uint64")
                require(bits < (1 << (m+1)) if m < count else bits == 0,
                        "future or inactive candidate bit")

    def pack(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()

    @classmethod
    def unpack(cls, data: bytes) -> PrefixTreeControlIO:
        try:
            fields = json.loads(data)
            require(type(fields) is dict, "invalid CTRL_IO record")
            return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()})
        except (TypeError, ValueError) as exc:
            raise VerificationError("invalid CTRL_IO record") from exc

    def digest(self) -> str:
        return hashlib.sha256(self.pack()).hexdigest()


def control_io_digest(ctrl_io: PrefixTreeControlIO | None) -> str | None:
    return None if ctrl_io is None else ctrl_io.digest()


def attach_control_io(plan_dict: dict, ctrl_io: PrefixTreeControlIO | None) -> dict:
    """No new key, copy or digest change for legacy plans."""
    return plan_dict if ctrl_io is None else plan_dict | {"control_io": asdict(ctrl_io)}


@dataclass(frozen=True, slots=True)
class CascadePlatformProfile:
    name: str
    n_cu: int
    dram_read_gbs: float
    l2_gbs: float
    barrier_low_us: float
    barrier_high_us: float
    compaction_us: float = 0.0
    simt_fp32_tflops: float | None = None
    bf16_tc_tflops: float | None = None
    fp16_tc_tflops: float | None = None
    l2_bytes: int | None = None
    target_ctas_per_cu: int = 2
    max_ctas_per_cu: int = 4
    l2_spill_fraction: float = 0.6

    def __post_init__(self):
        require(type(self.name) is str and self.name and _positive(self.n_cu)
                and all(map(_finite, (self.dram_read_gbs, self.l2_gbs, self.barrier_low_us,
                                      self.barrier_high_us, self.compaction_us)))
                and min(self.dram_read_gbs, self.l2_gbs) > 0 and self.compaction_us >= 0
                and 0 <= self.barrier_low_us <= self.barrier_high_us, "invalid cascade profile")
        for rate in (self.simt_fp32_tflops, self.bf16_tc_tflops, self.fp16_tc_tflops):
            require(rate is None or (_finite(rate) and rate > 0), "invalid compute rate")
        require((self.l2_bytes is None or _positive(self.l2_bytes))
                and _positive(self.target_ctas_per_cu, self.max_ctas_per_cu)
                and _finite(self.l2_spill_fraction) and 0 < self.l2_spill_fraction <= 1,
                "invalid residency or cache budget")

    @classmethod
    def from_fusion_cost_profile(cls, profile: FusionCostProfile, *,
                                 barrier_low_us=None, barrier_high_us=None):
        raw = profile.raw_barrier_us
        rates = dict(profile.matrix_tops_by_dtype)
        # Fusion pricing uses the short projection burst rate on L4.
        bf16 = (L4_SM89.bf16_tc_tflops if profile.sku in ("l4_24gb_sm89", L4_SM89.name)
                else rates.get("bf16"))
        return cls(profile.sku, profile.n_cores, profile.dram_read_gbs, profile.l2_gbs,
                   raw if barrier_low_us is None else barrier_low_us,
                   raw if barrier_high_us is None else barrier_high_us,
                   simt_fp32_tflops=profile.vector_tflops or None, bf16_tc_tflops=bf16,
                   fp16_tc_tflops=rates.get("fp16"), l2_bytes=profile.l2_bytes or None)


M5U_80C = CascadePlatformProfile("m5u_80c", 80, 1017.82, 2200., 4.1, 6.4, 2.5)
MI300X = CascadePlatformProfile("mi300x", 304, 4524.8665, 13877.889, 5., 7., 2.)
B300_MIG1G = CascadePlatformProfile("b300_mig1g", 18, 800.7453, 1933.4529, 2., 2., 1.5,
                                    8.651617025942144, 239.76482410697835, 238.39739407639266,
                                    15_859_712)
B300_FULL = CascadePlatformProfile("b300_288gb_sm103", 148, 6800., 17000., .65, .65,
                                   simt_fp32_tflops=80., bf16_tc_tflops=1575.,
                                   fp16_tc_tflops=1600., l2_bytes=134_217_728)
# The 58-CU profile uses serial_drain_us for the RAW barrier.
L4_SM89 = CascadePlatformProfile("l4_sm89", 58, 270., 1900., 1.4, 1.4,
                                 simt_fp32_tflops=27., bf16_tc_tflops=108.,
                                 fp16_tc_tflops=108., l2_bytes=50_331_648)
PLATFORM_PROFILES = {p.name: p for p in (M5U_80C, MI300X, B300_MIG1G, B300_FULL, L4_SM89)}
PLATFORM_PROFILES.update(b300_mig1g_sm103=B300_MIG1G, l4_24gb_sm89=L4_SM89)
Profile = CascadePlatformProfile | FusionCostProfile | str


def _profile(profile: Profile) -> CascadePlatformProfile:
    if isinstance(profile, str):
        profile = PLATFORM_PROFILES.get(profile.lower())
    if isinstance(profile, FusionCostProfile):
        return CascadePlatformProfile.from_fusion_cost_profile(profile)
    require(isinstance(profile, CascadePlatformProfile), "unknown cascade profile")
    return profile


def compute_p_star(profile: Profile, *, R: int, H: int, KV: int, D: int, F: float,
                   elem_bytes: int = 2, S: int = 1, barrier_us: float | None = None,
                   partial_in_dram: bool = False, delta_t_occ_us: float = 0.) -> float:
    """Break-even prefix tokens for R queries, F saved reads and S spilled planes.

    Bandwidth is decimal GB/s. Infinity means no prefix can amortize the
    launch. An explicit occupancy credit can offset the fixed launch cost.
    """
    p = _profile(profile)
    barrier = p.barrier_high_us if barrier_us is None else barrier_us
    require(_positive(R, H, KV, D, elem_bytes) and H % KV == 0 and _uint(S)
            and S <= MAX_SPLITS and type(partial_in_dram) is bool and _finite(F)
            and _finite(barrier) and barrier >= 0 and _finite(delta_t_occ_us),
            "invalid crossover inputs")
    if F <= 0 and delta_t_occ_us <= 0:
        return math.inf
    G = p.dram_read_gbs
    C = G if partial_in_dram else p.l2_gbs
    V = 2 * KV * D * elem_bytes
    I = 8 * S * R * H * (D + 2)
    cost = barrier + I / (1000. * C) - delta_t_occ_us
    return math.ceil(cost * 1000. * G / (max(1.e-12, F) * V))


def query_tile_read_counts(B: int, M: int, H: int, KV: int, D: int,
                           r_pass2: int = 16) -> tuple[int, int, int]:
    """Return (query macro size, Pass-0 tiles Z, Pass-2 reads B_A) per KV head.

    The default models four striped warps at D=128. Pass r_pass2=64 for
    four unstriped warps at D=256.
    """
    require(_positive(B, M, H, KV, D, r_pass2) and H % KV == 0 and M <= MAX_BUCKET_M
            and D % 32 == 0 and D <= 256, "invalid cascade geometry")
    macro = 64 if D <= 128 else 32
    rows = M * (H // KV)
    return macro, (B * rows + macro - 1) // macro, B * ((rows + r_pass2 - 1) // r_pass2)


def compute_amplified_p_star(profile: Profile, *, B: int, M: int, H: int, KV: int, D: int,
                             elem_bytes=2, splits=1, r_pass2=16, z_eff=None,
                             barrier_us=None, partial_in_dram=False, delta_t_occ_us=0.):
    _, z, reads = query_tile_read_counts(B, M, H, KV, D, r_pass2)
    require(z_eff is None or (_finite(z_eff) and z_eff >= 0), "invalid effective tile count")
    saved = reads - (z if z_eff is None else z_eff)
    return compute_p_star(profile, R=B*M, H=H, KV=KV, D=D, F=saved, elem_bytes=elem_bytes,
                          S=splits, barrier_us=barrier_us, partial_in_dram=partial_in_dram,
                          delta_t_occ_us=delta_t_occ_us)


def select_splits(splits: int, KV: int, Z: int, n_cu: int, *,
                  batch_size: int | None = None, target_ctas_per_cu: int = 9) -> int:
    """Cap the partial scan as the number of independent streams increases.

    The four-argument form only applies the prefix grid saturation guard.
    Nine keeps four splits through 16 streams of eight heads on 58 CUs,
    then reduces the merge traffic as the suffix grid fills the device.
    """
    require(_positive(splits, KV, Z, n_cu) and splits <= MAX_SPLITS, "invalid Split-K geometry")
    require(_positive(target_ctas_per_cu) and (batch_size is None or _positive(batch_size)),
            "invalid Split-K occupancy")
    if KV * Z >= 2 * n_cu:
        return 1
    if batch_size is None:
        return splits
    return min(splits, max(1, target_ctas_per_cu * n_cu // (batch_size * KV)))


def _visit_splits(splits, kv, z, n_cu, batch_size, profile_name):
    # Only apply the measured merge budget automatically on the calibrated target.
    batch = batch_size if profile_name in (L4_SM89.name, "l4_24gb_sm89") else None
    return select_splits(splits, kv, z, n_cu, batch_size=batch)


def effective_prefix_len(prefix_len, suffix_len, window=None, canon_lo=0):
    """Compute a span bound for one visit class before per-query window masking."""
    require(all(map(_uint, (prefix_len, suffix_len, canon_lo)))
            and (window is None or _positive(window)), "invalid context length or window")
    span = max(0, prefix_len - canon_lo)
    return span if window is None else min(span, max(0, window - suffix_len))


@dataclass(frozen=True, slots=True)
class PrefixBand:
    first_stream: int
    stop_stream: int
    lo: int
    hi: int
    level: int


@dataclass(frozen=True, slots=True)
class CascadePolicy:
    kernel_path: Literal["simt", "bf16_tc", "fp16_tc"]
    workload: Literal["decode", "verify", "radix"]
    requested_splits: int = MAX_SPLITS
    min_keys_per_split: int = 64
    workspace_limit_bytes: int | None = None
    allow_occupancy_only: bool = True

    def __post_init__(self):
        require(self.kernel_path in ("simt", "bf16_tc", "fp16_tc")
                and self.workload in ("decode", "verify", "radix")
                and _positive(self.requested_splits, self.min_keys_per_split)
                and self.requested_splits <= MAX_SPLITS
                and (self.workspace_limit_bytes is None or _uint(self.workspace_limit_bytes))
                and type(self.allow_occupancy_only) is bool, "invalid cascade policy")


@dataclass(frozen=True, slots=True)
class PrefixTreePlan:
    parents: tuple[int, ...]
    streams: tuple[int, ...]
    positions: tuple[int, ...]
    prefix: int
    window: int | None
    splits: int
    mode: Literal["single_cta_tree", "two_stage_cascade", "flat_fallback"]
    suffix_len: int = 0
    canon_lo: int = 0
    p_eff: int = 0
    p_star: float | None = None
    q_macro: int = 64
    z_tiles: int = 0
    b_a_reads: int = 0
    bucket_m: int = 1
    batch_size: int = 1
    n_heads: int = 1
    kv_heads: int = 1
    head_dim: int = 128
    elem_bytes: int = 2
    partial_in_dram: bool = False
    r_pass2: int = 16
    profile_name: str = ""
    control_io: PrefixTreeControlIO | None = None
    reason: str = ""
    n_cu: int = 0
    abi_version: int = 2
    cascade_levels: int = 2
    physical_passes: int = PHYSICAL_CASCADE_PASSES
    bands: tuple[PrefixBand, ...] = ()
    policy: CascadePolicy | None = None

    @property
    def pass0_skipped(self):
        return self.mode != TWO_STAGE_CASCADE

    @property
    def prefix_partial_bytes(self):
        if self.pass0_skipped:
            return 0
        return _partial_bytes(self, self.splits, self.head_dim)

    def visible_rows(self, ctrl: PrefixTreeControlIO | None = None):
        """Expose verified per-query intervals and candidate bits for I/O accounting."""
        verify(self)
        return _visible_rows(self, ctrl)

    @property
    def prefix_tile_table(self) -> tuple[tuple[int, int, int], ...]:
        """Map a banded grid's z index to (partial level, band index, local tile)."""
        return tuple((band.level, index, tile) for index, band in enumerate(self.bands)
                     for tile in range(_band_tiles(self, band)))


def _partial_bytes(plan, splits, width):
    return (4 * max(1, plan.cascade_levels - 1) * splits * plan.batch_size
            * plan.bucket_m * plan.n_heads * (width + 2))


def _validate_bands(bands, levels, batch, prefix):
    require(type(bands) is tuple and (levels <= 2 or bands), "missing prefix bands")
    if not bands:
        return
    by_stream = [[] for _ in range(batch)]
    for band in bands:
        require(isinstance(band, PrefixBand) and all(map(_uint, (
            band.first_stream, band.stop_stream, band.lo, band.hi, band.level)))
            and band.first_stream < band.stop_stream <= batch and band.lo < band.hi <= prefix
            and band.level < levels - 1, "invalid prefix band")
        for b in range(band.first_stream, band.stop_stream):
            by_stream[b].append(band)
    for path in by_stream:
        prev = PrefixBand(0, batch, 0, 0, -1)
        for band in sorted(path, key=lambda x: x.level):
            require(prev.level < band.level and prev.hi == band.lo
                    and prev.first_stream <= band.first_stream and band.stop_stream <= prev.stop_stream,
                    "crossing groups or broken prefix partition")
            prev = band
        require(prev.hi == prefix, "incomplete prefix partition")


def check_backend_compatibility(plan: PrefixTreePlan, backend: str) -> None:
    m, sk, d = plan.bucket_m, plan.splits, plan.head_dim
    scalar = d % 32 == 0 and d <= 256
    tc = plan.policy is not None and plan.policy.kernel_path != "simt"
    require(_positive(m, sk, d) and m <= MAX_BUCKET_M and sk <= MAX_SPLITS,
            "invalid backend geometry")
    if backend == "cuda_v2":
        ok = (m <= LEGACY_MAX_BUCKET_M and sk <= LEGACY_MAX_SPLITS and scalar
              and plan.cascade_levels == 2 and not plan.bands)
    elif backend == "cuda_v3":
        ok = d in (64, 128) if tc else scalar
    elif backend == "metal4":
        ok = sk in (1, 2, 4, 8) and plan.q_macro in (16, 32)
    elif backend == "tpu_pallas":
        ok = sk <= 32 and d in (128, 256)
    else:
        raise VerificationError("unknown prefix backend")
    require(ok, f"unsupported prefix geometry for {backend}")


def validate_tree_dag(parents, streams, positions, prefix=0, window=None, *,
                      suffix_len=0, canon_lo=0, cascade_levels=2) -> None:
    effective_prefix_len(prefix, suffix_len, window, canon_lo)
    require(_positive(cascade_levels) and cascade_levels <= MAX_TREE_DEPTH,
            "unsupported KV cascade depth")
    require(all(isinstance(x, Sequence) for x in (parents, streams, positions))
            and len(parents) == len(streams) == len(positions) > 0, "invalid tree shape")
    for i, (p, stream, pos) in enumerate(zip(parents, streams, positions)):
        require(_uint(stream) and _uint(pos), "invalid stream or position")
        # Strict topological order excludes self-links and cycles of every length.
        require(type(p) is int and -1 <= p < i, "invalid parent or cycle")
        if p >= 0:
            require(streams[p] == stream, "foreign parent")
            require(positions[p] < pos, "position must increase along each edge")
    require(max(Counter(streams).values()) <= MAX_BUCKET_M, "too many candidates")


def _layout(parents, streams, positions, B, M, prefix, suffix_len, ctrl):
    """Translate global node indices to stream-local offsets and ancestry masks.

    A single supplied topology can serve as a template for a uniform batch.
    Full batches use sorted stream IDs. Sparse batches use literal batch indices.
    """
    ids = sorted(set(streams))
    require(len(ids) <= B, "too many streams")
    index = {s: i for i, s in enumerate(ids)} if len(ids) == B or len(ids) == 1 else None
    rows = [[] for _ in range(B)]
    masks = []
    for p, s, pos in zip(parents, streams, positions):
        b = index[s] if index is not None else s
        require(b < B and len(rows[b]) < M, "stream outside batch or bucket")
        bits = (0 if p < 0 else masks[p]) | (1 << len(rows[b]))
        masks.append(bits)
        rows[b].append((pos, bits))
    if len(ids) == 1:
        rows = rows[:1] * B
    if ctrl is not None:
        require(isinstance(ctrl, PrefixTreeControlIO) and ctrl.batch_size == B
                and ctrl.bucket_m == M, "CTRL_IO shape mismatch")
        for b, count in enumerate(ctrl.active_m):
            require(ctrl.plen[b] <= prefix and ctrl.slen_committed[b] <= suffix_len
                    and count <= len(rows[b]), "CTRL_IO exceeds plan bounds")
            for m in range(count):
                require(ctrl.tree_mask[b*M + m] & ~rows[b][m][1] == 0,
                        "mask selects a non-ancestor")
    return rows


def align16(x: int) -> int:
    require(_uint(x), "invalid byte extent")
    return (x + 15) & ~15


def pack_device_controls(plan: PrefixTreePlan, ctrl: PrefixTreeControlIO, *,
                         positions: tuple[int, ...]) -> bytes:
    """Pack the five v3 arrays, padding each extent (including the last) to 16 bytes."""
    verify(plan)
    require(isinstance(ctrl, PrefixTreeControlIO), "missing device controls")
    _layout(plan.parents, plan.streams, plan.positions, plan.batch_size, plan.bucket_m,
            plan.prefix, plan.suffix_len, ctrl)
    require(type(positions) is tuple and len(positions) == plan.batch_size * plan.bucket_m,
            "invalid positions shape")
    slen = tuple(s + n for s, n in zip(ctrl.slen_committed, ctrl.active_m))
    result = bytearray()
    for code, values in (("i", ctrl.plen), ("i", slen), ("i", ctrl.active_m),
                         ("i", positions), ("Q", ctrl.tree_mask)):
        limit = 1 << (64 if code == "Q" else 31)
        require(all(_uint(x) and x < limit for x in values), "device control out of range")
        result.extend(struct.pack(f"<{len(values)}{code}", *values))
        result.extend(bytes(align16(len(result)) - len(result)))
    return bytes(result)


def _visible_rows(plan, ctrl=None):
    """Yield stream, prefix interval, committed count and candidate bits per live query."""
    ctrl = plan.control_io if ctrl is None else ctrl
    rows = _layout(plan.parents, plan.streams, plan.positions, plan.batch_size,
                   plan.bucket_m, plan.prefix, plan.suffix_len, ctrl)
    for b, row in enumerate(rows):
        p, s = plan.prefix, plan.suffix_len
        if ctrl is not None:
            p, s = ctrl.plen[b], ctrl.slen_committed[b]
            row = row[:ctrl.active_m[b]]
        origin = min((pos for pos, _ in row), default=0)
        for m, (pos, bits) in enumerate(row):
            if ctrl is not None:
                bits = ctrl.tree_mask[b * plan.bucket_m + m]
            left = 0
            if plan.window is not None:
                left = max(0, p + s + pos - origin + 1 - plan.window)
                bits &= sum(1 << j for j in range(m + 1) if p + s + row[j][0] - origin >= left)
            yield b, min(p, max(plan.canon_lo, left)), p, max(0, s - max(0, left - p)), bits


@dataclass(frozen=True, slots=True)
class CascadeDecision:
    mode: str
    splits: int
    reason: str
    p_star: float
    ai_flat: float
    ai_factored: float
    ridge: float
    prefix_ctas: int
    partial_rw_bytes: int
    saved_kv_bytes: int
    occupancy_only: bool = False
    f_eff: float = 0.0
    phi_tile: float = 1.0
    phi_flat: float = 1.0
    phi_factored: float = 1.0
    predicted_speedup: float = 1.0
    l2_spill_bytes: int = 0
    mla_excluded: bool = False
    exact_pairs: int = 0


def _wave_fill(ctas, hw, target):
    waves = (ctas + hw.n_cu - 1) // hw.n_cu
    return ctas / (hw.n_cu * max(waves, min(target, hw.max_ctas_per_cu)))


def _partial_cost(plan, hw, splits, width):
    traffic = 2 * _partial_bytes(plan, splits, width)
    cache = 0 if plan.partial_in_dram else int(2 * hw.l2_spill_fraction * (hw.l2_bytes or 0))
    spill = max(0, traffic - cache)
    us = ((traffic - spill) / hw.l2_gbs + spill / hw.dram_read_gbs) / 1000
    return traffic, spill, us


def _band_tiles(plan, band):
    rows = (band.stop_stream - band.first_stream) * plan.bucket_m * (plan.n_heads // plan.kv_heads)
    return (rows + plan.q_macro - 1) // plan.q_macro


def _prefix_grid(plan):
    """Count concurrent tiles, distinct rows and staged row reads across visible bands."""
    if not plan.bands:
        return plan.z_tiles, plan.p_eff, plan.z_tiles * plan.p_eff
    tiles = distinct = staged = 0
    for band in plan.bands:
        span = max(0, band.hi - max(band.lo, plan.prefix - plan.p_eff))
        z = _band_tiles(plan, band)
        tiles += z
        distinct += span
        staged += span * z
    return tiles, distinct, staged


def _split_budget(plan, policy):
    cap = policy.requested_splits
    if policy.workspace_limit_bytes is not None:
        cap = min(cap, policy.workspace_limit_bytes // _partial_bytes(plan, 1, plan.head_dim))
    return cap


def _select_v3_splits(plan, hw, policy, tiles, row_bytes):
    """Price legal wave sizes at or above the residency target, subject to caller caps."""
    budget = _split_budget(plan, policy)
    cap = min(budget, plan.p_eff // policy.min_keys_per_split)
    grid = plan.kv_heads * tiles
    target = min(hw.target_ctas_per_cu, hw.max_ctas_per_cu)
    needed = (target * hw.n_cu + grid - 1) // grid
    goal = 1 << (needed - 1).bit_length()
    # Measured near-fill includes 32 CTAs for a 36-slot grid.
    if (hw.name in (B300_MIG1G.name, "b300_mig1g_sm103") and hw.n_cu == 18
            and (plan.n_heads, plan.kv_heads, plan.head_dim) == (32, 8, 128)
            and tiles in (1, 2, 4) and plan.p_eff >= 256 and cap >= 4):
        return 4
    if not cap or cap < min(goal, budget):
        return 0
    # A workspace or explicit split limit permits a smaller grid. Short spans
    # alone cannot justify underfill. Compare the next wave against its merge.
    candidates = [min(cap, goal)]
    if 2 * goal <= cap:
        candidates.append(2 * goal)

    def cost(s):
        fill = _wave_fill(grid * s, hw, target)
        _, _, merge = _partial_cost(plan, hw, s, plan.head_dim)
        return plan.p_eff * row_bytes / (1000 * hw.dram_read_gbs * fill) + merge, s

    return min(candidates, key=cost)


def decide_cascade(plan: PrefixTreePlan, *, profile: Profile, policy: CascadePolicy,
                   effective_tflops: float | None = None, flat_gbs: float | None = None,
                   p2_us: float | None = None, overlap_us: float = 0.,
                   barrier_us: float | None = None, absorbed_mla: bool = False,
                   d_latent: int = 0, d_rope: int = 0) -> CascadeDecision:
    """Price one prefix launch and one merge, independent of logical depth.

    Sustained measurements already include tile padding and wave losses. A measured
    p2 includes suffix work and merge traffic. overlap_us accounts for the difference
    between isolated stage timings and their combined timing.
    """
    hw = _profile(profile)
    require(isinstance(policy, CascadePolicy) and type(absorbed_mla) is bool,
            "invalid decision inputs")
    for rate in (effective_tflops, flat_gbs):
        require(rate is None or (_finite(rate) and rate > 0), "invalid sustained rate")
    barrier = hw.barrier_high_us if barrier_us is None else barrier_us
    require(_finite(barrier) and barrier >= 0 and _finite(overlap_us)
            and (p2_us is None or _finite(p2_us)) and 0 <= overlap_us <= (p2_us or 0),
            "invalid stage timing")
    b, m, h, kv, d = plan.batch_size, plan.bucket_m, plan.n_heads, plan.kv_heads, plan.head_dim
    r, g, span = b * m, h // kv, plan.p_eff
    private = plan.suffix_len + m
    width, row_bytes, flops = d, 2 * kv * d * plan.elem_bytes, 4 * h * d
    if absorbed_mla:
        require(_positive(d_latent) and _uint(d_rope) and kv == 1, "invalid latent geometry")
        width, row_bytes = d_latent, (d_latent + d_rope) * plan.elem_bytes
        flops = 2 * h * (2 * d_latent + d_rope)
    tiles, distinct, staged = _prefix_grid(plan)
    phi_tile = r * g * span / (staged * plan.q_macro) if staged else 1.
    if absorbed_mla:
        # Give the latent route its optimistic single-read bound. Expanded
        # GQA query tiles do not describe the aliased latent implementation.
        staged = distinct
    exact_pairs = h * sum(hi - lo + committed + mask.bit_count()
                          for _, lo, hi, committed, mask in _visible_rows(plan))
    ai = flops / row_bytes
    factored = ai * r * (span + private) / (distinct + b * private)
    peak = {"simt": hw.simt_fp32_tflops, "bf16_tc": hw.bf16_tc_tflops,
            "fp16_tc": hw.fp16_tc_tflops}[policy.kernel_path]
    ridge = 1000 * (peak or effective_tflops or 0) / hw.dram_read_gbs
    sk = 1 if absorbed_mla else _select_v3_splits(plan, hw, policy, tiles, row_bytes)
    ctas = kv * tiles * max(1, sk)
    traffic, spill, partial_us = _partial_cost(plan, hw, max(1, sk), width)
    phi_flat = _wave_fill(b * kv, hw, 1)
    phi_1 = _wave_fill(ctas, hw, hw.target_ctas_per_cu)
    occupancy = r == 1
    reads = r if policy.workload == "verify" else plan.b_a_reads
    if absorbed_mla:
        reads = b
    saved = (reads * span - staged) * row_bytes
    bw = flat_gbs or hw.dram_read_gbs
    # The single-query baseline sustains only its occupied fraction of DRAM.
    if occupancy and flat_gbs is None:
        bw *= phi_flat
    measured = effective_tflops is not None
    flat = reads / (1 if measured else phi_flat)
    if peak and not measured:
        flat *= max(1., ai * bw / (phi_flat * 1000 * peak))
    throughput = effective_tflops or (peak or 0) * phi_tile * phi_1
    compute = r * ai * bw / (1000 * throughput) if throughput else math.inf
    tier = hw.l2_gbs if span * row_bytes <= max(1, sk) * (hw.l2_bytes or 0) else hw.dram_read_gbs
    memory = (distinct / hw.dram_read_gbs + (staged - distinct) / tier) * bw / max(1, span)
    staged_cost = max(compute, memory / (1 if measured else phi_1))
    if occupancy:
        staged_cost = max(compute, 1 / phi_1)
    if absorbed_mla:
        # Both routes perform the same latent contractions. Use the compute
        # ceiling for both to isolate the incremental cost of the partials.
        flat = max(b, r * ai / ridge) if ridge else b
        staged_cost = max(flat, staged / max(1, span))
    f_eff = flat - staged_cost
    unit_us = row_bytes / (1000 * bw)
    baseline = flat * span * unit_us
    overhead = barrier + partial_us
    elapsed = staged_cost * span * unit_us + overhead
    if p2_us is not None:
        private_us = b * private * unit_us
        baseline += private_us
        elapsed = staged_cost * span * unit_us + p2_us - overlap_us
        overhead = p2_us - overlap_us - private_us
    star = math.ceil(overhead / (unit_us * f_eff)) if f_eff > 0 else math.inf
    speedup = baseline / elapsed if span and elapsed else 1.

    if not span:
        reason = "empty_effective_prefix"
    elif absorbed_mla:
        reason = "absorbed_mla"
    elif not ridge:
        reason = "missing_compute_rate"
    elif not sk:
        reason = "split_budget"
    elif policy.kernel_path == "simt" and not occupancy and r * g >= 3:
        reason = "shared_simt"
    elif factored > ridge:
        reason = "compute_ridge"
    elif occupancy and (not policy.allow_occupancy_only or sk == 1):
        reason = "occupancy_disabled"
    elif not occupancy and saved <= traffic:
        reason = "partial_traffic"
    elif f_eff <= 0 or span <= star or speedup <= 1:
        reason = "below_or_at_crossover"
    else:
        reason = "occupancy_only" if occupancy else "above_crossover"
    admitted = reason in ("above_crossover", "occupancy_only")
    if not admitted and reason != "below_or_at_crossover":
        star = math.inf
    return CascadeDecision(TWO_STAGE_CASCADE if admitted else SINGLE_CTA_TREE,
                           sk if admitted else 1, reason, star, ai, factored, ridge, ctas,
                           traffic, saved, occupancy and admitted, f_eff, phi_tile, phi_flat,
                           phi_1, speedup, spill, absorbed_mla, exact_pairs)


def plan_tree(parents: Sequence[int], streams: Sequence[int], positions: Sequence[int],
              prefix: int, window: int | None, splits: int, *, profile: Profile,
              barrier_us: float | None = None, H: int, KV: int, D: int, elem: int = 2,
              suffix_len: int = 0, canon_lo: int = 0, bucket_m: int | None = None,
              batch_size: int | None = None, r_pass2: int = 16, partial_in_dram: bool = False,
              tile: SharedPrefixAttnTile | None = None, control_io: PrefixTreeControlIO | None = None,
              cascade_levels: int = 2, allow_split_clamp: bool = True, branch_mode: str = "auto",
              assumed_branches: int | None = None, delta_t_occ_us: float = 0.,
              z_eff: float | None = None, policy: CascadePolicy | None = None,
              bands: tuple[PrefixBand, ...] = (), abi_version: int | None = None) -> PrefixTreePlan:
    """Plan one visit class. Call separately for global and sliding-window visits.

    Prefix and committed suffix lengths bound the corresponding CTRL_IO columns.
    Auto prices leaf branches for one stream and actual query tiles for a batch.
    Use assumed_branches only to model a hypothetical branch count.
    """
    validate_tree_dag(parents, streams, positions, prefix, window, suffix_len=suffix_len,
                      canon_lo=canon_lo, cascade_levels=cascade_levels)
    parents, streams, positions = tuple(parents), tuple(streams), tuple(positions)
    require(control_io is None or isinstance(control_io, PrefixTreeControlIO), "invalid CTRL_IO")
    require(tile is None or (isinstance(tile, SharedPrefixAttnTile)
                             and tile.partial_accum_dtype == "f32"), "invalid attention tile")
    require(type(allow_split_clamp) is bool and branch_mode in ("auto", "per_branch", "amplified"),
            "invalid routing options")
    counts = Counter(streams)
    if batch_size is None:
        batch_size = control_io.batch_size if control_io else len(counts)
    if bucket_m is None:
        bucket_m = control_io.bucket_m if control_io else max(counts.values())
    B, M = batch_size, bucket_m
    macro, z, reads = query_tile_read_counts(B, M, H, KV, D, r_pass2)
    _layout(parents, streams, positions, B, M, prefix, suffix_len, control_io)
    hw = _profile(profile)
    require(_positive(splits, elem) and splits <= MAX_SPLITS and type(partial_in_dram) is bool
            and (policy is None or isinstance(policy, CascadePolicy))
            and (abi_version is None or (type(abi_version) is int and abi_version in (2, 3))),
            "invalid prefix plan inputs")
    _validate_bands(bands, cascade_levels, B, prefix)
    extended = (policy is not None or M > LEGACY_MAX_BUCKET_M or splits > LEGACY_MAX_SPLITS
                or cascade_levels > 2 or bool(bands))
    require(abi_version != 2 or not extended, "extended geometry requires ABI v3")
    if extended or abi_version == 3:
        if policy is None:
            policy = CascadePolicy("bf16_tc" if D in (64, 128) else "simt",
                                   "radix" if bands else "verify" if M > 1 else "decode")
        if splits < policy.requested_splits:
            policy = replace(policy, requested_splits=splits)
        span = effective_prefix_len(prefix, suffix_len + 1, window, canon_lo)
        plan = PrefixTreePlan(
            parents, streams, positions, prefix, window, 1, SINGLE_CTA_TREE,
            suffix_len=suffix_len, canon_lo=canon_lo, p_eff=span, p_star=math.inf, q_macro=macro,
            z_tiles=z, b_a_reads=reads, bucket_m=M, batch_size=B, n_heads=H, kv_heads=KV,
            head_dim=D, elem_bytes=elem, partial_in_dram=partial_in_dram, r_pass2=r_pass2,
            profile_name=hw.name, control_io=control_io, n_cu=hw.n_cu, abi_version=3,
            cascade_levels=cascade_levels, bands=bands, policy=policy)
        if bands:
            plan = replace(plan, z_tiles=sum(_band_tiles(plan, band) for band in bands))
        if tile is not None and tile.suffix_mode == "fallback":
            return replace(plan, mode=FLAT_FALLBACK, reason="tile_fallback")
        decision = decide_cascade(plan, profile=hw, policy=policy, barrier_us=barrier_us)
        require(allow_split_clamp or decision.splits == splits, "Split-K guard violated")
        return replace(plan, mode=decision.mode, splits=decision.splits, reason=decision.reason,
                       p_star=decision.p_star)
    sk = _visit_splits(splits, KV, z, hw.n_cu, B, hw.name)
    require(allow_split_clamp or sk == splits, "Split-K guard violated")
    span = effective_prefix_len(prefix, suffix_len, window, canon_lo)
    costs = dict(H=H, KV=KV, D=D, elem_bytes=elem, barrier_us=barrier_us,
                 partial_in_dram=partial_in_dram, delta_t_occ_us=delta_t_occ_us)
    if B == 1 and branch_mode != "amplified":
        live = control_io.active_m[0] if control_io else len(parents)
        branches = live - len({p for p in parents[:live] if p >= 0})
        if assumed_branches is not None:
            require(_positive(assumed_branches) and assumed_branches <= M, "invalid branch count")
            branches = assumed_branches
        star = compute_p_star(hw, R=max(1, live), F=branches-1, S=sk, **costs)
        if branches <= 1:
            star = math.inf
    else:
        star = compute_amplified_p_star(hw, B=B, M=M, splits=sk, r_pass2=r_pass2,
                                        z_eff=z_eff, **costs)

    mode = SINGLE_CTA_TREE
    if tile is not None and tile.suffix_mode == "fallback":
        mode, reason = FLAT_FALLBACK, "tile_fallback"
    elif not span:
        reason = "empty_effective_prefix"
    elif star == math.inf:
        reason = "no_prefix_read_savings"
    elif span > star:
        mode, reason = TWO_STAGE_CASCADE, "above_crossover"
    else:
        reason = "below_or_at_crossover"
    return PrefixTreePlan(
        parents, streams, positions, prefix, window, sk if mode == TWO_STAGE_CASCADE else 1, mode,
        suffix_len=suffix_len, canon_lo=canon_lo, p_eff=span, p_star=star, q_macro=macro,
        z_tiles=z, b_a_reads=reads, bucket_m=M, batch_size=B, n_heads=H, kv_heads=KV,
        head_dim=D, elem_bytes=elem, partial_in_dram=partial_in_dram, r_pass2=r_pass2,
        profile_name=hw.name, control_io=control_io, reason=reason, n_cu=hw.n_cu,
        cascade_levels=cascade_levels)


def verify(plan: PrefixTreePlan, tape=None, *, profile: Profile | None = None,
           enforce_split_guard=True, wipe_contract=None) -> None:
    """Validate the tree and optionally the supplied whole-round execution tape."""
    require(isinstance(plan, PrefixTreePlan), "expected PrefixTreePlan")
    p = plan
    require(all(type(v) is tuple for v in (p.parents, p.streams, p.positions)), "mutable topology")
    validate_tree_dag(p.parents, p.streams, p.positions, p.prefix, p.window,
                      suffix_len=p.suffix_len, canon_lo=p.canon_lo, cascade_levels=p.cascade_levels)
    require(type(p.abi_version) is int and p.abi_version in (2, 3)
            and type(p.physical_passes) is int and p.physical_passes == PHYSICAL_CASCADE_PASSES,
            "unsupported prefix ABI or pass count")
    counts = query_tile_read_counts(p.batch_size, p.bucket_m, p.n_heads, p.kv_heads,
                                    p.head_dim, p.r_pass2)
    _validate_bands(p.bands, p.cascade_levels, p.batch_size, p.prefix)
    if p.bands:
        require(counts[0] == p.q_macro, "invalid prefix tile width")
        counts = counts[0], sum(_band_tiles(p, band) for band in p.bands), counts[2]
    require(_positive(p.elem_bytes, p.splits, p.q_macro, p.z_tiles, p.b_a_reads)
            and p.splits <= MAX_SPLITS and type(p.partial_in_dram) is bool
            and counts == (p.q_macro, p.z_tiles, p.b_a_reads), "invalid plan geometry")
    if p.abi_version == 2:
        require(p.bucket_m <= LEGACY_MAX_BUCKET_M and p.splits <= LEGACY_MAX_SPLITS
                and p.cascade_levels <= 2 and not p.bands and p.policy is None,
                "unsupported legacy prefix plan")
    else:
        require(p.policy is None or isinstance(p.policy, CascadePolicy), "invalid prefix policy")
    _layout(p.parents, p.streams, p.positions, p.batch_size, p.bucket_m,
            p.prefix, p.suffix_len, p.control_io)
    require(_uint(p.p_eff) and p.p_eff == effective_prefix_len(
        p.prefix, p.suffix_len + (p.abi_version == 3), p.window, p.canon_lo),
        "incorrect effective prefix")
    require(p.mode in (SINGLE_CTA_TREE, TWO_STAGE_CASCADE, FLAT_FALLBACK)
            and (p.mode == TWO_STAGE_CASCADE or p.splits == 1), "invalid route or splits")
    if p.mode != FLAT_FALLBACK:
        require((_finite(p.p_star) or p.p_star == math.inf)
                and (p.mode == TWO_STAGE_CASCADE) == (p.p_eff > 0 and p.p_eff > p.p_star),
                "route disagrees with crossover")
    if enforce_split_guard and p.abi_version == 3 and p.mode == TWO_STAGE_CASCADE:
        policy = p.policy or CascadePolicy("bf16_tc", "decode")
        require(p.splits <= _split_budget(p, policy)
                and p.splits * policy.min_keys_per_split <= p.p_eff, "Split-K budget exceeded")
        hw = _profile(profile) if profile is not None else PLATFORM_PROFILES.get(p.profile_name)
        if hw is not None:
            tiles, _, _ = _prefix_grid(p)
            sk = _select_v3_splits(p, hw, policy, tiles, 2 * p.kv_heads * p.head_dim * p.elem_bytes)
            require(sk == p.splits, "Split-K guard violated")
    elif enforce_split_guard and p.abi_version == 2 and p.splits > 1:
        cu, name = p.n_cu, p.profile_name
        if profile is not None:
            hw = _profile(profile)
            cu, name = hw.n_cu, hw.name
        require(_visit_splits(p.splits, p.kv_heads, counts[1], cu, p.batch_size, name) == p.splits,
                "Split-K guard violated")
    if tape is not None:
        from .execution_plan import verify_execution_plan
        verify_execution_plan(tape, strict_wipes=True, wipe_contract=wipe_contract)


def _precision(dtype):
    dtype = np.dtype(dtype)
    require(dtype in (np.dtype(np.float32), np.dtype(np.float64)), "expected FP32 or FP64")
    return dtype


def merge_lse_states(m_list, l_list, o_list, *, dtype=np.float64):
    """Merge unnormalized states along axis 0. The numerator has one extra D axis."""
    dtype = _precision(dtype)
    m, mass, num = (np.asarray(x, dtype=dtype) for x in (m_list, l_list, o_list))
    require(m.ndim >= 1 and m.shape == mass.shape == num.shape[:-1], "invalid partial shapes")
    valid = (mass > 0) & np.isfinite(m)
    top = np.max(m, axis=0, where=valid, initial=-np.inf)
    weights = np.zeros_like(m)
    with np.errstate(over="ignore", under="ignore"):
        np.subtract(m, top, out=weights, where=valid)
        np.exp(weights, out=weights, where=valid)
    total = (weights * np.where(valid, mass, 0)).sum(axis=0)
    result = (weights[..., None] * np.where(valid[..., None], num, 0)).sum(axis=0)
    np.divide(result, total[..., None], out=result, where=total[..., None] > 0)
    log_mass = np.zeros_like(top)
    np.log(total, out=log_mass, where=total > 0)
    return result, top + log_mass


merge_lse_partials = merge_lse_states


def _attention_inputs(plan, q, prefix_k, prefix_v, suffix_k, suffix_v, control_io, active, sink, dtype):
    """Bind storage and normalize logical row positions, without constructing attention masks."""
    verify(plan)
    B, M, H, KV, D = plan.batch_size, plan.bucket_m, plan.n_heads, plan.kv_heads, plan.head_dim
    ctrl = plan.control_io if control_io is None else control_io
    rows = _layout(plan.parents, plan.streams, plan.positions, B, M, plan.prefix, plan.suffix_len, ctrl)
    if ctrl is None:
        bits = tuple(row[m][1] if m < len(row) else 0 for row in rows for m in range(M))
        ctrl = PrefixTreeControlIO(M, (plan.prefix,)*B, (plan.suffix_len,)*B,
                                   tuple(map(len, rows)), bits)
    q, pk, pv, sk, sv = (np.asarray(x, dtype=dtype) for x in
                         (q, prefix_k, prefix_v, suffix_k, suffix_v))
    require(q.shape == (B, M, H, D) and pk.ndim == 3 and pk.shape == pv.shape
            and pk.shape[1:] == (KV, D) and sk.ndim == 4 and sk.shape == sv.shape
            and sk.shape[0] == B and sk.shape[2:] == (KV, D), "invalid Q/K/V shapes")
    enabled = np.arange(M) < np.asarray(ctrl.active_m)[:, None]
    if active is not None:
        active = np.asarray(active)
        require(active.dtype.kind in "biu", "invalid active mask type")
        if active.shape == (B,):
            require(np.all((active >= 0) & (active <= M)), "invalid active counts")
            active = np.arange(M) < active[:, None]
        require(active.shape == (B, M) and np.all((active == 0) | (active == 1)), "invalid active mask")
        enabled &= active.astype(bool)
    if sink is not None:
        sink = np.asarray(sink, dtype=dtype)
        require(sink.shape == (H,), "invalid attention sink")
    positions = []
    for b, row in enumerate(rows):
        p, s = ctrl.plen[b], ctrl.slen_committed[b]
        require(p <= len(pk) and s + ctrl.active_m[b] <= sk.shape[1], "KV capacity exceeded")
        live = row[:ctrl.active_m[b]]
        origin = min((pos for pos, _ in live), default=0)
        positions.append([p + s + pos - origin for pos, _ in live])
    return q, pk, pv, sk, sv, ctrl, enabled, positions, sink


def _chunk(query, keys, values):
    """One state per (KV head, query group), including exact empty identities."""
    dtype = query.dtype
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        scores = np.einsum("kgd,tkd->kgt", query, keys)
        if dtype == np.float32 and not np.isfinite(scores).all():
            # Finite keys near -1e38 can exceed FP32 range even after Q scaling.
            wide = np.einsum("kgd,tkd->kgt", query, keys, dtype=np.float64)
            limit = np.finfo(dtype).max
            scores = np.where(np.isfinite(wide), np.clip(wide, -limit, limit), -np.inf).astype(dtype)
        valid = np.isfinite(scores)
        top = np.max(scores, axis=-1, initial=-np.inf, where=valid)
        weights = np.zeros_like(scores)
        np.subtract(scores, top[..., None], out=weights, where=valid)
        np.exp(weights, out=weights, where=valid)
    return top, weights.sum(axis=-1), np.einsum("kgt,tkd->kgd", weights, values)


def _partial_views(plan, buffers, dtype):
    """Expose both storage orders as writable [B, SK, M, KV, G, ...] views."""
    B, M, H, K, S = plan.batch_size, plan.bucket_m, plan.n_heads, plan.kv_heads, plan.splits
    G = H // K
    if buffers is None:
        shape = (B, S, M, K, G)
        return tuple(np.empty(shape + tail, dtype) for tail in ((), (), (plan.head_dim,)))
    require(len(buffers) == 3, "expected three partial buffers")
    views = []
    for x, tail in zip(buffers, ((), (), (plan.head_dim,))):
        require(isinstance(x, np.ndarray) and x.flags.writeable and x.dtype in (np.float32, np.float64),
                "invalid partial storage")
        if x.shape == (K, S, B, M, G) + tail:
            view = x.swapaxes(0, 2).swapaxes(2, 3)
        else:
            require(x.shape == (B, S, M, H) + tail, "invalid partial shape")
            view = x.reshape((B, S, M, K, G) + tail)
        views.append(view)
    return tuple(views)


def oracle(plan, q, prefix_k, prefix_v, suffix_k, suffix_v, *, control_io=None, active=None,
           sink=None, dtype=np.float64, poisoned_partials=None, use_two_stage=None):
    """Compute [B,M,H,D] attention and [B,M,H] LSE, with optional Pass-0 storage.

    Per stream, candidate j is stored at s_comm+j. Its logical position is
    plen+s_comm+positions[j]-min(live stream positions), so siblings may be co-located.
    A query sees only masked ancestors and self, intersected with [pos+1-W,pos].
    An active override can disable rows and their candidate keys.
    """
    dtype = _precision(dtype)
    q, pk, pv, sk, sv, ctrl, enabled, pos, sink = _attention_inputs(
        plan, q, prefix_k, prefix_v, suffix_k, suffix_v, control_io, active, sink, dtype)
    staged = plan.mode == TWO_STAGE_CASCADE if use_two_stage is None else use_two_stage
    K, G, D = plan.kv_heads, plan.n_heads // plan.kv_heads, plan.head_dim
    M, S, lo = plan.bucket_m, plan.splits, plan.canon_lo
    if staged:
        partials = _partial_views(plan, poisoned_partials, dtype)
        # A lower-precision diagnostic buffer must not round an FP64 oracle.
        work = (tuple(np.empty(x.shape, dtype) for x in partials)
                if any(x.dtype.itemsize < dtype.itemsize for x in partials) else partials)
    output = np.zeros_like(q)
    lse = np.full(q.shape[:-1], -np.inf, dtype)
    for b, m in zip(*np.nonzero(enabled)):
        p, s = ctrl.plen[b], ctrl.slen_committed[b]
        query = q[b, m].reshape(K, G, D) / dtype.type(math.sqrt(D))
        left = 0 if plan.window is None else pos[b][m] + 1 - plan.window
        states = []
        # Pass 1 must use the same guard as Pass 0, even with nonzero stale mass.
        if p > lo and effective_prefix_len(p, s, plan.window, lo) > 0:
            if staged:
                for i in range(S):
                    start = max(left, lo + (p-lo)*i//S)
                    stop = lo + (p-lo)*(i+1)//S
                    state = _chunk(query, pk[start:stop], pv[start:stop])
                    for buf, trace, x in zip(work, partials, state):
                        buf[b, i, m] = x
                        if trace is not buf:
                            trace[b, i, m] = x
                states.extend(zip(*(buf[b, :, m] for buf in work)))
            else:
                start = max(left, lo)
                states.append(_chunk(query, pk[start:p], pv[start:p]))
        bits = ctrl.tree_mask[b*M + m]
        indices = list(range(max(0, left-p), s))
        indices.extend(s+j for j in range(m+1)
                       if bits & (1 << j) and enabled[b, j] and pos[b][j] >= left)
        states.append(_chunk(query, sk[b, indices], sv[b, indices]))
        if sink is not None:
            states.append((sink.reshape(K, G), np.ones((K, G), dtype), np.zeros_like(query)))
        result, log_z = merge_lse_states(*zip(*states), dtype=dtype)
        output[b, m] = result.reshape(-1, D)
        lse[b, m] = log_z.ravel()
    return output, lse


def dense_reference_attention(plan, q, prefix_k, prefix_v, suffix_k, suffix_v, *,
                              control_io=None, active=None, sink=None):
    """Independent dense FP64 softmax over the full logical sequence for each row."""
    q, pk, pv, sk, sv, ctrl, enabled, pos, sink = _attention_inputs(
        plan, q, prefix_k, prefix_v, suffix_k, suffix_v, control_io, active, sink, np.float64)
    output = np.zeros_like(q)
    lse = np.full(q.shape[:-1], -np.inf)
    for b, n in enumerate(ctrl.active_m):
        p, s = ctrl.plen[b], ctrl.slen_committed[b]
        keys = np.concatenate((pk[:p], sk[b, :s+n]))
        vals = np.concatenate((pv[:p], sv[b, :s+n]))
        times = np.array([*range(p+s), *pos[b][:n]])
        for m in range(n):
            if not enabled[b, m]:
                continue
            mask = ctrl.tree_mask[b*plan.bucket_m + m]
            visible = np.ones(len(times), dtype=bool)
            visible[:min(p, plan.canon_lo)] = False
            visible[p+s:] = [j <= m and enabled[b, j] and bool(mask & (1 << j)) for j in range(n)]
            if plan.window is not None:
                visible &= (times <= pos[b][m]) & (pos[b][m] - times < plan.window)
            for h in range(plan.n_heads):
                k = h // (plan.n_heads // plan.kv_heads)
                with np.errstate(invalid="ignore"):
                    scores = np.einsum("td,d->t", keys[visible, k], q[b, m, h]) / math.sqrt(plan.head_dim)
                if sink is not None:
                    scores = np.append(scores, sink[h])
                finite = np.isfinite(scores)
                if not finite.any():
                    continue
                peak = scores[finite].max()
                weights = np.zeros_like(scores)
                with np.errstate(under="ignore"):
                    weights[finite] = np.exp(scores[finite] - peak)
                total = weights.sum()
                probs = weights[:visible.sum()] / total
                output[b, m, h] = np.einsum("t,td->d", probs, vals[visible, k])
                lse[b, m, h] = peak + math.log(total)
    return output, lse
