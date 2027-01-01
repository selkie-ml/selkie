"""Grouped-query flash decode contracts, static split planning and NumPy oracles."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import math
from typing import Any, Literal

import numpy as np

from ..algebra.layout import LayoutView
from ..contracts import require
from ..numeric import bf16_fence_np


def _positive(*values):
    return all(type(x) is int and x > 0 for x in values)


def _nonnegative(*values):
    return all(type(x) is int and x >= 0 for x in values)


_BYTES = {"bf16": 2., "fp16": 2., "f32": 4., "fp8": 1., "fp8_e4m3fn": 1.,
          "int8": 1., "q4": .5, "q4_g64": .5}


@dataclass(frozen=True, slots=True)
class KVCodec:
    dtype: str
    k_scale: float = 1.
    v_scale: float = 1.
    group_size: int = 1
    scale_kind: Literal["constant", "head", "page", "page_head"] = "constant"

    def __post_init__(self):
        require(self.dtype in _BYTES and _positive(self.group_size), "invalid KV codec or group size")
        require(self.scale_kind in ("constant", "head", "page", "page_head"), "invalid scale kind")
        require(all(math.isfinite(s) and s > 0 for s in (self.k_scale, self.v_scale)),
                "expected positive finite KV scales")

    @property
    def bytes_per_elem(self) -> float:
        return _BYTES[self.dtype]


def fp8_e4m3fn_codec(k_scale: float = 1. / 16, v_scale: float = 1. / 32,
                     group_size: int = 1) -> KVCodec:
    return KVCodec("fp8_e4m3fn", k_scale, v_scale, group_size)


@dataclass(frozen=True, slots=True)
class Disjoint:
    k_plane: LayoutView | None
    v_plane: LayoutView | None
    is_aliased = False

    def effective_k_v_planes(self):
        return self.k_plane, self.v_plane

    def kv_bytes_per_token(self, d_k: int, d_v: int, codec: KVCodec) -> float:
        return (d_k + d_v) * codec.bytes_per_elem


@dataclass(frozen=True, slots=True)
class ConcatAliased:
    """K concatenates latent and rotary coordinates. V reuses a slice of the latent."""
    latent_plane: LayoutView | None
    k_rope_plane: LayoutView | None
    d_v: int
    latent_v_offset: int = 0
    is_aliased = True

    def __post_init__(self):
        require(_positive(self.d_v) and _nonnegative(self.latent_v_offset), "invalid latent slice")

    def effective_k_v_planes(self):
        return (self.latent_plane, self.k_rope_plane), self.latent_plane

    def kv_bytes_per_token(self, d_k: int, d_v: int, codec: KVCodec) -> float:
        return d_k * codec.bytes_per_elem


KVSource = Disjoint | ConcatAliased


@dataclass(frozen=True, slots=True)
class PagedKV:
    block_size: int
    physical_blocks: int
    table: LayoutView | None = None
    order: Literal["PSHD", "PHSD"] = "PSHD"

    def __post_init__(self):
        require(_positive(self.block_size, self.physical_blocks) and self.order in ("PSHD", "PHSD"),
                "invalid paged KV layout")

    def paged_address(self, physical_page: int, within: int, kv_head: int, d: int, *,
                      h_kv: int, head_dim: int) -> int:
        """Element offset after the caller has resolved the logical page through the table."""
        require(_positive(h_kv, head_dim) and _nonnegative(physical_page, within, kv_head, d)
                and physical_page < self.physical_blocks and within < self.block_size
                and kv_head < h_kv and d < head_dim, "paged KV coordinate out of bounds")
        if self.order == "PSHD":
            row = (physical_page * self.block_size + within) * h_kv + kv_head
        else:
            row = (physical_page * h_kv + kv_head) * self.block_size + within
        return row * head_dim + d


@dataclass(frozen=True, slots=True)
class DecodeControls:
    """Runtime bindings. None of these addresses specializes a kernel."""
    plen_ptr: int | None = None
    slen_ptr: int | None = None
    pos_ptr: int | None = None
    tree_ptr: int | None = None
    active_m_ptr: int | None = None
    block_table_ptr: int | None = None
    suffix_committed_ptr: int | None = None


@dataclass(frozen=True, slots=True)
class GQAFlashDecodeIR:
    batch: int
    m_tokens: int
    h_kv: int
    group_size: int
    d_k: int
    d_v: int
    kv_source: KVSource
    kv_codec: KVCodec
    paged_kv: PagedKV | None = None
    window: int = 0
    ring_capacity: int = 0
    sink: float | LayoutView | None = None
    n_sink_tokens: int = 0
    gate: LayoutView | bool | None = None
    prefix_plan: Any | None = None
    capacity: int = 0
    q_dtype: str = "fp32"
    out_dtype: str = "fp32"
    layout: Literal["BSHD", "BHSD", "paged"] = "BSHD"
    logit_scale: float | None = None
    g_tile: int | None = None

    def __post_init__(self):
        verify_gqa_flash_decode_ir(self)

    @property
    def h_q(self) -> int:
        return self.h_kv * self.group_size

    @property
    def effective_logit_scale(self) -> float:
        return 1. / math.sqrt(self.d_k) if self.logit_scale is None else self.logit_scale

    @property
    def regime(self) -> Literal["simt_subwarp", "tensor_core"]:
        """Intermediate groups of 9–15 rows also use the matrix path."""
        if self.m_tokens * self.group_size <= 8 and self.d_k <= 256:
            return "simt_subwarp"
        return "tensor_core"

    def recommended_g_cta(self) -> tuple[int, int]:
        """All head groups within this CTA share one staged KV tile."""
        width = 4 if self.regime == "simt_subwarp" else 16
        g = self.g_tile or min(width, self.group_size)
        if g == 5:
            g = 4
        return g, math.ceil(self.group_size / g)


def verify_gqa_flash_decode_ir(ir: GQAFlashDecodeIR) -> None:
    require(_positive(ir.batch, ir.m_tokens, ir.h_kv, ir.group_size, ir.d_k, ir.d_v),
            "expected positive decode dimensions")
    require(isinstance(ir.kv_source, KVSource) and isinstance(ir.kv_codec, KVCodec),
            "invalid KV source or codec")
    if isinstance(ir.kv_source, ConcatAliased):
        require(ir.kv_source.d_v == ir.d_v and ir.kv_source.latent_v_offset + ir.d_v <= ir.d_k,
                "latent value slice exceeds key or has wrong width")
    require(ir.g_tile is None or (type(ir.g_tile) is int and ir.g_tile in (1, 2, 4, 8)),
            "expected g_tile in (1, 2, 4, 8)")
    require(_nonnegative(ir.window, ir.ring_capacity, ir.n_sink_tokens, ir.capacity),
            "invalid decode lengths")
    require(ir.layout in ("BSHD", "BHSD", "paged") and (ir.layout == "paged") == (ir.paged_kv is not None),
            "layout and paged KV must agree")
    require(math.isfinite(ir.effective_logit_scale) and ir.effective_logit_scale > 0,
            "expected positive finite logit scale")


@dataclass(frozen=True, slots=True)
class DecodeResources:
    n_cu: int
    occ_target: int
    l2_bytes: int
    dram_gbps: float
    l2_gbps: float
    l_min: int = 64
    s_cap: int = 32
    tau_cta_us: float = 0.
    tau_merge_us: float = 3.5
    partial_record_bytes: int = 0
    occ_bw_sat: int | None = None
    tau_per_cta_us: float = 0.
    l2_scale: float = .5
    arch: str = ""
    threads_per_cta: int = 128
    driver_l2_bytes: int | None = None
    driver_n_cu: int | None = None
    occ_actual: int | None = None
    calibrated_splits: tuple[int, ...] = ()

    def __post_init__(self):
        require(_positive(self.n_cu, self.occ_target, self.l2_bytes, self.l_min, self.s_cap,
                          self.threads_per_cta), "invalid decode resources")
        require(all(x is None or _positive(x) for x in (
            self.occ_bw_sat, self.driver_n_cu, self.driver_l2_bytes, self.occ_actual)),
            "invalid live resources or saturation occupancy")
        require(all(math.isfinite(x) and x > 0 for x in (self.dram_gbps, self.l2_gbps))
                and 0 < self.l2_scale <= 2., "invalid bandwidth or L2 scale")
        require(_nonnegative(self.partial_record_bytes) and all(math.isfinite(x) and x >= 0
                for x in (self.tau_cta_us, self.tau_merge_us, self.tau_per_cta_us)),
                "invalid partial size or scheduling overhead")

    def with_driver_overrides(self, *, driver_l2_bytes=None, driver_n_cu=None,
                              occ_actual=None) -> DecodeResources:
        return replace(self, driver_l2_bytes=self.driver_l2_bytes if driver_l2_bytes is None else driver_l2_bytes,
                       driver_n_cu=self.driver_n_cu if driver_n_cu is None else driver_n_cu,
                       occ_actual=self.occ_actual if occ_actual is None else occ_actual)

    @property
    def effective_n_cu(self) -> int:
        return self.driver_n_cu or self.n_cu

    @property
    def effective_occ(self) -> int:
        return self.occ_actual or self.occ_target

    @property
    def effective_l2_bytes(self) -> int:
        return self.driver_l2_bytes or self.l2_bytes

    @property
    def effective_occ_bw_sat(self) -> int:
        return min(self.effective_occ, self.occ_bw_sat or self.effective_occ)


_LIVE_SPLITS = (1, 2, 3, 4, 8, 16)


def l4_resources() -> DecodeResources:
    return DecodeResources(58, 4, 50_331_648, 240., 1800., occ_bw_sat=2, s_cap=16,
                           tau_cta_us=2., tau_per_cta_us=.05, arch="sm_89", calibrated_splits=_LIVE_SPLITS)


def b300_mig_resources() -> DecodeResources:
    return DecodeResources(18, 4, 15_859_712, 1100., 4500., occ_bw_sat=4, s_cap=16,
                           tau_cta_us=.5, tau_merge_us=3., arch="sm_103a", calibrated_splits=_LIVE_SPLITS)


def mi300x_resources(threads_per_cta: int = 512) -> DecodeResources:
    return DecodeResources(304, 2 if threads_per_cta >= 512 else 4, 268_435_456, 4200., 12000.,
                           l_min=128, s_cap=64, tau_cta_us=1., tau_merge_us=4.,
                           arch="gfx942", threads_per_cta=threads_per_cta)


DECODE_RESOURCE_PROFILES = {p.arch: p for p in (l4_resources(), b300_mig_resources(), mi300x_resources())}


@dataclass(frozen=True, slots=True)
class SplitKVSchedule:
    split_k: int
    g_cta: int
    route: Literal["direct", "split", "cascade", "fallback"]
    merge_order: Literal["ascending"] = "ascending"
    workspace_bytes: int = 0
    direct_write: bool = False
    complete_row_owned_by_one_cta: bool = True
    head_groups_per_cta: int = 1
    n0: int = 0
    c_wave: int = 0
    waves: int = 0
    phi: float = 1.
    estimated_us: float = 0.

    def __post_init__(self):
        require(_positive(self.split_k, self.g_cta, self.head_groups_per_cta) and self.g_cta != 5
                and _nonnegative(self.workspace_bytes), "invalid split or head tile or workspace")
        require(self.route in ("direct", "split", "cascade", "fallback")
                and self.merge_order == "ascending", "invalid route or merge order")
        expected_direct = self.complete_row_owned_by_one_cta and self.split_k == 1 and self.route == "direct"
        require(self.direct_write == expected_direct, "direct write requires complete row ownership")
        if self.route == "direct":
            require(self.direct_write and self.workspace_bytes == 0, "direct decode must be workspace-free")
        if self.route == "cascade":
            require(not self.direct_write and self.workspace_bytes > 0, "cascade needs prefix workspace")


def compile_cache_key(ir: GQAFlashDecodeIR, schedule: SplitKVSchedule, *, arch: str,
                      controls: DecodeControls | None = None, abi_version: int = 1) -> str:
    """Hash only static specialization fields. Runtime controls are deliberately unused."""
    page = ir.paged_kv
    metadata = dict(
        arch=arch, abi_version=abi_version, q_dtype=ir.q_dtype, out_dtype=ir.out_dtype,
        kv_codec=asdict(ir.kv_codec), d_k=ir.d_k, d_v=ir.d_v, h_kv=ir.h_kv,
        group_size=ir.group_size, layout=ir.layout, paged_block_size=page.block_size if page else None,
        paged_order=page.order if page else None, is_aliased=ir.kv_source.is_aliased,
        latent_v_offset=getattr(ir.kv_source, "latent_v_offset", 0), window=ir.window > 0,
        ring_capacity=ir.ring_capacity > 0, has_sink=ir.sink is not None, n_sink_tokens=ir.n_sink_tokens,
        has_gate=ir.gate is not None and ir.gate is not False, split_k=schedule.split_k,
        g_cta=schedule.g_cta, route=schedule.route, merge_order=schedule.merge_order,
        direct_write=schedule.direct_write)
    prefix = ir.prefix_plan
    if prefix is not None:
        metadata.update(
            prefix_abi_version=prefix.abi_version, prefix_mode=prefix.mode,
            prefix_splits=prefix.splits, prefix_q_macro=prefix.q_macro,
            prefix_bucket_m=prefix.bucket_m, prefix_batch_size=prefix.batch_size,
            prefix_capacity=prefix.prefix, prefix_suffix_capacity=prefix.suffix_len,
            prefix_cascade_levels=prefix.cascade_levels,
            prefix_bands=[asdict(band) for band in prefix.bands],
            prefix_canon_lo=prefix.canon_lo, prefix_window=prefix.window or 0,
            prefix_policy=(prefix.policy.kernel_path, prefix.policy.workload) if prefix.policy else None)
    return sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def select_split_kv(ir: GQAFlashDecodeIR, resources: DecodeResources, *, ctx: int | None = None,
                    candidate_splits: Sequence[int] | None = None, page_size: int = 1,
                    s_cta: int = 1, cascade_prefix_bytes: int = 0) -> SplitKVSchedule:
    """Price KV reads, underfilled waves and the FP32 partial write/read round trip.

    Calibrated profiles default to the measured split domain. Pass range(1, s_cap + 1)
    to extrapolate to unmeasured splits. Other profiles enumerate all legal integers.
    """
    verify_gqa_flash_decode_ir(ir)
    length = ir.capacity if ctx is None else ctx
    require(_positive(length, page_size, s_cta) and _nonnegative(cascade_prefix_bytes),
            "invalid decode context, split alignment or prefix size")
    c_wave = resources.effective_occ * resources.effective_n_cu
    c_sat = resources.effective_occ_bw_sat * resources.effective_n_cu
    g_cta, groups = ir.recommended_g_cta()
    n0 = ir.batch * ir.h_kv * math.ceil(ir.m_tokens * ir.group_size / (g_cta * groups))
    l_min = max(math.lcm(page_size, s_cta), resources.l_min)
    s_max = min(resources.s_cap, max(1, length // l_min))
    if candidate_splits is None:
        candidate_splits = resources.calibrated_splits or range(1, s_max + 1)
    candidates = [s for s in candidate_splits if _positive(s) and s <= s_max] or [1]
    prefix = ir.prefix_plan
    mode = getattr(prefix, "mode", "")
    if mode in ("single_cta_tree", "two_stage_cascade") and hasattr(prefix, "splits"):
        # The tree has already fixed the prefix grid and the suffix merge loop.
        candidates = [prefix.splits]

    def transfer_us(nbytes):
        hit = math.exp(-nbytes / (resources.l2_scale * resources.effective_l2_bytes))
        gbps = hit * resources.l2_gbps + (1. - hit) * resources.dram_gbps
        return nbytes / (gbps * 1e9) * 1e6

    token_bytes = ir.kv_source.kv_bytes_per_token(ir.d_k, ir.d_v, ir.kv_codec)
    read_us = transfer_us(ir.batch * ir.h_kv * length * token_bytes)
    # gfx942 stores peak and mass in a full float4 before the value vectors.
    record = resources.partial_record_bytes or 4 * (ir.d_v + (4 if resources.arch == "gfx942" else 2))
    partial_bytes = ir.batch * ir.m_tokens * ir.h_q * record

    def evaluate(s):
        n_cta = n0 * s
        full, tail = divmod(n_cta, c_wave)
        waves = full + bool(tail)
        # A short final wave can saturate bandwidth before filling all CTA slots.
        effective = full * c_wave + (max(tail, c_sat) if tail else 0)
        cost = effective / n_cta * read_us + waves * resources.tau_cta_us + n_cta * resources.tau_per_cta_us
        if s > 1:
            cost += resources.tau_merge_us + 2 * transfer_us(s * partial_bytes)
        return cost, s, waves, waves * c_wave / n_cta

    cost, best, waves, phi = min(map(evaluate, candidates))
    prefix_bytes = max(cascade_prefix_bytes, int(getattr(prefix, "prefix_partial_bytes", 0)))
    if mode == "two_stage_cascade" and hasattr(prefix, "bucket_m"):
        rows = prefix.batch_size * prefix.bucket_m * prefix.n_heads
        levels = max(1, getattr(prefix, "cascade_levels", 2) - 1)
        pad = 4 if getattr(prefix, "abi_version", 2) >= 3 else 2
        prefix_bytes = max(prefix_bytes, levels * rows * prefix.splits * (prefix.head_dim + pad) * 4)
    cascade = (prefix_bytes > 0 or mode == "two_stage_cascade"
               or getattr(prefix, "uses_two_stage", False) or getattr(prefix, "route", "") == "two_stage")
    if cascade:
        route = "cascade"
        workspace = prefix_bytes or best * partial_bytes
    elif best == 1:
        route, workspace = "direct", 0
    else:
        route, workspace = "split", best * partial_bytes
    return SplitKVSchedule(best, g_cta, route, workspace_bytes=workspace, direct_write=route == "direct",
                           complete_row_owned_by_one_cta=route == "direct", head_groups_per_cta=groups,
                           n0=n0, c_wave=c_wave, waves=waves, phi=phi, estimated_us=cost)


@dataclass(frozen=True, slots=True)
class OnlineLSEState:
    """Natural-log peak, relative mass and unnormalized weighted value."""
    m: np.ndarray | float
    l: np.ndarray | float
    u: np.ndarray


def lse_identity(d_v: int, dtype=np.float32) -> OnlineLSEState:
    return OnlineLSEState(dtype(-np.inf), dtype(0.), np.zeros(d_v, dtype=dtype))


def canonicalize_state(state: OnlineLSEState) -> OnlineLSEState:
    empty = np.asarray(state.l) == 0
    return OnlineLSEState(np.where(empty, -np.inf, state.m), np.where(empty, 0., state.l),
                          np.where(empty[..., None], 0., state.u))


def _exp(x, fast):
    if fast:
        return np.exp2(x * np.float32(math.log2(math.e)))
    return np.exp(x)


def combine_states(a: OnlineLSEState, b: OnlineLSEState, *, fast_exp: bool = False) -> OnlineLSEState:
    """Combine one row or batches of rows, masking empty states before subtraction."""
    a, b = canonicalize_state(a), canonicalize_state(b)
    peak = np.maximum(a.m, b.m)

    def weight(state):
        delta = np.full_like(peak, -np.inf)
        np.subtract(state.m, peak, out=delta, where=state.l != 0)
        return _exp(delta, fast_exp)

    wa, wb = weight(a), weight(b)
    return OnlineLSEState(peak, wa * a.l + wb * b.l,
                          wa[..., None] * a.u + wb[..., None] * b.u)


def merge_partials_ascending(partials: Sequence[OnlineLSEState], *, sink_logit: float | None = None,
                             gate: np.ndarray | None = None, fast_exp: bool = False,
                             dtype=np.float32) -> tuple[np.ndarray, float]:
    """Finalize one output row. A virtual sink contributes mass exactly once."""
    require(len(partials) > 0, "expected at least one partial")
    state = canonicalize_state(partials[0])
    for partial in partials[1:]:
        state = combine_states(state, partial, fast_exp=fast_exp)
    if sink_logit is not None:
        require(math.isfinite(sink_logit), "expected finite sink logit")
    if state.l == 0:
        # A sink-only row still has no value contribution, even with a negative gate.
        return np.zeros_like(state.u, dtype=dtype), -math.inf if sink_logit is None else float(sink_logit)
    if sink_logit is not None:
        sink = OnlineLSEState(dtype(sink_logit), dtype(1.), np.zeros_like(state.u))
        state = combine_states(state, sink, fast_exp=fast_exp)
    y = np.asarray(state.u / state.l, dtype=dtype)
    if gate is not None:
        y *= gate
    return y, float(state.m + np.log(state.l))


def _partial(scores, values, fast_exp):
    """Fold consecutive tiles into a bounded FP32 online state."""
    state = lse_identity(values.shape[-1])
    for i in range(0, len(scores), 64):
        tile = scores[i:i+64]
        peak = tile.max()
        weights = _exp(tile - peak, fast_exp)
        block = OnlineLSEState(peak, weights.sum(), weights @ values[i:i+64])
        state = combine_states(state, block, fast_exp=fast_exp)
    return state


def _decode_arrays(q, k, v, aliased_v, d_v, dtype):
    """Normalize to [batch, tokens, heads, dim] and remember the original query shape."""
    q, k = np.asarray(q, dtype), np.asarray(k, dtype)
    if aliased_v:
        require(_positive(d_v) and d_v <= k.shape[-1], "expected an aliased value width")
        v = k[..., :d_v]
    else:
        v = np.asarray(v, dtype)
    require(k.ndim in (2, 3, 4) and k.ndim == v.ndim and k.shape[:-1] == v.shape[:-1]
            and (d_v is None or v.shape[-1] == d_v), "invalid KV shape")
    shape = q.shape[:-1] + (v.shape[-1],)
    if k.ndim == 2:
        # A single shared KV stream accepts a query vector or a matrix of token rows.
        if q.ndim == 2:
            q = q[:, None, :]
        k, v = k[:, None, :], v[:, None, :]
    if k.ndim == 3:
        k, v = k[None], v[None]
        q = q.reshape((1,) * (4 - q.ndim) + q.shape)
    elif q.ndim == 3:
        q = q[:, None]
    require(q.ndim == 4 and q.shape[0] == k.shape[0] and q.shape[-1] == k.shape[-1]
            and k.shape[2] > 0 and q.shape[2] % k.shape[2] == 0, "invalid grouped query shape")
    return q, k, v, shape


def _decode(q, k, v, *, split_k, logit_scale, positions, seq_len, window, ring_capacity,
            n_sink_tokens, sink_logit, gate, aliased_v, d_v, fast_exp=False, score_range=None):
    dtype = np.float64 if split_k is None else np.float32
    q, k, v, shape = _decode_arrays(q, k, v, aliased_v, d_v, dtype)
    batch, tokens, heads, width = q.shape
    group = heads // k.shape[2]
    scale = dtype(1 / math.sqrt(width) if logit_scale is None else logit_scale)
    require(_nonnegative(window, ring_capacity, n_sink_tokens) and ring_capacity <= k.shape[1],
            "invalid visibility controls")
    require(sink_logit is None or math.isfinite(sink_logit), "expected finite sink logit")
    lengths = np.asarray(k.shape[1] if seq_len is None else seq_len)
    if lengths.shape == (batch,):
        lengths = lengths[:, None]
    lengths = np.broadcast_to(lengths, (batch, tokens))
    require(np.all(lengths >= 0) and (ring_capacity or np.all(lengths <= k.shape[1])),
            "invalid sequence length")
    if positions is None:
        positions = lengths - 1
    elif tokens == 1 and np.shape(positions) == (batch,):
        positions = np.asarray(positions)[:, None]
    positions = np.broadcast_to(positions, (batch, tokens))
    out = np.zeros((*q.shape[:-1], v.shape[-1]), dtype=dtype)
    if gate is not None:
        gate = np.broadcast_to(np.asarray(gate, dtype), shape).reshape(out.shape)
    for b, m in np.ndindex(batch, tokens):
        pos = int(positions[b, m])
        end = max(0, min(int(lengths[b, m]), pos + 1))
        begin = min(end, max(0, pos + 1 - window)) if window else 0
        # Filter in logical time, unioning any pinned prefix without duplicating overlap.
        visible = np.concatenate((np.arange(min(begin, n_sink_tokens)), np.arange(begin, end)))
        if ring_capacity:
            visible %= ring_capacity
        for h in range(heads):
            kh = h // group
            keys, values = k[b, visible, kh], v[b, visible, kh]
            scores = (keys @ q[b, m, h]) * scale
            if score_range is not None:
                score_range.append(float(np.max(np.abs(scores), initial=0.)))
            row_gate = None if gate is None else gate[b, m, h]
            if split_k is None:
                if not len(scores):
                    continue
                # Independent dense FP64 softmax with an optional zero-valued key.
                logits = scores if sink_logit is None else np.append(scores, sink_logit)
                weights = np.exp(logits - logits.max())
                y = (weights[:len(scores)] @ values) / weights.sum()
                out[b, m, h] = y if row_gate is None else y * row_gate
            else:
                length = len(scores)
                partials = []
                for s in range(split_k):
                    lo, hi = length * s // split_k, length * (s + 1) // split_k
                    partials.append(_partial(scores[lo:hi], values[lo:hi], fast_exp))
                out[b, m, h], _ = merge_partials_ascending(
                    partials, sink_logit=sink_logit, gate=row_gate, fast_exp=fast_exp)
    return out.reshape(shape)


def flash_decode_reference_fp64(q, k, v, *, logit_scale=None, positions=None, seq_len=None,
                                window=0, ring_capacity=0, n_sink_tokens=0, sink_logit=None,
                                gate=None, aliased_v=False, d_v=None) -> np.ndarray:
    """Dense FP64 oracle. Q is [B,M,H,D], K/V are [B,L,KV,D], or omit batch/heads.

    Positions default to the last live token. Gates are post-normalization multipliers.
    """
    return _decode(q, k, v, split_k=None, logit_scale=logit_scale, positions=positions,
                   seq_len=seq_len, window=window, ring_capacity=ring_capacity,
                   n_sink_tokens=n_sink_tokens, sink_logit=sink_logit, gate=gate,
                   aliased_v=aliased_v, d_v=d_v)


def flash_decode_split_fp32(q, k, v, *, split_k=1, logit_scale=None, positions=None, seq_len=None,
                            window=0, ring_capacity=0, n_sink_tokens=0, sink_logit=None,
                            gate=None, aliased_v=False, d_v=None, fast_exp=False) -> np.ndarray:
    """Simulate FP32 split decode in the same layouts as the FP64 oracle."""
    require(_positive(split_k), "expected positive split count")
    return _decode(q, k, v, split_k=split_k, logit_scale=logit_scale, positions=positions,
                   seq_len=seq_len, window=window, ring_capacity=ring_capacity,
                   n_sink_tokens=n_sink_tokens, sink_logit=sink_logit, gate=gate,
                   aliased_v=aliased_v, d_v=d_v, fast_exp=fast_exp)


@dataclass(frozen=True, slots=True)
class NumericContractResult:
    passed: bool
    tier0_pass: bool
    tier1_pass: bool
    tier2_pass: bool
    positivity_pass: bool
    max_abs_err: float
    max_bound_ratio: float
    max_ulp: int
    p999_ulp: float
    cancellation_max_err: float
    positivity_drift_over_kappa: float
    bit_diffs: int
    details: dict[str, Any]


def _ordered_bf16(x):
    """Signed magnitudes in BF16 units give both zeros the same origin."""
    raw = bf16_fence_np(x).view(np.uint32) >> np.uint32(16)
    magnitude = (raw & 0x7fff).astype(np.int32)
    return np.where(raw & 0x8000, -magnitude, magnitude)


def _max_abs(x):
    return float(np.max(np.abs(np.asarray(x, np.float64)), initial=0.))


def check_tier0_1_2_numeric_contract(y_test, y_ref_fp64, scores_visible, v_visible, *,
                                     y_repeat=None, y_bf16=None, fast_exp=False, bf16_kv=False,
                                     empty_rows=None, positivity_check=None) -> NumericContractResult:
    """Check exact row invariants, condition-scaled FP32 error and optional BF16 fences."""
    y, ref = np.asarray(y_test, np.float32), np.asarray(y_ref_fp64, np.float64)
    require(y.shape == ref.shape, "output shape mismatch")
    bit_diffs = 0
    if y_repeat is not None:
        repeat = np.asarray(y_repeat, np.float32)
        require(repeat.shape == y.shape, "repeat shape mismatch")
        bit_diffs = int(np.count_nonzero(y.view(np.uint32) != repeat.view(np.uint32)))
    finite = bool(np.isfinite(y).all() and np.isfinite(ref).all())
    empty_ok = True
    if empty_rows is not None:
        empty = y[empty_rows]
        empty_ok = bool(np.all(empty == 0) and not np.any(np.signbit(empty)))
    tier0 = finite and empty_ok and bit_diffs == 0

    kappa = max(1., _max_abs(scores_visible))
    vmax = max(1., _max_abs(v_visible))
    eps_abs, eps_rel = (2e-6, 1e-5) if fast_exp else (5e-7, 2e-6)
    bound = eps_abs * kappa * vmax + eps_rel * np.abs(ref)
    error = np.abs(y - ref)
    ratio = _max_abs(error / bound)
    tier1 = ratio <= 1.

    tier2 = True
    max_ulp, p999, cancellation = 0, 0., 0.
    if y_bf16 is not None:
        rounded = np.asarray(y_bf16)
        require(rounded.shape == y.shape, "BF16 shape mismatch")
        if rounded.dtype == np.uint16:
            rounded = (rounded.astype(np.uint32) << np.uint32(16)).view(np.float32)
        else:
            rounded = bf16_fence_np(rounded)
        mask = np.abs(ref) >= 1e-3 * vmax
        distances = np.abs(_ordered_bf16(rounded[mask]) - _ordered_bf16(ref[mask]))
        max_ulp = int(distances.max(initial=0))
        p999 = float(np.percentile(distances, 99.9)) if distances.size else 0.
        cancellation = _max_abs(rounded[~mask] - ref[~mask])
        tier2 = bool(np.isfinite(rounded).all() and p999 <= 1 and max_ulp <= (2 if bf16_kv else 1)
                     and cancellation <= 8e-6 * vmax)

    drift = 0.
    if positivity_check is not None:
        one, many, condition = positivity_check
        require(np.shape(one) == np.shape(many), "positivity shape mismatch")
        drift = _max_abs(np.asarray(one, np.float64) - np.asarray(many, np.float64)) / max(1., condition)
    positive = bool(drift <= 1e-5)
    return NumericContractResult(
        tier0 and tier1 and tier2 and positive, tier0, tier1, tier2, positive,
        _max_abs(error), ratio, max_ulp, p999, cancellation, float(drift), bit_diffs,
        dict(kappa_x=kappa, v_max=vmax, finite=finite, empty_positive_zero=empty_ok))


def check_positivity_discriminator(q, k, *, split_k=16, seed=0, d_v=None, fast_exp=False,
                                   logit_scale=None, positions=None, seq_len=None, window=0,
                                   ring_capacity=0, n_sink_tokens=0, sink_logit=None,
                                   gate=None) -> NumericContractResult:
    """Use positive values to expose drift that cancellation could otherwise conceal."""
    shape = np.shape(k)
    width = shape[-1] if d_v is None else d_v
    v = np.random.default_rng(seed).uniform(.5, 1.5, (*shape[:-1], width)).astype(np.float32)
    options = dict(logit_scale=logit_scale, positions=positions, seq_len=seq_len, window=window,
                   ring_capacity=ring_capacity, n_sink_tokens=n_sink_tokens, sink_logit=sink_logit,
                   gate=gate, aliased_v=False, d_v=width)
    peaks = []
    ref = _decode(q, k, v, split_k=None, score_range=peaks, **options)
    one = flash_decode_split_fp32(q, k, v, fast_exp=fast_exp, **options)
    many = flash_decode_split_fp32(q, k, v, split_k=split_k, fast_exp=fast_exp, **options)
    return check_tier0_1_2_numeric_contract(
        many, ref, peaks, v, fast_exp=fast_exp, positivity_check=(one, many, max(peaks, default=1.)))
