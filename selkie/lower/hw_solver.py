"""Static matrix lowering from measured compute, memory and launch constraints."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from enum import Enum
from hashlib import sha256
import json
from math import ceil, gcd, isfinite, lcm, log1p, prod
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from ..representation_contracts import Q4LaunchV1
    from .batch_regime_solver import BackendCaps, RegimePlan, RegimeQuery
    from .launch_geometry import LaunchGeometryV1

from .._schedule import Schedule
from ..contracts import OrderPolicy
from ..hw_knowledge import (EngineLink, EngineSpec, FabricSpec, HardwareKnowledge,
                            PlatformKnowledge, StagingLaw, _flags, _ints, _numbers)
from ..ir import ModelSpec, WeightSpec
try:
    from ..representation_contracts import CachePolicy, TranslationHierarchy
except ModuleNotFoundError as _err:
    if _err.name != "selkie.representation_contracts":
        raise
    CachePolicy = TranslationHierarchy = None
from ..model_sim import (_FAMILY, _tensor_bytes, _weight_codec, codec_bytes_per_elem,
                         state_slot_bytes, weight_nbytes, weight_pack_bytes)
from ..sim import (GuardrailReport, HeteroBoundary, HeteroOp, HeteroProgram, HeteroRegion,
                   _SyncCosts, _chain_layers, _concat_spills, _handoff_us, _platform_timeline,
                   _reuse_bytes, _scratchpad_capacity, _swizzle_fits, _tile_aligned,
                   _tile_quanta, chain_cout_shards, pool_supports_op, predict_chain_region,
                   predict_column_shard, predict_pool_op, simulate_heterogeneous)
from ..target import (PhysicalCalibrationOverlay, SkuFingerprint, SkuFingerprintMismatch,
                      TargetProfile, apply_tier_b_overlay, directional_memory_us)
from .contraction_ir import CoissueMode, uses_mpp
from .gqa_flash_decode import DecodeResources, select_split_kv
from .io_floor import expected_active_experts
from .physical_pricing import SplitCostOverlay, SplitKCost, evaluate_split_k_cost
try:
    from .w69a_representation import (EpochStream, beats_baseline, enumerate_q4_launches,
                                      price_coupled_epoch, select_q4_launch, stream_hint, translation_matches)
except ModuleNotFoundError as _err:
    if _err.name not in ("selkie.lower.w69a_representation", "selkie.representation_contracts"):
        raise
    EpochStream = beats_baseline = enumerate_q4_launches = price_coupled_epoch = None
    select_q4_launch = stream_hint = translation_matches = None

__all__ = (
    "AttentionTilingPlan", "CommandBufferModePlan", "HardwareLoweringPlan", "MoeDispatchPlan",
    "SpatialOverlapPlan", "SuperpageArenaDecision", "UnpackDecision", "WorkloadQuery",
    "SyncEdgeQuery", "SyncStrategy", "SyncStrategyDecision",
    "enumerate_sync_strategies", "select_sync_strategy",
    "check_hardware_guardrails", "select_attention_splits", "select_attention_tiling",
    "live_decode_resources", "select_split_kv",
    "select_command_buffer_mode", "select_moe_dispatch", "select_spatial_overlap",
    "select_superpage_arena", "select_unpack_mode", "solve_hardware_plan",
    "HeterogeneousPlan", "extract_hetero_ops", "partition_heterogeneous", "plan_heterogeneous",
    "enumerate_hardware_plans", "solve_launch_geometry_v1", "solve_contraction_plan",
    "SplitKCost", "evaluate_split_k_cost", "coissue_overlap_frac",
)


class SyncStrategy(Enum):
    NONE_CONCURRENT = "none_concurrent"
    SINGLE_TG_SRAM_CHAIN = "single_tg_sram_chain"
    LTW_CONTINUATION = "ltw_continuation"
    PDL_OVERLAP = "pdl_overlap"
    DEVICE_BARRIER = "device_barrier"


@dataclass(frozen=True, slots=True)
class SyncEdgeQuery:
    """Dependency facts and per-consumer traffic for one proposed fusion."""
    has_raw_or_waw: bool = True
    has_war: bool = False
    combined_bw_gbs: float = 0.0
    consumer_weight_bytes: int = 0
    barriers_saved: int = 1
    consumer_sram_bytes: int = 0
    producer_grid: int = 1
    consumer_grid: int = 1
    fan_in: int = 1
    n_winners: int = 1
    coherent_bytes_per_tg: int = 0
    all_to_all_broadcast: bool = False
    can_fuse_sram_chain: bool = False
    can_fuse_ltw: bool = False
    is_kernel_to_kernel: bool = True
    parallel_consumer_read_us: float = 0.0
    consumer_serial_passes: int = 1

    def __post_init__(self):
        _flags(self.has_raw_or_waw, self.has_war, self.all_to_all_broadcast,
               self.can_fuse_sram_chain, self.can_fuse_ltw, self.is_kernel_to_kernel)
        _numbers(self.combined_bw_gbs, self.parallel_consumer_read_us)
        _ints(self.consumer_grid, self.consumer_serial_passes)
        _ints(self.consumer_weight_bytes, self.barriers_saved, self.consumer_sram_bytes,
              self.producer_grid, self.fan_in, self.n_winners, self.coherent_bytes_per_tg, minimum=0)


@dataclass(frozen=True, slots=True)
class SyncStrategyDecision:
    strategy: SyncStrategy
    estimated_delta_us: float
    w_crit_bytes: int
    rationale: str
    rejected: tuple[str, ...] = ()


def enumerate_sync_strategies(profile_or_hw: TargetProfile | HardwareKnowledge,
                              query: SyncEdgeQuery) -> tuple[SyncStrategyDecision, ...]:
    """Return the device barrier followed by legal, strictly cheaper moves in tie order."""
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    q, sync = query, hw.sync
    costs = _SyncCosts(hw)
    threshold = int(costs.core_gbs * costs.saved_us * 1000.)
    if not q.has_raw_or_waw and not q.has_war:
        delta = -q.barriers_saved * sync.effective_exec_war_drain_us
        if (sync.has_concurrent_epochs
                and q.combined_bw_gbs <= sync.bw_concurrency_cap * hw.memory.main_level().rw_gbs
                and delta < 0.):
            return (SyncStrategyDecision(SyncStrategy.DEVICE_BARRIER, 0., threshold, "Device barrier"),
                    SyncStrategyDecision(SyncStrategy.NONE_CONCURRENT, delta, threshold,
                                         "Independent work fits the bandwidth budget"))
        reason = ("No barrier savings available" if sync.has_concurrent_epochs and delta >= 0.
                  else "Bandwidth budget exceeded" if sync.has_concurrent_epochs
                  else "No concurrent epochs")
        return (SyncStrategyDecision(SyncStrategy.DEVICE_BARRIER, 0., threshold, reason),)

    candidates = []
    rejected = []
    if q.has_raw_or_waw and q.can_fuse_sram_chain:
        if q.all_to_all_broadcast or hw.execution.requires_explicit_staging:
            rejected.append("SRAM chain requires local ownership and direct reads")
        elif q.consumer_sram_bytes > _scratchpad_capacity(hw.memory.scratchpad()):
            rejected.append("SRAM chain exceeds scratchpad capacity")
        else:
            delta = costs.chain_delta(q.consumer_weight_bytes, q.barriers_saved,
                                      q.parallel_consumer_read_us, q.consumer_serial_passes,
                                      q.consumer_grid)
            if delta < 0.:
                candidates.append((delta, SyncStrategy.SINGLE_TG_SRAM_CHAIN,
                                   "Local reads cost less than the displaced work"))
            else:
                rejected.append("SRAM chain read cost exhausts the savings")

    if q.has_raw_or_waw and q.can_fuse_ltw:
        participants = q.n_winners * q.fan_in
        if not sync.has_atomic_ltw:
            rejected.append("Atomic election unavailable")
        elif (q.all_to_all_broadcast or q.fan_in < 2 or q.n_winners < 1
              or q.producer_grid < participants or q.consumer_grid != q.n_winners):
            rejected.append("LTW requires disjoint groups of producers per winner")
        elif participants * q.coherent_bytes_per_tg > costs.coherent_cap:
            rejected.append("G11_LTW_COHERENT_CAP")
        else:
            delta = costs.ltw_delta(q.fan_in, q.n_winners, q.coherent_bytes_per_tg,
                                    q.barriers_saved, q.consumer_weight_bytes,
                                    q.parallel_consumer_read_us, q.consumer_serial_passes)
            if delta < 0.:
                candidates.append((delta, SyncStrategy.LTW_CONTINUATION,
                                   "Winner waves and election cost less than the displaced work"))
            else:
                rejected.append("LTW continuation exhausts the savings")

    if sync.has_pdl and q.is_kernel_to_kernel and sync.pdl_saved_us > 0:
        candidates.append((-sync.pdl_saved_us, SyncStrategy.PDL_OVERLAP,
                           "Dependent kernel launches can overlap"))
    reason = "Device barrier" if candidates else "No legal overlap saves time"
    candidates.insert(0, (0., SyncStrategy.DEVICE_BARRIER, reason))
    return tuple(SyncStrategyDecision(strategy, delta, threshold, reason, tuple(rejected))
                 for delta, strategy, reason in candidates)


def select_sync_strategy(profile_or_hw: TargetProfile | HardwareKnowledge,
                         query: SyncEdgeQuery) -> SyncStrategyDecision:
    """Choose the lowest-cost legal implementation relative to a device barrier."""
    return min(enumerate_sync_strategies(profile_or_hw, query), key=lambda d: d.estimated_delta_us)


DispatchMode = Literal["graphed", "direct", "device"]
STATIC_SPILL_COEFFICIENT = 0.0


def occupancy_penalty(o_ref, o_res):
    """Loss relative to the occupancy already attainable at this grid size."""
    if o_res is None or not o_ref:
        return 0.
    _numbers(o_ref, o_res, maximum=1.)
    return max(0., 1. - min(o_ref, o_res) / o_ref)


def spill_risk(local_bytes):
    if local_bytes is None:
        return 0.
    _numbers(local_bytes)
    return min(1., log1p(local_bytes / 32) / log1p(1024 / 32))


@dataclass(frozen=True, slots=True)
class WorkloadQuery:
    M: int = 8
    N: int = 8192
    K: int = 2304
    ctx: int = 2048
    layers: int = 1
    ops_per_layer: int = 14
    allowed_dtypes: tuple[str, ...] = ("s8", "fp16", "bf16", "fp8", "fp4", "fp32")
    min_acc_bits: int = 16
    packing: Literal["unpacked", "prepacked"] = "unpacked"
    fused_epilogue: bool = True
    split_k_candidates: tuple[int, ...] = (1, 2, 4, 8, 12)
    static_table_bytes: int = 0
    allow_emulated: bool = False
    order: OrderPolicy = OrderPolicy.EXACT
    reuse_k: int = 0
    dispatch_mode: DispatchMode | None = None

    def __post_init__(self):
        if (self.dispatch_mode not in (None, "graphed", "direct", "device")
                or type(self.allowed_dtypes) is not tuple or not self.allowed_dtypes
                or any(type(d) is not str or not d.strip() for d in self.allowed_dtypes)
                or self.packing not in ("unpacked", "prepacked")
                or type(self.fused_epilogue) is not bool or type(self.allow_emulated) is not bool
                or not isinstance(self.order, OrderPolicy)):
            raise ValueError("invalid precision, packing or order policy")
        if (type(self.split_k_candidates) is not tuple or not self.split_k_candidates
                or any(type(v) is not int or v <= 0 for v in (
                    self.M, self.N, self.K, self.ctx, self.layers, self.ops_per_layer,
                    self.min_acc_bits, *self.split_k_candidates))
                or any(type(v) is not int or v < 0 for v in (self.static_table_bytes, self.reuse_k))):
            raise ValueError("invalid matrix dimensions, split factors or working set")


@dataclass(frozen=True, slots=True)
class HardwareLoweringPlan:
    atom_tag: str
    a_dtype: str
    b_dtype: str
    acc_dtype: str
    rejected_emulated: tuple[str, ...]
    staging_mode: Literal["direct_global", "sram_staged", "sram_staged_padded", "vmem_dma_double_buf"]
    pad_bytes: int
    layout: str
    buffers: int
    tile_m: int
    tile_n: int
    tile_k: int
    single_call_k: bool
    simdgroups: int
    ilp: int
    swizzle_group: int
    split_k: int
    sync_mode: Literal["none", "ltw_slab", "two_stage"]
    use_pdl: bool
    use_graph: bool
    use_concurrent_epochs: bool
    use_host_offload: bool
    schedule: Schedule
    guardrails: tuple[tuple[str, bool], ...]
    estimated_op_us: float
    rationale: tuple[tuple[str, float], ...]
    packing: Literal["unpacked", "prepacked"] = "unpacked"
    dynamic_k_in_loop: bool = False
    transpose_mn: bool = False
    hoist_zero_point: bool = False
    coissue_mode: str = "none"
    coissue_overlap_frac: float = 0.0
    cache_policy: str = "default"

    @property
    def namespaced_guardrails(self) -> tuple[tuple[str, bool], ...]:
        """Keep hardware checks distinct from architecture checks in combined reports."""
        return tuple((f"hw.{k}", v) for k, v in self.guardrails)


@dataclass(frozen=True, slots=True)
class MoeDispatchPlan:
    dispatch: Literal["grouped_gemm", "ragged_dot", "pipelined_fused", "independent_routes"]
    precision_mode: str


@dataclass(frozen=True, slots=True)
class CommandBufferModePlan:
    mode: Literal["direct", "indirect_cb"]
    delta_gpu_us: float
    delta_cpu_unhidden_us: float
    delta_host_us: float


def _uses_dma(hw):
    sp = hw.memory.scratchpad()
    return hw.execution.requires_explicit_staging or (
        hw.memory.outer_cache() is None and sp is not None and sp.async_copy)


def select_moe_dispatch(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                        weight_codec: str, group_size: int = 0, m_per_expert: int = 16,
                        fused_epilogue: bool = False, prepacked: bool = False,
                        translation: TranslationHierarchy | None = None, use_coupled_pricing: bool = False,
                        histogram: tuple[int, ...] | None = None, n=4096, k=4096,
                        uncertainty_us=0., min_margin_us=0.) -> MoeDispatchPlan:
    """Choose an expert projection path from staging requirements and matrix rates."""
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    if use_coupled_pricing and translation and not translation_matches(profile_or_hw, translation):
        use_coupled_pricing = False
    if not _uses_dma(hw):
        if use_coupled_pricing and weight_codec == "q4_g64":
            launches = enumerate_q4_launches(m=sum(histogram) if histogram else m_per_expert,
                                             n=n, k=k, bindings_digest="", expert_count=len(histogram or (1,)))
            selected = select_q4_launch(launches, profile_or_hw=hw, histogram=histogram,
                                        translation=translation, uncertainty_us=uncertainty_us,
                                        min_margin_us=min_margin_us)
            return MoeDispatchPlan("grouped_gemm" if selected.grouped else "independent_routes", weight_codec)
        return MoeDispatchPlan("grouped_gemm", weight_codec)
    if not prepacked and not fused_epilogue and weight_codec in ("bf16", "fp8", "s8"):
        return MoeDispatchPlan("ragged_dot", "native")
    precision = weight_codec
    if weight_codec in ("q4_g64", "nvfp4"):
        group_size = group_size or (64 if weight_codec == "q4_g64" else 16)
        atoms = [a for a in hw.atoms if "scratchpad" in a.operand_spaces and a.atom_k > 1]
        mxu_k = max((a.atom_k for a in atoms), default=1)
        # Short scale groups need a rescale inside a physical K issue. Small
        # expert batches also fail to amortize activation quantization.
        precision = "w4a16"
        if not prepacked and group_size >= mxu_k and (use_coupled_pricing or m_per_expert >= 97):
            native = [a for a in atoms if not a.is_emulated]
            integer = max((a.sustained_tops for a in native if a.a_dtype == "s8"), default=0.)
            wider = max((a.sustained_tops for a in native if a.a_bits > 8), default=0.)
            if use_coupled_pricing and integer > wider > 0:
                ops = 2 * m_per_expert * n * k
                weights = ceil(n * k * (.5 + 4 / group_size))
                x = m_per_expert * k
                def projection(rate, width):
                    return price_coupled_epoch(hw, translation=translation, m_flight=hw.execution.cores,
                        streams=(EpochStream(weights, compulsory_bytes=weights),
                                 EpochStream(width * x, compulsory_bytes=width * x)),
                        compute_us=ops / (rate * 1e6), overlap=.8)
                base, quant = projection(wider, 2), projection(integer, 1)
                pack = hw.sync.issue_us + 3 * x / (1000 * hw.memory.main_level().read_gbs)
                if not quant.cliff_guard and beats_baseline(quant.estimated_us + pack, base.estimated_us,
                        uncertainty_us=uncertainty_us, min_margin_us=min_margin_us):
                    precision = "w4a8"
            elif not use_coupled_pricing and integer > wider:
                precision = "w4a8"
    return MoeDispatchPlan("pipelined_fused", precision)


def live_decode_resources(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                          driver_l2_bytes=None, driver_n_cu=None, occ_actual=None,
                          threads_per_cta=128) -> DecodeResources:
    """Use the outer cache and main memory read rates, with per-launch driver facts."""
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    cache, main = hw.memory.outer_cache(), hw.memory.main_level()
    if type(threads_per_cta) is not int or threads_per_cta <= 0:
        raise ValueError("expected positive threads_per_cta")

    def live(field, override):
        if override is not None:
            return override
        for source in (profile_or_hw, hw, hw.execution, cache):
            value = getattr(source, field, None)
            if value is not None:
                return value
        return None

    # Without a cache both sides of the bandwidth interpolation use the main rate.
    return DecodeResources(
        n_cu=hw.execution.cores, occ_target=max(1, min(4, hw.execution.max_threads_per_core // threads_per_cta)),
        l2_bytes=cache.full_hit_bytes if cache else 1, dram_gbps=main.read_gbs,
        l2_gbps=cache.read_gbs if cache else main.read_gbs, threads_per_cta=threads_per_cta,
        arch=hw.schedule_arch or getattr(profile_or_hw, "resolved_schedule_arch", ""),
        driver_l2_bytes=live("driver_l2_bytes", driver_l2_bytes),
        driver_n_cu=live("driver_n_cu", driver_n_cu), occ_actual=live("occ_actual", occ_actual))


def _resolve_hw_profile(profile_or_hw, physical_overlay=None, expected_sku=None):
    if physical_overlay is None:
        return profile_or_hw
    if not isinstance(profile_or_hw, TargetProfile):
        raise SkuFingerprintMismatch("physical calibration requires a TargetProfile")
    return apply_tier_b_overlay(profile_or_hw, physical_overlay, expected_sku=expected_sku)


def _kv_read_gbs(overlay, default):
    regime = overlay.regime("gqa_paged_decode") if overlay is not None else None
    if regime is not None and regime.decision in ("enabled", "prediction_only"):
        return regime.param("bw_gather_read_gbs", default)
    return default


def select_attention_splits(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                            kv_heads: int, m: int, tile_m: int = 1, seq_len: int,
                            kv_bytes_per_token: int = 256, has_sram_fold: bool = True,
                            physical_overlay: PhysicalCalibrationOverlay | None = None,
                            expected_sku: SkuFingerprint | None = None) -> int:
    """Trade a wider first wave against materializing and merging attention partials."""
    profile_or_hw = _resolve_hw_profile(profile_or_hw, physical_overlay, expected_sku)
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    if any(type(v) is not int or v < 1 for v in (kv_heads, m, seq_len, kv_bytes_per_token)):
        raise ValueError("expected positive attention dimensions")
    if type(tile_m) is not int or type(has_sram_fold) is not bool:
        raise ValueError("invalid attention tile or fold capability")
    cores = hw.execution.cores
    streams = ceil(m / max(1, tile_m))
    grid = kv_heads * streams
    splits = max(1, min(16, ceil(cores / max(1, grid))))
    cache = hw.memory.outer_cache()
    history = kv_heads * seq_len * kv_bytes_per_token
    if (splits <= 2 or not has_sram_fold or streams != 1 or cache is None
            or history > cache.full_hit_bytes):
        return splits

    gather = _kv_read_gbs(physical_overlay, cache.read_gbs)

    def stream_us(parts):
        groups = min(cores, grid * parts)
        bandwidth = min(gather, cache.read_gbs, groups * hw.memory.coherent_1tg_gbs)
        return history / (1000 * bandwidth)

    # Approximate one partial vector by the per-head KV footprint. Each
    # spilled partial must reach memory and be read again by the merge.
    main = hw.memory.main_level()
    partials = kv_heads * splits * kv_bytes_per_token
    merge_us = (partials / main.write_gbs + partials / main.read_gbs) / 1000 + hw.sync.serial_drain_us
    return 2 if merge_us > stream_us(2) - stream_us(splits) else splits


@dataclass(frozen=True, slots=True)
class AttentionTilingPlan:
    tile_m: int
    splits: int
    simdgroups: int
    sram_kv_bytes: int
    two_pass: bool
    prefetch_k: bool
    merge_wide_heads: bool
    estimated_us: float
    rationale: tuple[tuple[str, float], ...]


def select_attention_tiling(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                            kv_heads: int, q_heads: int, head_dim: int, m: int, seq_len: int,
                            layers: int = 1, kv_bytes_per_elem: int = 1,
                            shared_kv_across_m: bool = True, sram_tile_keys: int = 16,
                            max_splits: int = 32, has_dram_sibling: bool = False,
                            sibling_dram_gbs: float = 0.0,
                            has_sram_fold: bool = True,
                            external_cache_pressure_bytes: int = 0,
                            physical_overlay: PhysicalCalibrationOverlay | None = None,
                            expected_sku: SkuFingerprint | None = None) -> AttentionTilingPlan:
    """Price one layer's KV visits, staged barriers and partial reductions."""
    _ints(kv_heads, q_heads, head_dim, m, seq_len, layers, kv_bytes_per_elem,
          sram_tile_keys, max_splits)
    _ints(external_cache_pressure_bytes, minimum=0)
    if q_heads % kv_heads != 0:
        raise ValueError(f"q_heads ({q_heads}) must be divisible by kv_heads ({kv_heads})")
    _flags(shared_kv_across_m, has_dram_sibling, has_sram_fold)
    _numbers(sibling_dram_gbs)
    profile_or_hw = _resolve_hw_profile(profile_or_hw, physical_overlay, expected_sku)
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    mem, e, sync = hw.memory, hw.execution, hw.sync
    main, cache = mem.main_level(), mem.outer_cache()
    kv_read = _kv_read_gbs(physical_overlay, main.read_gbs)
    cap = _scratchpad_capacity(mem.scratchpad())
    opt = e.opt_warps_per_group
    visit_kv = 2 * kv_heads * seq_len * head_dim * kv_bytes_per_elem
    total_kv = layers * visit_kv
    cache_bytes = cache.full_hit_bytes if cache else 0
    base_slc_hit = min(1., cache_bytes / max(1, total_kv + external_cache_pressure_bytes)) if cache else 0.
    pressure = 1 + sibling_dram_gbs / main.read_gbs if has_dram_sibling else 1.
    # A flash prefetch covers up to four rows regardless of the SRAM reuse tile.
    tile_m_flash = min(4, opt)
    prefetch = ceil(m / tile_m_flash) == 1 or total_kv * ceil(m / 4) <= cache_bytes
    group_limit = min(e.max_threads_per_group, e.max_threads_per_core) // e.warp_size
    max_tile = min(m if shared_kv_across_m else 1, 2 * opt, group_limit)
    step_us = .014
    best = None
    for exponent in range(max_tile.bit_length()):
        tile = 1 << exponent
        if m % tile:
            continue
        keys = sram_tile_keys
        # Stage K and V as BF16, aiming to keep two groups resident.
        while tile > 1 and keys > 1 and 4 * keys * head_dim > cap // 2:
            keys //= 2
        sram = 4 * keys * head_dim if tile > 1 else 0
        if sram > cap:
            continue
        sg = tile if tile > 1 else min(2 * opt, 8, group_limit)
        slots = min(max(1, cap // max(1, sram)), max(1, 2 * opt // sg))
        row_groups = ceil(m / tile)
        reads = visit_kv * row_groups * pressure
        limit = min(max_splits, max(1, seq_len // max(keys, 32)))
        for power in range(limit.bit_length()):
            splits = 1 << power
            grid = kv_heads * row_groups * splits
            waves = ceil(grid / (e.cores * slots))
            # The inline fold can combine at most two resident partials.
            two_pass = (has_dram_sibling or tile > 1 or not has_sram_fold
                        or m != 1 or base_slc_hit < 1 or not cap or splits > 2)
            # FP32 vector, maximum and normalizer per partial. Multi-layer R+W
            # partial streams compete with KV and layer weights for outer cache.
            partials = 4 * (head_dim + 2) * q_heads * m * splits if two_pass else 0
            working_set = total_kv + 2 * layers * partials + external_cache_pressure_bytes
            slc_hit = min(1., cache_bytes / max(1, working_set)) if cache else 0.
            read_time = (1 - slc_hit) / kv_read + (slc_hit / cache.read_gbs if cache else 0.)
            reuse_time = (1 / cache.read_gbs) if (cache and visit_kv <= cache_bytes) else read_time
            if external_cache_pressure_bytes:
                # Full-model weights stream through the outer cache, so only the
                # DRAM fraction contends with a DRAM sibling while intra-visit
                # row groups still reuse a cache-sized KV slice.
                dram_read = (1 - slc_hit) * pressure / kv_read + (slc_hit / cache.read_gbs if cache else 0.)
                eff_time = (visit_kv * dram_read
                            + visit_kv * (row_groups - 1) * (reuse_time if shared_kv_across_m else dram_read))
                stream_us = max(eff_time, visit_kv * row_groups / (grid * mem.coherent_1tg_gbs)) / 1000
            else:
                stream_us = reads / 1000 * max(read_time, 1 / (grid * mem.coherent_1tg_gbs))
            underfill_us = sync.issue_us * max(0., e.cores / grid - 1)
            rounds = ceil(seq_len / (keys * splits)) if tile > 1 else 0
            # Model one scope and a warp-amortized issue per barrier. Beyond
            # the preferred warp count, serial tile iterations expose issue time.
            barriers = 2 * rounds * sg / opt
            barrier_us = waves * barriers * (sync.scope_us + sync.issue_us / e.warp_size)
            serial_us = waves * max(0, rounds - opt) * sync.issue_us
            merge_us = 0.
            if two_pass:
                w_rate = (slc_hit / cache.write_gbs + (1 - slc_hit) / main.write_gbs
                          if cache else 1 / main.write_gbs)
                r_rate = (slc_hit / cache.read_gbs + (1 - slc_hit) / main.read_gbs
                          if cache else 1 / main.read_gbs)
                depth = splits + 2 if tile > 1 else splits
                fold_us = 4 * depth * step_us * ceil(kv_heads * m / e.cores)
                merge_us = (sync.issue_us + sync.serial_drain_us
                            + partials / 1000 * (w_rate + r_rate) + fold_us)
            cost = sync.issue_us + stream_us + underfill_us + barrier_us + serial_us + merge_us
            if best is None or cost < best.estimated_us:
                wide = two_pass and head_dim * 32 > mem.vec_load_bits * e.warp_size
                evidence = dict(sram_tile_keys=keys, grid=grid, slots_per_core=slots, waves=waves,
                                visit_kv=visit_kv, total_kv=total_kv, slc_hit=slc_hit,
                                working_set_bytes=working_set, partials_bytes=partials,
                                effective_kv_reads=reads, stream_us=stream_us, underfill_us=underfill_us,
                                barriers=barriers, barrier_us=barrier_us, serial_us=serial_us,
                                merge_us=merge_us, tile_m_flash=tile_m_flash)
                best = AttentionTilingPlan(tile, splits, sg, sram, two_pass, prefetch, wide, cost,
                                           tuple((k, float(v)) for k, v in evidence.items()))
    if best is None:
        raise ValueError("no feasible attention plan (G4_THREADS_CAP)")
    return best


@dataclass(frozen=True, slots=True)
class SpatialOverlapPlan:
    enable: bool
    sibling_split_k: int
    sibling_simdgroups: int
    combined_dram_gbs: float
    dram_budget_gbs: float
    serial_us: float
    overlap_us: float
    delta_us: float
    rationale: tuple[tuple[str, float], ...]


def select_spatial_overlap(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                           sibling_n: int, sibling_k: int, sibling_weight_bytes: int,
                           sibling_m: int, attn_kv_bytes_per_visit: int, attn_layers: int,
                           attn_us: float, sibling_base_us: float, extra_merge_us: float = 0.0,
                           weight_split_extra_bytes: int = 0, ram_headroom_bytes: int | None = None,
                           split_k_candidates: tuple[int, ...] = (1, 2, 4),
                           supported_split_k: tuple[int, ...] = (1, 2, 4),
                           supported_simdgroups: tuple[int, ...] = (2, 4, 8),
                           panel_n: int = 64, translation: TranslationHierarchy | None = None,
                           use_coupled_pricing: bool = False, uncertainty_us=0., min_margin_us=0.) -> SpatialOverlapPlan:
    """Compare concurrent and serial time. A negative delta favors overlap."""
    _ints(sibling_n, sibling_k, sibling_m, attn_layers, panel_n,
          *split_k_candidates, *supported_split_k, *supported_simdgroups)
    _ints(sibling_weight_bytes, attn_kv_bytes_per_visit, weight_split_extra_bytes, minimum=0)
    _numbers(attn_us, sibling_base_us, extra_merge_us)
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    e, cache = hw.execution, hw.memory.outer_cache()
    kv = attn_layers * attn_kv_bytes_per_visit
    if use_coupled_pricing and translation and not translation_matches(profile_or_hw, translation):
        use_coupled_pricing = False
    if use_coupled_pricing:
        joint = price_coupled_epoch(hw, translation=translation, m_flight=e.cores,
            streams=(EpochStream(kv, attn_kv_bytes_per_visit),
                     EpochStream(sibling_weight_bytes, compulsory_bytes=sibling_weight_bytes)))
        resident = joint.outer_hit
    else:
        resident = cache is not None and kv <= cache.full_hit_bytes
    attn = (1 - resident) * attn_kv_bytes_per_visit / (1000 * max(attn_us, 1e-3))
    sibling = sibling_weight_bytes / (1000 * max(sibling_base_us, 1e-3))
    combined = attn + sibling
    budget = .85 * hw.memory.main_level().read_gbs
    fits = ram_headroom_bytes is None or ram_headroom_bytes >= weight_split_extra_bytes
    panels = ceil(sibling_n / panel_n)
    legal_sk = set(supported_split_k)
    split = min((sk for sk in split_k_candidates
                 if sk in legal_sk and sibling_k % (32 * sk) == 0 and panels * sk >= e.cores),
                default=None)
    group_limit = min(e.max_threads_per_group, e.max_threads_per_core) // e.warp_size
    cap_sg = min(group_limit, e.opt_warps_per_group)
    target_sg = max(2, 1 << (sibling_m - 1).bit_length())
    legal_sg = sorted(g for g in set(supported_simdgroups) if g <= cap_sg)
    groups = next((g for g in legal_sg if g >= target_sg), legal_sg[-1]) if legal_sg else 0
    # The supplied sibling timing already prices the projection. Charge up
    # to 5% of the concurrently active interval for shared bandwidth.
    if use_coupled_pricing:
        contention = max(0., joint.memory_us - max(attn_us, sibling_base_us))
    else:
        contention = .05 * min(attn_us, sibling_base_us) * combined / budget
    serial = attn_us + sibling_base_us
    overlap = max(attn_us, sibling_base_us) + hw.sync.scope_us + extra_merge_us + contention
    wins = (not joint.cliff_guard and beats_baseline(overlap, serial, uncertainty_us=uncertainty_us,
            min_margin_us=min_margin_us)) if use_coupled_pricing else combined <= budget and overlap < serial
    enable = hw.sync.has_concurrent_epochs and fits and split is not None and groups > 0 and wins
    evidence = dict(concurrent_epochs=hw.sync.has_concurrent_epochs, ram_fits=fits,
                    legal_split=split is not None, group_limit=group_limit, panels=panels,
                    cache_resident=resident,
                    attn_dram_gbs=attn, sibling_dram_gbs=sibling, contention_us=contention,
                    scope_us=hw.sync.scope_us, extra_merge_us=extra_merge_us)
    return SpatialOverlapPlan(enable, split or 1, groups, combined, budget, serial, overlap,
                              overlap - serial, tuple((k, float(v)) for k, v in evidence.items()))


def select_command_buffer_mode(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                               n_ops: int, n_war_barriers: int = 0, n_raw_barriers: int = 0,
                               n_segments: int = 0, direct_overlap_us: float = 0.,
                               indirect_overlap_us: float = 0.) -> CommandBufferModePlan:
    """Compare extra indirect GPU time with exposed direct encoding and host costs."""
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    sync = hw.sync
    gpu = (sync.indirect_gpu_delta_us_per_op * n_ops
           + sync.indirect_gpu_delta_us_per_war_barrier * n_war_barriers
           + sync.indirect_gpu_delta_us_per_raw_barrier * n_raw_barriers
           + sync.indirect_gpu_delta_us_per_segment * n_segments)
    cpu = (max(0., sync.direct_encode_us_per_op * n_ops - direct_overlap_us)
           - max(0., sync.indirect_encode_us_per_op * n_ops - indirect_overlap_us))
    host = sync.direct_host_delta_us
    direct = not sync.supports_indirect_cb or gpu > cpu + host or gpu == cpu == host == 0.
    return CommandBufferModePlan("direct" if direct else "indirect_cb", gpu, cpu, host)


@dataclass(frozen=True, slots=True)
class SuperpageArenaDecision:
    enabled: bool
    superpage_bytes: int
    min_buffers: int
    rationale: str


def select_superpage_arena(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                           n_buffers: int, total_bytes: int,
                           stream_count: int = 1, translation: TranslationHierarchy | None = None,
                           use_coupled_pricing: bool = False, uncertainty_us=0., min_margin_us=0.) -> SuperpageArenaDecision:
    """Pool buffers when preserved superpages can reduce translation pressure."""
    _ints(n_buffers, stream_count, minimum=1)
    _ints(total_bytes, minimum=0)
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    mem = hw.memory
    page, minimum = mem.superpage_bytes, 2
    if use_coupled_pricing:
        h = translation
        if not (h and translation_matches(profile_or_hw, h) and h.va_preserves_superpage
                and h.page_bytes and h.superpage_bytes and h.superpage_bytes > h.page_bytes and h.tlb_l2_entries):
            return SuperpageArenaDecision(False, page, 1, "No verified translation reach or backing")
        page = h.superpage_bytes
        padding = (-total_bytes) % page + (n_buffers - 1) * 63
        stream = EpochStream(total_bytes, stride_bytes=h.page_bytes, accesses=ceil(total_bytes / h.page_bytes))
        args = dict(streams=(stream,), translation=h, m_flight=stream_count)
        normal = price_coupled_epoch(hw, **args)
        pooled = price_coupled_epoch(hw, cache_policy=CachePolicy.SUPERPAGE_ARENA, **args)
        overhead = padding / (1000 * mem.main_level().write_gbs)
        wins = not pooled.cliff_guard and beats_baseline(pooled.tlb_us + overhead, normal.tlb_us,
                    uncertainty_us=uncertainty_us, min_margin_us=min_margin_us)
        return SuperpageArenaDecision(wins, page, 1,
            f"TLB savings {normal.tlb_us - pooled.tlb_us:.6g} us, padding {overhead:.6g} us")
    if page <= 0:
        reason = "No known superpage size"
    elif not mem.va_preserves_superpage:
        reason = "Virtual mappings do not preserve superpages"
    elif not mem.mmu_tlb_sensitive:
        reason = "No measured sensitivity to translation pressure"
    elif total_bytes < page:
        reason = f"Combined allocation is smaller than one {page}-byte superpage"
    elif n_buffers < minimum:
        reason = f"Pooling requires at least {minimum} buffers"
    else:
        reason = f"Pool {n_buffers} buffers to reduce TLB pressure across {stream_count} stream(s)"
        return SuperpageArenaDecision(True, page, minimum, reason)
    return SuperpageArenaDecision(False, page, minimum, reason)


@dataclass(frozen=True, slots=True)
class UnpackDecision:
    mode: str
    codec: str
    rows: int
    exact_order: bool
    rel_speedup: float
    rationale: str


def select_unpack_mode(profile_or_hw: TargetProfile | HardwareKnowledge, *,
                       codec: str, rows: int,
                       order: OrderPolicy = OrderPolicy.EXACT,
                       supported_modes: tuple[str, ...] | None = None) -> UnpackDecision:
    """Choose the fastest compatible unpack law, breaking ties by register/L1 traffic."""
    if not isinstance(order, OrderPolicy):
        raise ValueError("order must be an OrderPolicy")
    if type(codec) is not str or not codec.strip():
        raise ValueError("codec must be a nonempty string")
    _ints(rows, minimum=1)
    hw = profile_or_hw.knowledge if isinstance(profile_or_hw, TargetProfile) else profile_or_hw
    allowed = None if supported_modes is None else frozenset(supported_modes)
    eligible = [law for law in hw.execution.unpack_laws
                if law.codec == codec and rows <= law.max_rows
                and (order is not OrderPolicy.EXACT or law.exact_order)
                and (allowed is None or law.mode in allowed)
                and law.rel_speedup >= 1.0]
    best = max(eligible, key=lambda law: (law.rel_speedup, -law.reg_l1_gbs), default=None)
    if best is None:
        if allowed is not None and "stock_f32" not in allowed:
            raise ValueError("no supported unpack mode matches the codec, row count and order")
        return UnpackDecision("stock_f32", codec, rows, True, 1.0,
                              "No faster compatible unpack law matches the codec, row count and order")
    return UnpackDecision(best.mode, codec, rows, best.exact_order, best.rel_speedup,
                          f"Best compatible speedup at {best.reg_l1_gbs:g} GB/s register/L1 traffic")


def _round_up(n, step):
    return (n + step - 1) // step * step


def _legal_split(e, q, a, split):
    return (type(split) is int and split >= 1 and split in q.split_k_candidates
            and (split == 1 or e.cores > 1 or e.supports_split_k_single_core)
            and q.K % (split * _tile_quanta(a)[2]) == 0)


def _precision_allowed(q, a):
    # Even a split dot has to join the partials. Two -128 operands give
    # +16384, so the first unsafe length for a signed 32-bit sum is 131072.
    overflow = (a.a_dtype == a.b_dtype == "s8" and a.acc_dtype == "s32"
                and q.K * 128**2 >= 2**31)
    return (a.b_dtype in q.allowed_dtypes and a.acc_bits >= q.min_acc_bits
            and not overflow and (q.allow_emulated or not a.is_emulated)
            and (q.order is OrderPolicy.BOUNDED or not a.relaxed_math))


def _matrix_bytes(q, a, split, layout="auto"):
    m = _round_up(max(q.M, a.min_gemm_m), a.small_m_tile_m)
    weight_n = _round_up(q.N, 64) if layout == "col_panel64" else q.N
    inputs = (m * q.K * a.a_bits + 7) // 8 + ceil(q.K * weight_n * a.w_bytes_per_elem)
    output = (m * q.N * a.acc_bits + 7) // 8
    partials = split * output if split > 1 else 0
    return inputs, output, partials


def _ltw_fits(sync, q, a, split):
    limit = sync.ltw_max_coherent_bytes
    return not limit or _matrix_bytes(q, a, split)[2] <= limit


def _ram_fits(mem, q, a, split, offload, layout="auto"):
    resident = sum(_matrix_bytes(q, a, split, layout))
    if offload:
        host = mem.host_level()
        if host is None or 10 * q.static_table_bytes > 9 * host.full_hit_bytes:
            return False
    else:
        resident += q.static_table_bytes
    return 10 * resident <= 9 * mem.main_level().full_hit_bytes


def _scratch_bytes(a, m, n, k, pad, minimum):
    # Both panels have a padded K stride. The measured allocation may include
    # extra storage. Widen narrow weights when staging for wider arithmetic.
    lhs = m * (ceil(k * a.a_bits / 8) + pad)
    rhs = n * (ceil(k * max(a.a_bits, a.b_bits) / 8) + pad)
    return max(minimum, lhs + rhs)


def _spill_sensitive(e):
    return e.accum_spill_penalty > 1.2 and not e.requires_explicit_staging and not e.k_drain_max


def _atom_group_limit(e, a, q, m, n):
    """Bound useful matrix groups independently of the hardware thread limit."""
    tile_atoms = max(1, (m // a.atom_m) * (n // a.atom_n))
    if q.fused_epilogue:
        if q.M > e.opt_warps_per_group:
            return None
        min_atom_sg = 2 if a.atom_m > 1 and a.atom_n > 1 and tile_atoms >= 4 else 1
        rows = 1 << (q.M - 1).bit_length()
        return min(e.opt_warps_per_group, max(min_atom_sg, rows))
    if a.atom_m == 1 or a.atom_n == 1:
        return None
    # Short projections keep the first pair of atom rows together for
    # weight reuse. Each group still needs two independent column atoms.
    if m <= 2 * a.atom_m:
        tile_atoms = min(tile_atoms, n // a.atom_n)
    return max(1, tile_atoms // 2)


def check_hardware_guardrails(hw: HardwareKnowledge, plan: HardwareLoweringPlan,
                              query: WorkloadQuery, *, execution_scope: str = "uniform"
                              ) -> tuple[tuple[str, bool], ...]:
    """Recheck the proposed geometry, including independently edited plans."""
    a = next((a for a in hw.atoms if a.tag == plan.atom_tag), None)
    if a is None:
        raise ValueError("unknown compute atom")
    e, sp, cache = hw.execution, hw.memory.scratchpad(), hw.memory.outer_cache()
    m, n, k = plan.tile_m, plan.tile_n, plan.tile_k
    pm, pn = (n, m) if plan.transpose_mn else (m, n)
    matrix = a.atom_m > 1 or a.atom_n > 1
    # Legacy knowledge records can expose single-call matrix execution
    # without a schedule_arch tag.
    mpp = (plan.coissue_mode == CoissueMode.SAME_TG_HYBRID
           or uses_mpp(f"{hw.schedule_arch or ''} {a.tag}")
           or (not hw.schedule_arch and matrix and plan.single_call_k and e.k_call_spill_bytes > 0))
    group_limit = _atom_group_limit(e, a, query, m, n)
    evidence = dict(plan.rationale)
    delta = evidence.get("ltw_delta_us", .5 - hw.sync.ltw_net_win_fraction)
    mode = plan.staging_mode
    live = plan.buffers * _scratch_bytes(a, m, n, k, plan.pad_bytes, evidence.get("law_smem_bytes", 0))
    strip = _reuse_bytes(a, m, query.reuse_k or query.K)
    vector = int(evidence.get("min_vec_bytes", 1))
    if mode == "direct_global":
        space_ok = "direct" in a.operand_spaces and plan.pad_bytes == 0
    else:
        space_ok = (mode in ("sram_staged", "sram_staged_padded", "vmem_dma_double_buf")
                    and "scratchpad" in a.operand_spaces and sp is not None
                    and (mode != "vmem_dma_double_buf" or sp.async_copy)
                    and live <= _scratchpad_capacity(sp))
    sched = plan.schedule
    staging_sched_ok = (sched.sram_stage == (mode != "direct_global")
                        and sched.double_buffer_x == (plan.buffers >= 2)
                        and sched.layout == plan.layout)
    staging_ok = (space_ok and staging_sched_ok and plan.packing == query.packing
                  and type(plan.buffers) is int and plan.buffers >= (2 if mode == "vmem_dma_double_buf" else 1)
                  and 0 < vector * 8 <= sched.vec_bits <= hw.memory.vec_load_bits
                  and k * a.a_bits % (vector * 8) == k * a.b_bits % (vector * 8) == 0
                  and plan.pad_bytes >= 0 and plan.pad_bytes % vector == 0)
    return (
        ("G1_ATOM_ALIGNMENT", _tile_aligned(a, pm, pn, k)
                              and (sched.tile_m, sched.tile_n, sched.tile_k) == (m, n, k)),
        ("G2_SCRATCHPAD_CAP", staging_ok),
        ("G3_ILP_NO_SPILL", 1 <= plan.ilp <= e.max_safe_ilp),
        ("G3b_NO_LOOP_ACCUM_SPILL", not _spill_sensitive(e) or plan.single_call_k or k >= 256),
        ("G3c_STATIC_DESC_IN_LOOP", not plan.dynamic_k_in_loop),
        ("G4_THREADS_CAP", 0 < plan.simdgroups * e.warp_size <= min(
                               e.max_threads_per_group, e.max_threads_per_core)
                           and sched.simdgroups == plan.simdgroups),
        ("G4b_ATOM_SG_MATCH", group_limit is None or plan.simdgroups <= group_limit),
        ("G4c_MPP_EXECUTION_SCOPE", not mpp or (
            execution_scope in ("uniform", "execution_simdgroup")
            and (not matrix or pm % 16 == 0 or pn % 16 == 0))),
        ("G5_SPLIT_K_LEGAL", _legal_split(e, query, a, plan.split_k)
                              and sched.split_k == plan.split_k
                              and plan.sync_mode in ("none", "ltw_slab", "two_stage")
                              and (plan.sync_mode == "none") == (plan.split_k == 1)),
        ("G6_NO_EMULATED_CLIFF", _precision_allowed(query, a)
                                  and (not plan.hoist_zero_point or query.order is not OrderPolicy.EXACT)
                                  and (plan.a_dtype, plan.b_dtype, plan.acc_dtype)
                                  == (a.a_dtype, a.b_dtype, a.acc_dtype)),
        ("G7_LTW_PROFITABLE", sched.sync_mode == ("ltw_slab" if plan.sync_mode == "ltw_slab" else "none")
                              and (plan.sync_mode != "ltw_slab" or
                                   (hw.sync.has_atomic_ltw and delta < 0
                                    and _ltw_fits(hw.sync, query, a, plan.split_k)))),
        ("G8_PDL_SUPPORTED", not plan.use_pdl or hw.sync.has_pdl),
        ("G9_SWIZZLE_FITS_FULL_CACHE", _swizzle_fits(cache, plan.swizzle_group, strip)),
        ("G10_RAM_BUDGET", _ram_fits(hw.memory, query, a, plan.split_k, plan.use_host_offload, plan.layout)),
    )


def _coalescing_bytes(mem, q, a, law, n):
    """Extra first-line traffic per panel before subsequent K loads reuse lines."""
    line = mem.cache_line_bytes
    line_bits = line * 8
    bits = a.b_bits
    # The generic direct fallback has no packing step to transpose the
    # stored rows. Do not let it escape the same traffic by changing dtype.
    row_major = law.layout == "nt" or (
        law.layout == "auto" and law.mode == "direct_global" and law.packing == "unpacked")
    if not row_major or q.M > a.min_gemm_m or q.K * bits <= line_bits:
        return 0
    # A K-strided row start fetches one line per column. A contiguous
    # panel shares those lines across columns, including a short tail.
    panels, tail = divmod(q.N, n)
    contiguous = (panels * ((n * bits + line_bits - 1) // line_bits)
                  + (tail * bits + line_bits - 1) // line_bits)
    return max(0, q.N - contiguous) * line


def coissue_overlap_frac(phi0, u_dram_m, u_dram_v, theta_alu_m, theta_alu_v,
                         fits_resources=True) -> float:
    """Fraction of the shorter unit's work hidden under shared resource limits."""
    _numbers(phi0, u_dram_m, u_dram_v, theta_alu_m, theta_alu_v, maximum=1.)
    _flags(fits_resources)
    dram = (1 - max(u_dram_m, u_dram_v)) / (min(u_dram_m, u_dram_v) + 1e-9)
    alu = (1 - theta_alu_m) / (theta_alu_v + 1e-9)
    return phi0 * min(1., max(0., dram)) * min(1., alu) if fits_resources else 0.


def solve_contraction_plan(query: RegimeQuery, caps: BackendCaps | str, *,
                           finite_certified: bool = True) -> RegimePlan:
    """Return the independently priced contraction, including any reduction."""
    from .batch_regime_solver import BatchRegimeSolver
    return BatchRegimeSolver(caps).solve(query, finite_certified=finite_certified)


def _solve_via_regime_solver(op, q, fallback, *, cu_count, heads, kv_heads, prefix,
                             allow_regime_search, max_split_k, caps, extra_n=0):
    from ..representation_contracts import digest_json
    from .batch_regime_solver import RegimeQuery, resolve_backend_caps
    from .launch_geometry import validate_launch_geometry

    hardware = (resolve_backend_caps(caps) if caps is not None else
                replace(resolve_backend_caps(fallback.arch), cores=cu_count))
    if max_split_k is not None:
        hardware = replace(hardware, kernels=tuple(
            replace(cap, split_k_choices=tuple(s for s in cap.split_k_choices if s <= max_split_k))
            for cap in hardware.kernels))
    if fallback.op_kind == "flash_decode":
        query = RegimeQuery("gqa_decode", fallback.batch, (), 0, "bf16", head_dim=fallback.bk,
                            num_heads=heads, num_kv_heads=kv_heads, seq_len=prefix)
    elif q is None:
        raise ValueError("projection search requires Q4 dimensions")
    elif q.expert_count:
        if q.m % fallback.batch:
            raise ValueError("non-integral routes per token")
        query = RegimeQuery("moe_proj", fallback.batch, (q.n,), q.k, q.quant_codec,
                            q.weight_layout, num_experts=q.expert_count, top_k=q.m // fallback.batch)
    else:
        dims = (q.n,)
        if q.kernel_key.endswith("_dual"):
            dims = (q.n, q.n)
        elif q.kernel_key.endswith("_qkv"):
            if extra_n > 0:
                if extra_n % 2:
                    raise ValueError("fused QKV extra_n must be even for K+V")
                kv_width = extra_n // 2
            else:
                if heads < 1 or kv_heads < 1 or (q.n * kv_heads) % heads:
                    raise ValueError("fused QKV width is not divisible by head ratio")
                kv_width = (q.n * kv_heads) // heads
            dims = (q.n, kv_width, kv_width)
        kind = "lm_head" if op.endswith(("lm_head", "logits.head")) else "dense_proj"
        query = RegimeQuery(kind, q.m, dims, q.k, q.quant_codec, q.weight_layout)
    solve_hw = replace(hardware, allow_hybrid_cut=False) if allow_regime_search else hardware
    plan = solve_contraction_plan(query, solve_hw, finite_certified=fallback.finite_certified)
    provenance = digest_json((fallback.provenance_digest, asdict(query), asdict(hardware), asdict(plan)))
    geom = replace(fallback, provenance_digest=provenance)
    if allow_regime_search:
        if len(plan.runs) != 1:
            raise ValueError("multi-run launch requires solve_contraction_plan")
        run = plan.runs[0]
        ctas = prod(run.grid)
        waves = ceil(ctas / hardware.cores)
        if query.op == "gqa_decode":
            atom = "mfma_16x16x16" if run.engine_family == "gqa_mma" and hardware.arch == "gfx942" else "simt"
            reuse = run.bm
        elif run.engine_family == "simt_vec":
            atom, reuse = "gemv", 1
        else:
            atom = "mfma_16x16x16" if hardware.arch == "gfx942" else "mma"
            reuse = min(query.batch, run.bm)
        # A changed tile or split requires a new execution binding. Never
        # carry a stale Q4 cache key into a speculative launch.
        geom = replace(geom, arch=hardware.arch, atom_kind=atom, r_intra=reuse,
                       bm=run.bm, bn=run.bn, bk=run.bk, split_k=run.split_k, split_kv=run.split_kv,
                       waves=waves, cu_fill_fraction=ctas / (waves * hardware.cores),
                       cache_policy=CachePolicy(run.cache_policy), domain_swizzle=run.domain_swizzle,
                       swizzle_group=hardware.n_cache_domains if run.domain_swizzle else 1, q4_launch_key=None)
        if q:
            linked = replace(geom, q4_launch_key=q.cache_key())
            if linked.to_q4_launch_key_match(q):
                geom = linked
    elif q:
        geom.validate_q4_launch_match(q)
    validate_launch_geometry(geom)
    return geom


def solve_launch_geometry_v1(op: str, q4_launch: Q4LaunchV1 | None, *, cu_count: int,
                             fallback: LaunchGeometryV1, heads: int = 32, kv_heads: int = 8,
                             prefix: int = 1024, is_moe: bool = False, allow_regime_search=False,
                             max_split_k: int | None = None,
                             caps: BackendCaps | str | None = None,
                             extra_n: int = 0) -> LaunchGeometryV1:
    """Price a native launch, retaining its ABI when the offline winner is unavailable."""
    from ..representation_contracts import digest_json
    from .launch_geometry import validate_launch_geometry

    if allow_regime_search or fallback.arch != "gfx942" or (q4_launch and q4_launch.kernel_key not in (
            "q4_g64_mfma_gemm", "q4_g64_mfma_split", "moe_bf16_grouped", "moe_bf16_decode")):
        return _solve_via_regime_solver(
            op, q4_launch, fallback, cu_count=cu_count, heads=heads, kv_heads=kv_heads,
            prefix=prefix, allow_regime_search=allow_regime_search, max_split_k=max_split_k,
            caps=caps, extra_n=extra_n)

    from .w71a_insights import default_wave71_insight_bank, resolve_target_hardware
    from .w71a_solver import LaunchSolveQuery, solve_launch_geometry

    target = replace(resolve_target_hardware("mi300x_gfx942"), cores=cu_count)
    # Search competing tiles and splits on decode projections where split-K
    # is enabled. A pre-bound manifest is still the final execution constraint.
    search = bool(q4_launch and not q4_launch.expert_count
                  and q4_launch.weight_layout == "interleaved_fp16")
    query = LaunchSolveQuery(
        op_kind=fallback.op_kind, op_role="o_proj" if op.endswith(".o") else op,
        batch=fallback.batch, atom_kind=fallback.atom_kind,
        M=q4_launch.m if q4_launch else None, N=q4_launch.n if q4_launch else None,
        K=q4_launch.k if q4_launch else None, q4_launch=None if search else q4_launch,
        bindings_digest=q4_launch.bindings_digest if q4_launch else None, link_q4_launch=search,
        max_split_k=max(fallback.split_k, max_split_k or 8) if search else fallback.split_k,
        expert_count=q4_launch.expert_count if q4_launch else 0,
        finite_certified=fallback.finite_certified, r_intra=fallback.r_intra,
        h_q=heads, h_kv=kv_heads, head_dim=fallback.bk, seq_len=prefix, is_moe=is_moe,
        max_split_kv=max(16, fallback.split_kv))
    winner = solve_launch_geometry(query, target, default_wave71_insight_bank())
    # A fixed parent dispatcher cannot change cache policy, swizzle or
    # attention scratch shape. The grouped grid reserves inactive tiles and
    # attention uses cache capacity, even when pricing a shorter prefix.
    geom = replace(fallback, provenance_digest=digest_json(
        (fallback.provenance_digest, winner.canonical_digest())))
    if q4_launch:
        geom.validate_q4_launch_match(q4_launch)
    validate_launch_geometry(geom)
    return geom


def _cost(hw, q, a, law, n, grid, split, join, rho, *, launch, turnaround,
          serial_drain_us: float | None = None,
          split_overlay: SplitCostOverlay | None = None,
          working_set_bytes: int = 0, coherent_1tg_gbs: float | None = None,
          use_wave71_pricing: bool = False, alpha_drain: float = 1.0, occ_per_cu: int = 1):
    """Issued work and compulsory traffic, including the split reduction, in microseconds."""
    main = hw.memory.main_level()
    reads, writes, partials = _matrix_bytes(q, a, split, law.layout)
    coalescing = _coalescing_bytes(hw.memory, q, a, law, n)
    m = _round_up(max(q.M, a.min_gemm_m), a.atom_m)
    ops = 2 * m * _round_up(q.N, a.atom_n) * _round_up(q.K, a.atom_k)
    clock = hw.dvfs.sustained_to_boost_ratio
    throughput = min(a.sustained_tops, law.realized_tops) * clock
    epilogue = 0.
    alu = max((x.resident_tops for x in hw.atoms if x.atom_m == x.atom_n == x.atom_k == 1
               and not x.is_emulated), default=a.sustained_tops)
    if not q.fused_epilogue:
        epilogue = (q.M * (q.K * a.q_in_rw_bytes + q.N * a.ep_out_rw_bytes) / (1000 * main.rw_gbs)
                    + q.M * (q.K + q.N) * a.ep_alu_ops / (1e6 * alu * clock)
                    + a.extra_launches * launch)
    cores = hw.execution.cores
    if use_wave71_pricing or split_overlay or working_set_bytes or coherent_1tg_gbs is not None:
        cache = hw.memory.outer_cache()
        tile_m = _round_up(max(min(q.M, 64), a.min_gemm_m), _tile_quanta(a)[0])
        tile_ops = 2 * tile_m * n * _round_up(ceil(q.K / split), a.atom_k)
        padded_m = _round_up(max(q.M, a.min_gemm_m), a.small_m_tile_m)
        lhs = ceil(padded_m * q.K * a.a_bits / 8)
        drain = hw.sync.serial_drain_us if serial_drain_us is None else serial_drain_us
        weights, replicated = reads - lhs + coalescing, lhs
        if use_wave71_pricing:
            _ints(occ_per_cu)
            _numbers(alpha_drain)
            cores *= occ_per_cu
            # Each N panel reads disjoint K slices. The first LHS is already
            # in reads. The shared evaluator multiplies replicated by split.
            weights = reads + coalescing
            replicated = (ceil(q.N / n) - 1) * lhs / split
            # Scale only physically non-negative drain exposure (legacy signed
            # residuals like T4 must not produce negative barrier times).
            drain = max(0., drain) * alpha_drain
            if split_overlay:
                split_overlay = replace(
                    split_overlay,
                    barrier_drain_us=max(0., split_overlay.barrier_drain_us) * alpha_drain)
            if split > 1:
                join = "two_stage"
        cost = evaluate_split_k_cost(
            grid=grid, cores=cores, split_k=split, m=padded_m, n=q.N, k=q.K,
            weight_bytes=weights,
            replicated_input_bytes=replicated, output_bytes=writes, acc_bytes=ceil(a.acc_bits / 8),
            working_set_bytes=working_set_bytes, dram_read_gbs=main.read_gbs,
            dram_write_gbs=main.write_gbs, l2_write_gbs=cache.write_gbs if cache else None,
            l2_bytes=cache.full_hit_bytes if cache else 0, l2_gbs=cache.read_gbs if cache else None,
            coherent_1tg_gbs=hw.memory.coherent_1tg_gbs if coherent_1tg_gbs is None else coherent_1tg_gbs,
            t_tile_us=tile_ops * cores / (1e6 * throughput), rho=rho, alu_tops=alu, clock=clock,
            serial_drain_us=drain,
            issue_us=launch, join=join,
            split_overlay=split_overlay, rw_turnaround_us_per_gb=turnaround)
        evidence = dict(
            memory_us=cost.memory_us, compute_us=cost.compute_us, serial_k_us=cost.serial_k_us,
            epilogue_us=epilogue,
            overlap_us=rho * min(cost.compute_us, cost.memory_us), occupancy=cost.eta_wave,
            effective_tops=throughput * cost.eta_wave, workspace_bytes=cost.workspace_bytes,
            coalescing_bytes=coalescing, workspace_us=cost.workspace_us, reduction_us=cost.reduction_us,
            barrier_us=cost.barrier_us, join_us=cost.join_us, eta_mem=cost.eta_mem, eta_wave=cost.eta_wave,
            sustained_tops=a.sustained_tops, dvfs_ratio=clock, issued_ops=tile_ops * grid * split)
        if use_wave71_pricing:
            evidence["waves"] = cost.waves
        return cost.total_us + epilogue, evidence

    # Preserve historical calibration for callers without split or working-set evidence.
    # Normalize shorter panels to the legacy 64-column service quantum.
    # Charge extra row reads for the additional independently issued panels.
    lane_fill = min(1., n / 64)
    reads += max(0, ceil(q.N / n) - ceil(q.N / 64)) * ceil(q.M * q.K * a.a_bits / 8)
    occupancy = min(1., grid * split / cores) * lane_fill
    memory = directional_memory_us(reads + coalescing, writes, main.read_gbs, main.write_gbs,
                                   turnaround, efficiency=occupancy)
    throughput *= occupancy
    compute = ops / (1e6 * throughput)
    overlap = rho * min(compute, memory)
    # Each partition writes an accumulator per output, then the reducer reads
    # every partial. The final output write is already counted above.
    workspace_us = (partials / main.write_gbs + partials / main.read_gbs) / 1000
    reduction_us = q.M * q.N * (split - 1) / (1e6 * alu * clock)
    if join == "two_stage":
        reduction_us += launch + (hw.sync.serial_drain_us if serial_drain_us is None else serial_drain_us)
    # Subtract the covered work first so fully hidden compute cannot perturb
    # a memory-bound tie between atoms with identical traffic.
    body = max(memory, compute) + (min(memory, compute) - overlap)
    return body + epilogue + workspace_us + reduction_us, dict(
        memory_us=memory, compute_us=compute, overlap_us=overlap, epilogue_us=epilogue,
        occupancy=occupancy, effective_tops=throughput, workspace_bytes=partials,
        coalescing_bytes=coalescing,
        workspace_us=workspace_us, reduction_us=reduction_us,
        sustained_tops=a.sustained_tops, dvfs_ratio=clock, issued_ops=ops)


def _k_step(a, law, qk):
    vector_bits = law.min_vec_bytes * 8
    return lcm(qk, vector_bits // gcd(a.a_bits, vector_bits), vector_bits // gcd(a.b_bits, vector_bits))


def _staging(hw, q, a, dma, single, m, n, qk, launch, turnaround, *,
             use_wave71_pricing=False, alpha_drain=1., occ_per_cu=1):
    sp = hw.memory.scratchpad()
    cap = _scratchpad_capacity(sp)
    drain = hw.execution.k_drain_max

    def geometry(law):
        if dma and law.mode != "direct_global":
            law = replace(law, layout="block_tiled", mode="vmem_dma_double_buf", pad_bytes=0)
        step = _k_step(a, law, qk)
        k = _round_up(q.K if single else law.best_k_step, step)
        if dma and sp is not None and law.mode == "vmem_dma_double_buf" and q.K >= qk:
            k = max(step, min(_round_up(q.K, qk), 512) // step * step)
        if drain:
            k = min(k, drain // step * step)
        pad = _padding(sp, law, a, k)
        live = 0 if law.mode == "direct_global" else _scratch_bytes(a, m, n, k, pad, law.smem_bytes)
        return law, k, pad, live, cap

    paths = [geometry(law) for law in hw.execution.staging_laws
             if law.dtype_key == a.b_dtype and law.packing == q.packing
             and law.fused_epilogue in (None, q.fused_epilogue)
             and law.min_vec_bytes * 8 <= hw.memory.vec_load_bits
             and law.pad_bytes % law.min_vec_bytes == 0
             and ("direct" if law.mode == "direct_global" else "scratchpad") in a.operand_spaces]
    # A single buffer must fit. Double buffering is optional and decided later.
    legal = [path for path in paths if path[1] > 0 and path[3] <= cap]
    if not legal:
        if paths and "direct" not in a.operand_spaces:
            return paths[0]  # Preserve the failed scratch allocation for diagnostics.
        mode = "direct_global" if "direct" in a.operand_spaces else "sram_staged"
        # An incompatible packing cannot lend its layout or throughput to
        # this query. Use the atom's operand reload rate for the generic path.
        return geometry(StagingLaw(a.b_dtype, q.packing, "auto", mode, a.reload_tops,
                                   a.atom_k, min_vec_bytes=1))
    legal.sort(key=lambda path: path[0].realized_tops, reverse=True)
    best = legal[0]
    direct = next((p for p in legal if p[0].mode == "direct_global"), None)
    if direct and direct[0].realized_tops >= .98 * best[0].realized_tops:
        nt = direct[0]
        if q.packing == "prepacked" and nt.layout == "nt" and _coalescing_bytes(hw.memory, q, a, nt, n):
            panel = next((p for p in legal if p[0].mode == "direct_global"
                          and p[0].layout == "col_panel64"), None)
            if panel is None and n == 64:
                # Project a contiguous panel only for a prepacked direct
                # path. Bound its rate by both reload and direct throughput.
                panel = geometry(replace(nt, layout="col_panel64",
                                         realized_tops=min(a.reload_tops, nt.realized_tops)))
            if panel is not None:
                # Occupancy scales both bodies equally. Join and workspace
                # costs are identical, so compare an unsplit full wave.
                return min((direct, panel), key=lambda p: _cost(
                    hw, q, a, p[0], n, hw.execution.cores, 1, "none", 1., launch=launch,
                    turnaround=turnaround, use_wave71_pricing=use_wave71_pricing,
                    alpha_drain=alpha_drain, occ_per_cu=occ_per_cu)[0])
        return direct
    return best


def _padding(sp, law, a, k):
    if law.mode not in ("sram_staged", "sram_staged_padded") or sp is None:
        return 0
    if law.pad_bytes or sp.bank_conflict_slowdown <= 1.05 or not (sp.num_banks and sp.bank_width_bytes):
        return law.pad_bytes
    # A vector spans multiple banks. Test coprimality in vector units, since
    # every byte stride shares the alignment factor with the bank span.
    vec = law.min_vec_bytes
    span = sp.num_banks * sp.bank_width_bytes
    slots = span // gcd(vec, span)
    stride = ceil(k * a.b_bits / (8 * vec))
    row_bytes = stride * vec
    if (row_bytes * 8 == k * a.b_bits and row_bytes > 0 and not row_bytes & (row_bytes - 1)
            and not span & (span - 1) and vec >= sp.bank_width_bytes):
        from ..algebra.layout import solve_swizzle

        # One issue group accesses a fixed vector column across rows.
        phase = tuple(row * row_bytes for row in range(slots))
        if solve_swizzle((phase,), banks=sp.num_banks, width=sp.bank_width_bytes,
                         vector=vec, unit_bits=a.b_bits) is not None:
            return 0
    return next(i * vec for i in range(1, slots + 1) if gcd(stride + i, slots) == 1)


def _candidate(hw, profile, q, a, rejected, split, panel_width=64, *, split_overlay=None,
               working_set_bytes=0, coherent_1tg_gbs=None, use_wave71_pricing: bool = False,
               alpha_drain: float = 1.0, occ_per_cu: int = 1):
    e, sync, mem = hw.execution, hw.sync, hw.memory
    sp, cache = mem.scratchpad(), mem.outer_cache()
    dma = _uses_dma(hw)
    single = _spill_sensitive(e)
    qm, qn, qk = _tile_quanta(a)
    m = _round_up(min(q.M, 64), qm)
    n = _round_up(min(q.N, panel_width), qn)
    count = q.layers * q.ops_per_layer
    eager = (profile and profile.direct_launch_us) or sync.eager_dispatch_us
    graph_saving = count * max(0., eager - sync.issue_us)
    use_graph = sync.has_graph and (q.dispatch_mode == "graphed" or
                                   q.dispatch_mode is None and graph_saving > sync.graph_launch_us)
    launch = sync.issue_us if use_graph or q.dispatch_mode == "device" else eager
    turnaround = profile.rw_turnaround_us_per_gb if profile else None
    law, k, pad, live, cap = _staging(
        hw, q, a, dma, single, m, n, qk, launch, turnaround,
        use_wave71_pricing=use_wave71_pricing, alpha_drain=alpha_drain, occ_per_cu=occ_per_cu)
    if dma and sp is not None and law.mode == "vmem_dma_double_buf":
        # Prefer overlap, then the longest aligned K step and widest N panel.
        # Keep the failed allocation for guardrail diagnostics if none fit.
        width = max(qn, min(_round_up(q.N, qn), 1024 // qn * qn))
        step = _k_step(a, law, qk)
        tiles = ((cols, depth, panel)
                 for count in (2, 1)
                 for depth in range(k, 0, -step)
                 for cols in range(width, 0, -qn)
                 if count * (panel := _scratch_bytes(a, m, cols, depth, pad, law.smem_bytes)) <= cap)
        n, k, live = next(tiles, (n, k, live))
    mode = "sram_staged_padded" if pad else law.mode
    staged = mode != "direct_global"
    double = mode == "vmem_dma_double_buf" or (sp and sp.async_copy)
    buffers = 2 if staged and double and 2 * live <= cap else 1
    if mode == "vmem_dma_double_buf" and buffers == 1:
        mode = "sram_staged"
    threads = min(e.max_threads_per_group, e.max_threads_per_core)
    groups = min(e.opt_warps_per_group, max(1, threads // e.warp_size))
    group_limit = _atom_group_limit(e, a, q, m, n)
    if group_limit is not None:
        groups = min(groups, group_limit)
    ilp = e.max_safe_ilp if e.ilp_scaling_gain > 1.15 else min(2, e.max_safe_ilp)
    strip = _reuse_bytes(a, m, q.reuse_k or q.K)
    full = cache.full_hit_bytes if cache else 0
    # A single call keeps all its accumulators live. Limit grouping to the
    # independent chains in that call before applying the cache bound.
    limit = groups * ilp if single else 16
    if use_wave71_pricing:
        from .w71a_insights import chiplet_topology_for_target

        limit = min(limit, chiplet_topology_for_target(profile or hw).domain_l2_bytes // strip)
    swizzle = max((g for g in (2, 4, 8, 16) if g <= limit and _swizzle_fits(cache, g, strip)), default=1)
    grid = ceil(q.M / m) * ceil(q.N / n)
    measured = profile is not None and bool(profile.joins) and split > 1 and sync.has_atomic_ltw
    delta = (profile.ltw_delta_us(split, grid, ceil(m * n * a.acc_bits / 8))
             if measured else .5 - sync.ltw_net_win_fraction)
    win = sync.has_atomic_ltw and delta < (-.05 if measured else 0.) and _ltw_fits(sync, q, a, split)
    if use_wave71_pricing or (split_overlay and split_overlay.two_stage):
        win = False
    join = "none" if split == 1 else "ltw_slab" if win else "two_stage"
    threshold = mem.main_level().full_hit_bytes // 2
    prefer_host = q.static_table_bytes > threshold or not _ram_fits(mem, q, a, split, False, law.layout)
    offload = prefer_host and _ram_fits(mem, q, a, split, True, law.layout)
    rho = (sp.dma_overlap_eff if sp and buffers == 2 else 0.) if dma and staged else 1.
    drain_us = (profile.graphed_serial_drain_us
                if use_graph and profile and profile.graphed_serial_drain_us is not None
                else profile.direct_serial_drain_us
                if (not use_graph and q.dispatch_mode != "device") and profile and profile.direct_serial_drain_us is not None
                else sync.serial_drain_us)
    estimate, evidence = _cost(hw, q, a, law, n, grid, split, join, rho,
                               launch=launch, turnaround=turnaround, serial_drain_us=drain_us,
                               split_overlay=split_overlay, working_set_bytes=working_set_bytes,
                               coherent_1tg_gbs=coherent_1tg_gbs, use_wave71_pricing=use_wave71_pricing,
                               alpha_drain=alpha_drain, occ_per_cu=occ_per_cu)
    if q.dispatch_mode != "device":
        dispatch = count * launch + (sync.graph_launch_us if use_graph else 0.)
        evidence["dispatch_us"] = dispatch
        estimate += dispatch
    evidence.update(staging_tops=law.realized_tops, law_smem_bytes=law.smem_bytes,
                    min_vec_bytes=law.min_vec_bytes,
                    scratchpad_bytes=live * buffers, scratchpad_cap_bytes=cap,
                    max_regs_per_thread=e.max_regs_per_thread, max_safe_ilp=e.max_safe_ilp,
                    ilp_scaling_gain=e.ilp_scaling_gain, accum_spill_penalty=e.accum_spill_penalty,
                    full_hit_bytes=full, swizzle_bytes=strip * swizzle, grid=grid, cores=e.cores,
                    ltw_net_win_fraction=sync.ltw_net_win_fraction, pdl_saved_us=sync.pdl_saved_us,
                    graph_saved_us=graph_saving - sync.graph_launch_us, host_offload_threshold=threshold)
    if measured:
        evidence["ltw_delta_us"] = delta
    schedule = Schedule(tile_m=m, tile_n=n, tile_k=k, split_k=split, simdgroups=groups,
                        vec_bits=mem.vec_load_bits, prefetch_stages=buffers - 1,
                        sram_stage=staged, double_buffer_x=buffers >= 2, layout=law.layout,
                        sync_mode="ltw_slab" if join == "ltw_slab" else "none")
    plan = HardwareLoweringPlan(
        a.tag, a.a_dtype, a.b_dtype, a.acc_dtype, rejected, mode, pad, law.layout, buffers,
        m, n, k, single, groups, ilp, swizzle, split, join, sync.has_pdl and sync.pdl_saved_us > 0,
        use_graph, sync.has_concurrent_epochs,
        offload, schedule, (), estimate, tuple((name, float(v)) for name, v in evidence.items()), law.packing)
    return replace(plan, guardrails=check_hardware_guardrails(hw, plan, q))


def solve_hardware_plan(profile_or_hw: TargetProfile | HardwareKnowledge,
                        query: WorkloadQuery = WorkloadQuery(), *,
                        physical_overlay: PhysicalCalibrationOverlay | None = None,
                        split_overlay: SplitCostOverlay | None = None, working_set_bytes: int = 0,
                        coherent_1tg_gbs: float | None = None,
                        expected_sku: SkuFingerprint | None = None,
                        translation: TranslationHierarchy | None = None, use_coupled_pricing: bool = False,
                        uncertainty_us=0., min_margin_us=0., use_wave71_pricing: bool = False,
                        alpha_drain: float = 1.0, occ_per_cu: int = 1) -> HardwareLoweringPlan:
    """Rank feasible atoms by end-to-end cost. The dtype policy names stored weights."""
    plans = enumerate_hardware_plans(profile_or_hw, query, physical_overlay=physical_overlay,
                                    split_overlay=split_overlay, working_set_bytes=working_set_bytes,
                                    coherent_1tg_gbs=coherent_1tg_gbs, expected_sku=expected_sku,
                                    use_wave71_pricing=use_wave71_pricing,
                                    alpha_drain=alpha_drain, occ_per_cu=occ_per_cu)
    best = plans[0]
    if not use_coupled_pricing or translation is None:
        return best
    resolved = _resolve_hw_profile(profile_or_hw, physical_overlay, expected_sku)
    hw = resolved.knowledge if isinstance(resolved, TargetProfile) else resolved
    if not translation_matches(resolved, translation):
        return best
    atom = next(a for a in hw.atoms if a.tag == best.atom_tag)
    weights = ceil(query.N * query.K * atom.w_bytes_per_elem)
    page = translation.page_bytes or 4096
    stream = EpochStream(weights, stride_bytes=page, accesses=ceil(weights / page),
                         compulsory_bytes=weights, streamable=True)
    evidence = dict(best.rationale)
    compute = evidence["compute_us"]
    covered = min(compute, evidence["memory_us"])
    overlap = min(1., evidence["overlap_us"] / covered) if covered else 1.
    args = dict(translation=translation, streams=(stream, EpochStream(working_set_bytes)),
                m_flight=hw.execution.cores, compute_us=compute, overlap=overlap)
    normal = price_coupled_epoch(hw, **args)
    exposed = max(0., evidence["memory_us"] - evidence["overlap_us"])
    main_read_gbs = hw.memory.main_level().read_gbs
    options = []
    if (stream_hint(translation) and translation.page_bytes and weights % 16 == 0
            and query.M <= best.tile_m and not query.reuse_k):
        hinted = price_coupled_epoch(hw, cache_policy=CachePolicy.STREAM_CS_NT, **args)
        if not hinted.cliff_guard and hinted.protected_bytes > 0 and hinted.estimated_us < normal.estimated_us:
            bw_saved = max(0., max(normal.outer_us, normal.dram_us) - max(hinted.outer_us, hinted.dram_us))
            ws_cap = min(hinted.protected_bytes, working_set_bytes) / (1000 * main_read_gbs)
            saved = min(exposed, normal.estimated_us - hinted.estimated_us, bw_saved, ws_cap)
            if saved > 0:
                options.append((saved, "stream_cs_nt"))
    if select_superpage_arena(resolved, n_buffers=1, total_bytes=weights, stream_count=hw.execution.cores,
                              translation=translation, use_coupled_pricing=True).enabled:
        pooled = price_coupled_epoch(hw, cache_policy=CachePolicy.SUPERPAGE_ARENA, **args)
        pad = (-weights) % translation.superpage_bytes / (1000 * hw.memory.main_level().write_gbs)
        if not pooled.cliff_guard and pooled.estimated_us + pad < normal.estimated_us:
            tlb_saved = normal.tlb_us - pooled.tlb_us - pad
            saved = min(exposed, normal.estimated_us - (pooled.estimated_us + pad), tlb_saved)
            if saved > 0:
                options.append((saved, "superpage_arena"))
    if options:
        savings, policy = max(options)
        total = best.estimated_op_us - savings
        if beats_baseline(total, best.estimated_op_us, uncertainty_us=uncertainty_us, min_margin_us=min_margin_us):
            return replace(best, cache_policy=policy, estimated_op_us=total,
                           rationale=best.rationale + (("coupled_savings_us", savings),))
    return best


def enumerate_hardware_plans(profile_or_hw: TargetProfile | HardwareKnowledge,
                             query: WorkloadQuery = WorkloadQuery(), *,
                             physical_overlay: PhysicalCalibrationOverlay | None = None,
                             split_overlay: SplitCostOverlay | None = None, working_set_bytes: int = 0,
                             coherent_1tg_gbs: float | None = None,
                             expected_sku: SkuFingerprint | None = None,
                             use_wave71_pricing: bool = False, alpha_drain: float = 1.0,
                             occ_per_cu: int = 1) -> tuple[HardwareLoweringPlan, ...]:
    """All feasible plans in stable legacy preference order."""
    profile_or_hw = _resolve_hw_profile(profile_or_hw, physical_overlay, expected_sku)
    profile = profile_or_hw if isinstance(profile_or_hw, TargetProfile) else None
    hw = profile.knowledge if profile is not None else profile_or_hw
    if split_overlay:
        sku = expected_sku or (profile.key.sku if profile else "")
        split_overlay.validate_sku(sku.sku_id if isinstance(sku, SkuFingerprint) else sku)
    rejected = tuple(a.tag for a in hw.atoms if a.is_emulated and not query.allow_emulated
                     and a.b_dtype in query.allowed_dtypes and a.acc_bits >= query.min_acc_bits)
    choices = []
    failures = set()
    for a in hw.atoms:
        if not _precision_allowed(query, a):
            continue
        # Include wave-aligned non-powers of two within the caller's G5 allowlist.
        splits = [s for s in query.split_k_candidates if _legal_split(hw.execution, query, a, s)]
        if not splits:
            failures.add("G5_SPLIT_K_LEGAL")
        # Try to fill the machine without partials first. DMA already
        # searches aligned panels inside its staging budget.
        _, qn, _ = _tile_quanta(a)
        widths = [64]
        if not _uses_dma(hw):
            widths.extend(n for n in (32, 16, 8, 128) if n <= query.N and n % qn == 0)
        for split, width in ((s, w) for s in splits for w in widths):
            plan = _candidate(hw, profile, query, a, rejected, split, width,
                              split_overlay=split_overlay, working_set_bytes=working_set_bytes,
                              coherent_1tg_gbs=coherent_1tg_gbs, use_wave71_pricing=use_wave71_pricing,
                              alpha_drain=alpha_drain, occ_per_cu=occ_per_cu)
            failed = [name for name, ok in plan.guardrails if not ok]
            if failed:
                failures.update(failed)
            else:
                choices.append(((plan.estimated_op_us, -a.acc_bits, -a.sustained_tops), plan))
    if not choices:
        reason = ", ".join(sorted(failures)) or "no allowed compute atom"
        raise ValueError(f"no feasible hardware plan ({reason})")
    return tuple(plan for _, plan in sorted(choices, key=lambda choice: choice[0]))


@dataclass(frozen=True, slots=True)
class HeterogeneousPlan:
    """Serial objective and schedule. Timeline overlap is priced by the simulator."""
    program: HeteroProgram
    guardrails: GuardrailReport
    estimated_us: float
    plan_digest: str

    def with_workload(self, knowledge: PlatformKnowledge, *, e_l: float, extrapolated: bool):
        """Bind throughput metadata to the same program that is fingerprinted."""
        program = replace(self.program, e_l=e_l, extrapolated=extrapolated)
        digest = _plan_digest(program, knowledge.engines, knowledge.fabric, knowledge.links)
        return replace(self, program=program, plan_digest=digest)


def _visit_dependencies(nodes, slots):
    """SSA producers plus read-after-write, write-after-write and write-after-read hazards."""
    producers = {t.name: i for i, node in enumerate(nodes) for t in node.outputs}
    aliases = {k: slot.alias_group or k for k, slot in slots.items()}
    writers, readers = {}, {}
    for i, node in enumerate(nodes):
        deps = {producers[key] for key in node.inputs if key in producers}
        reads = {aliases[k] for k in node.state_reads}
        writes = {aliases[k] for k in node.state_writes}
        for slot in reads | writes:
            if slot in writers:
                deps.add(writers[slot])
        for slot in writes:
            deps.update(readers.pop(slot, ()))
            writers[slot] = i
        for slot in reads:
            readers.setdefault(slot, set()).add(i)
        if any(p >= i for p in deps):
            raise ValueError("hetero.H6_DEPENDENCY_ORDER: visit order violates SSA dependencies")
        yield tuple(sorted(deps))


def extract_hetero_ops(spec: ModelSpec, *, m=1, ctx=2048, codec_override=None,
                       allow_fp16_promotion=False, routing_mode: str = "legacy") -> tuple[HeteroOp, ...]:
    """Lower the original visits, preserving native weights even for promotable ops.

    Matrix dimensions describe equivalent arithmetic (2*M*N*K). Active expert
    and embedding reads are distinct from the full resident weight allocation.
    """
    if not isinstance(spec, ModelSpec):
        raise TypeError("expected a ModelSpec")
    if any(type(v) is not int or v < 1 for v in (m, ctx)):
        raise ValueError("expected positive row and context lengths")
    if type(allow_fp16_promotion) is not bool:
        raise ValueError("expected boolean precision policy")
    if routing_mode not in ("legacy", "static_balanced", "upper_bound"):
        raise ValueError("invalid expert routing mode")
    nodes = spec.ops
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    slots = {s.name: s for s in spec.state_slots}
    tensors = {t.name: t for node in nodes for t in node.outputs}
    width = spec.max_verify_m
    ops = []
    for node, preds in zip(nodes, _visit_dependencies(nodes, slots), strict=True):
        kind, attrs = node.op.value, dict(node.attrs)
        family = _FAMILY.get(kind, "norm_act")
        ws = tuple(weights[weights[key].tied_to or key] for key in node.weights)
        codec = _weight_codec(ws[0], codec_override) if ws else attrs.get("codec", "bf16")
        native = sum(weight_nbytes(w, codec_override) for w in ws)
        ins = tuple(tensors[key] for key in node.inputs if key in tensors)
        read = sum(map(_tensor_bytes, ins)) * m // width
        write = sum(map(_tensor_bytes, node.outputs)) * m // width
        rows = spec.max_batch * m
        n = node.outputs[0].shape[-1] if node.outputs else 1
        k = 1
        active = total = 0
        if kind == "Linear":
            family = "lm_head" if ws and ws[0].repack_role == "lm_head" else "dense"
            n = sum(attrs["segments"])
            k = ws[0].shape[-1] if ws else ins[0].shape[-1]
            # A shared projection can act on several streams of the same row.
            streams, tail = divmod(sum(t.shape[-1] for t in node.outputs), n)
            if not streams or tail:
                raise ValueError("invalid repeated projection width")
            rows *= streams
        elif kind == "GroupedMoE":
            active, total = attrs["K"], attrs["E"]
            if routing_mode == "static_balanced":
                unique = expected_active_experts(rows, total, active)
            elif routing_mode == "upper_bound":
                unique = min(total, rows * active)
            else:
                unique = min(total, ceil(active * rows**.58))
            native = ceil(native * unique / total)
            n, k = 3 * attrs["f"] * active, ws[0].shape[-1]
        elif kind in ("GQAAttention", "SparseIndexerAttention"):
            window = attrs.get("window", 0)
            span = min(ctx, window or ctx)
            if kind == "SparseIndexerAttention":
                span = min(span, attrs["budget"] + attrs["block_size"])
            n, k = attrs["H"] * attrs["HD"], 2 * span
            history = 2 * spec.max_batch * attrs["KV"] * attrs["HD"] * span
            read += ceil(history * codec_bytes_per_elem(attrs["kv_codec"]))
        elif kind == "GatedDeltaNet":
            n, k = attrs["H_v"] * attrs["D_v"], 3 * attrs["D_k"]
            read += sum(slots[key].nbytes for key in node.state_reads)
        elif kind == "RecurrentCell":
            n, k = sum(prod(w.shape) for w in ws), 1
            read += sum(slots[key].nbytes for key in node.state_reads)
        elif kind == "EmbeddingLookup":
            native = ceil(native * rows / attrs["vocab"])
        elif kind == "TopKRouter":
            n, k = attrs["E"], ws[0].shape[-1]
        elif kind == "CausalConv":
            k = attrs["taps"]
            read += sum(slots[key].nbytes for key in node.state_reads)

        dynamic = kind in ("GroupedMoE", "TopKRouter", "ShortlistGather", "SparseIndexerAttention")
        stateful = bool(node.state_reads or node.state_writes) or kind in (
            "GatedDeltaNet", "RecurrentCell", "KVQuantCommit", "TreeVerifyCommit")
        wide = (codec in ("f32", "fp32") or attrs.get("requires_fp32_range", False)
                or any(t.dtype in ("f32", "fp32", "float32") for t in (*ins, *node.outputs)))
        safe = (allow_fp16_promotion and kind == "Linear" and codec in ("bf16", "fp16")
                and not wide and attrs.get("fp16_safe", True))
        ops.append(HeteroOp(node.op_id, kind, family, rows, n, k, codec, native, read, write,
                            dynamic, stateful, wide, safe, active, total, preds))
    return tuple(ops)


def _supports(engine, op):
    if op.dynamic_routing and not engine.dynamic_routes:
        return False
    if op.stateful_recurrent and not engine.state_mutation:
        return False
    if engine.pool:
        return pool_supports_op(engine, op)
    return (op.op_kind == "Linear" and op.family in ("dense", "lm_head")
            and "fp16" in engine.codecs and any(dot.startswith("fp16/fp16/") for dot in engine.dots)
            and not op.active_experts)


def _promotable(op, allowed):
    return (allowed and op.fp16_safe and not op.requires_fp32_range
            and op.weight_codec in ("bf16", "fp16"))


def _output_resident(accel, output, instances, shards, spatial_bucket=None):
    """Require a resident output join at the native bucket before chunk tuning.

    Smaller spatial tiles can improve throughput, but the plan has no separate
    streaming output assembly for projections too wide for the native join.
    """
    law, = accel.chain
    native_sp = max((s for s in law.spatial if s <= output.M), default=law.spatial[0])
    sp = native_sp if spatial_bucket is None else spatial_bucket
    _, width, _ = next(_chain_layers(accel, (output,), sp, instances))
    return not _concat_spills(law, native_sp, width, shards)


def _static_segments(accel_idx, accel, block, indices, pipeline):
    """Retain both handoff classes. Asymmetric links can change the optimum."""
    law = accel.chain[0]
    best = {}
    for instances in range(1, accel.instances + 1):
        for sp in law.spatial:
            try:
                shards = chain_cout_shards(accel, block, spatial_bucket=sp, instances=instances)
            except ValueError:
                continue
            if not _output_resident(accel, block[-1], instances, shards, sp):
                continue
            streaming = pipeline and block[0].M >= 2 * sp
            for depth in law.depths:
                if depth > 1 and (not streaming or depth > ceil(block[0].M / sp)):
                    continue
                cost = predict_chain_region(accel, block, spatial_bucket=sp, instances=instances,
                                            async_depth=depth, cout_shards=shards)
                asynchronous = cost["async_depth"] > 1
                if cost["sram_spilled"] or (
                        asynchronous in best and best[asynchronous].estimated_us <= cost["us"]):
                    continue
                mode = "pipeline" if asynchronous else "chain"
                best[asynchronous] = HeteroRegion(
                    0, accel_idx, indices, mode, sp, cost["async_depth"], instances,
                    shards, estimated_us=cost["us"])
    return best.values()


def _linear_chain(ops, indices, last_use):
    """Only the last output is exported by a sequential graph."""
    return all(ops[k].preds == (k - 1,) and ops[k].K == ops[k - 1].N
               and ops[k].M == ops[k - 1].M and last_use[k - 1] <= indices[-1]
               for k in indices[1:])


def _parallel_projection(first, op):
    """Parallel outputs can share one column split only with the same input and format."""
    return (op.preds == first.preds and op.M == first.M and op.K == first.K
            and op.weight_codec == first.weight_codec and op.weight_bytes_native > 0)


def _shard_cost(engines, host, accel, block, fabric, links, fractions=()):
    pair = replace(fabric, retention=(fabric.retention[host], fabric.retention[accel]))
    return predict_column_shard(engines[host], engines[accel], block, pair, fractions=fractions,
                                fwd_link=links.get((host, accel)), rev_link=links.get((accel, host)))


def _candidates(ops, engines, fabric, promote, column, pipeline, last_use=None, links=None, *,
                translation: TranslationHierarchy | None = None, use_coupled_pricing: bool = False,
                uncertainty_us=0., min_margin_us=0.):
    """Enumerate single-engine and column-sharded candidates across arbitrary N engines."""
    if last_use is None:
        last_use = _last_uses(ops)
    if links is None:
        links = {}
    pool_times = {
        idx: tuple(predict_pool_op(e, o)["us"] if _supports(e, o) else None for o in ops)
        for idx, e in enumerate(engines) if e.pool
    }
    primary_pool_idx = next(iter(pool_times))
    host_times = pool_times[primary_pool_idx]
    chain_engines = [(idx, e) for idx, e in enumerate(engines) if e.chain]
    chain_eligible = {
        idx: tuple(_supports(e, o) and _promotable(o, promote) for o in ops)
        for idx, e in chain_engines
    }

    for i, op in enumerate(ops):
        choices = [HeteroRegion(0, idx, (i,), "host", estimated_us=times[i])
                   for idx, times in pool_times.items() if times[i] is not None
                   and (not fabric.use_handoff_proxy or idx == primary_pool_idx
                        or host_times[i] is None or host_times[i] > times[i] + fabric.roundtrip_us)]
        for idx, accel in chain_engines:
            law = accel.chain[0]
            eligible = chain_eligible[idx]
            sharding = column and (use_coupled_pricing or op.M <= 8)
            solo_us = 0.
            for j in range(i, min(len(ops), i + law.max_layers)):
                tail = ops[j]
                if not eligible[j] or tail.M != op.M:
                    break
                block = ops[i:j + 1]
                indices = tuple(range(i, j + 1))
                sequential = _linear_chain(ops, indices, last_use)
                if sequential:
                    segments = _static_segments(idx, accel, block, indices, pipeline)
                    if fabric.use_handoff_proxy and all(host_times[k] is not None for k in indices):
                        # Even a root or sink with only one visible edge must
                        # justify a full host round trip for an optional offload.
                        host_us = sum(host_times[k] for k in indices)
                        segments = [r for r in segments if host_us > r.estimated_us + fabric.roundtrip_us]
                    choices.extend(segments)
                sharding = sharding and host_times[j] is not None and _parallel_projection(op, tail)
                if not sequential and not sharding:
                    break
                if sharding:
                    solo_us += host_times[j]
                    cost = _shard_cost(engines, primary_pool_idx, idx, block, fabric, links)
                    estimate = cost["us"]
                    if use_coupled_pricing and isfinite(estimate):
                        # Lane simulation includes fabric service. Add only exposed
                        # translation and pressure beyond the simulated interval.
                        streams = tuple(EpochStream(t.weight_bytes_native,
                                        compulsory_bytes=t.weight_bytes_native) for t in block)
                        epoch = price_coupled_epoch(streams=streams, translation=translation,
                            dram_gbs=fabric.cap_gbs * fabric.joint_eff, m_flight=accel.instances + 1)
                        estimate = max(estimate, epoch.outer_us, epoch.dram_us) + epoch.tlb_us
                        if epoch.cliff_guard or not beats_baseline(estimate, solo_us,
                                uncertainty_us=uncertainty_us, min_margin_us=min_margin_us):
                            continue
                    if estimate < solo_us and not cost["sram_spilled"]:
                        fractions = (cost["host_fraction"], cost["accel_fraction"])
                        choices.append(HeteroRegion(0, primary_pool_idx, indices, "column_shard",
                                                    law.spatial[0], 1, accel.instances,
                                                    cost["cout_shards"], fractions,
                                                    estimated_us=estimate, shard_engine_idx=idx))
        yield choices


def _last_uses(ops):
    last_use = list(range(len(ops)))
    for i, op in enumerate(ops):
        for pred in op.preds:
            if type(pred) is not int or not 0 <= pred < i:
                raise ValueError("hetero.H6_DEPENDENCY_ORDER: expected earlier predecessor indices")
            last_use[pred] = i
    return last_use


def _liveness(ops, last_use=None):
    """Live intervals [producer, last use] and activation high-water mark."""
    if last_use is None:
        last_use = _last_uses(ops)
    release = [0] * len(ops)
    for i, j in enumerate(last_use):
        release[j] += ops[i].act_out_bytes
    scratch = live = 0
    for i, op in enumerate(ops):
        live += op.act_out_bytes
        scratch = max(scratch, live, op.act_in_bytes + op.act_out_bytes)
        live -= release[i]
    return last_use, scratch


def _scheduled_scratch(ops, regions, last_use):
    """Reserve independent FIFO peaks, retaining outputs across queue handoffs.

    A consumer can start on the first chunk of a pipelined producer. Its
    completion still follows the producer's completion, so the *next* FIFO
    entry is a safe point for reuse. Missing fences retain storage to the end.
    """
    owner = {i: k for k, r in enumerate(regions) for i in r.op_indices}
    if all(a.engine_idx == b.engine_idx or (
            a.mode != "pipeline" and any(owner[p] == k for i in b.op_indices for p in ops[i].preds))
           for k, (a, b) in enumerate(zip(regions, regions[1:]))):
        return _liveness(ops, last_use)[1]

    end = len(regions)
    after = [{} for _ in regions]
    next_on = {}
    release_at = [0] * len(ops)
    for k in reversed(range(end)):
        r = regions[k]
        queue = r.engine_idx
        after[k][queue] = next_on.get(queue, end)
        next_on[queue] = k
        for i in r.op_indices:
            release_at[i] = max(release_at[i], after[k][queue])
            for p in ops[i].preds:
                source = owner[p]
                if source == k:
                    continue
                fence = after[k].get(regions[source].engine_idx, end)
                release_at[p] = max(release_at[p], fence)
                for engine, index in after[k].items():
                    after[source][engine] = min(after[source].get(engine, end), index)

    releases = [0] * (end + 1)
    live = dict.fromkeys(next_on, 0)
    peaks = live.copy()
    for k, r in enumerate(regions):
        queue = r.engine_idx
        live[queue] -= releases[k]
        extra = 0
        for i in r.op_indices:
            op = ops[i]
            live[queue] += op.act_out_bytes
            releases[release_at[i]] += op.act_out_bytes
            # Remote inputs are already held in the producing queue's peak.
            extra += max(0, op.act_in_bytes - sum(ops[p].act_out_bytes for p in op.preds))
        peaks[queue] = max(peaks[queue], live[queue] + extra)
    return sum(peaks.values())


def _incoming_for_src(ops, region, pred_idx, src_engine, fabric, links, size):
    """Price one incoming cross-engine edge from pred_idx (on src_engine) into region."""
    nbytes = min(ops[pred_idx].act_out_bytes, size)
    dst = region.engine_idx
    link = links.get((src_engine, dst))
    cast = ops[pred_idx].weight_codec != "fp16"
    us = _handoff_us(fabric, link, ((nbytes, cast),), asynchronous=region.async_depth > 1)
    return nbytes, cast, us


def _region_ext_preds(ops, region):
    """Count one transfer per external producer, including repeated uses."""
    start = region.op_indices[0]
    sizes = {}
    for i in region.op_indices:
        for p in dict.fromkeys(ops[i].preds):
            if p < start:
                sizes[p] = sizes.get(p, 0) + ops[i].act_in_bytes
    return sorted(sizes.items())


def _fixed_owners(candidates, last_use):
    """Bound live owner combinations without discarding any required DAG edges.

    Single-owner producers require no DP state. If a wide fan-out exceeds
    the budget, fix only the excess producers to a common feasible tiling
    chosen by minimum compute cost. This keeps at least one complete path.
    """
    possible = [set() for _ in candidates]
    for choices in candidates:
        for region in choices:
            for k in region.op_indices:
                possible[k].add(region.engine_idx)
    fixed = {}
    release = [1] * len(candidates)
    combinations = 1
    excess = set()
    for i, owners in enumerate(possible):
        combinations //= release[i]
        if last_use[i] == i or not owners:
            continue
        if len(owners) == 1:
            fixed[i] = next(iter(owners))
        elif combinations > 1 and combinations * len(owners) > 256:
            excess.add(i)
        else:
            combinations *= len(owners)
            release[last_use[i]] *= len(owners)
    if not excess:
        return fixed
    for region in _compute_path(candidates):
        for k in region.op_indices:
            if k in excess:
                fixed[k] = region.engine_idx
    return fixed


def _compute_path(candidates):
    """Cover the source operations by legal regions of minimum isolated cost."""
    cost = [float("inf")] * len(candidates) + [0.]
    path = [None] * len(candidates)
    for i in reversed(range(len(candidates))):
        for region in candidates[i]:
            total = region.estimated_us + cost[region.op_indices[-1] + 1]
            if total < cost[i]:
                cost[i], path[i] = total, region
    if path[0] is None:
        raise ValueError("hetero.H1_CAPABILITY / hetero.H2_PRECISION: no feasible engine assignment")
    i = 0
    while i < len(path):
        region = path[i]
        yield region
        i = region.op_indices[-1] + 1


def _partition(ops, candidates, engines, last_use, fabric, links):
    """Exact prefix DP for bounded ownership width, pruned on wider DAGs."""
    candidates = tuple(candidates)
    fixed = _fixed_owners(candidates, last_use)
    pools = {i: e.pool[0] for i, e in enumerate(engines) if e.pool}
    states = [{} for _ in range(len(ops) + 1)]
    states[0][((), (0.,) * len(pools))] = (0., None, None)
    for i, choices in enumerate(candidates):
        # Prefixes with different idle pools are comparable only if one
        # is no colder on every pool and no more expensive.
        best = {}
        for owners, idle in sorted(states[i]):
            cost = states[i][owners, idle][0]
            frontier = best.setdefault(owners, [])
            if any(c <= cost and all(a <= b for a, b in zip(ages, idle))
                   for c, ages in frontier):
                del states[i][owners, idle]
            else:
                frontier.append((cost, idle))
        for region in choices:
            j = region.op_indices[-1] + 1
            engine = region.engine_idx
            if any(fixed.get(k, engine) != engine for k in region.op_indices):
                continue
            fixed_cost = 0.
            variable = []
            for p, size in _region_ext_preds(ops, region):
                if p not in fixed:
                    variable.append((p, size))
                elif fixed[p] != engine:
                    fixed_cost += _incoming_for_src(ops, region, p, fixed[p], fabric, links, size)[2]
            born = tuple((k, engine) for k in region.op_indices if last_use[k] >= j and k not in fixed)
            for prev, (cost, _, _) in states[i].items():
                owners_tuple, idle = prev
                owner_map = dict(owners_tuple) if variable else None
                cut = fixed_cost
                for p, size in variable:
                    src = owner_map[p]
                    if src != engine:
                        _, _, edge_us = _incoming_for_src(ops, region, p, src, fabric, links, size)
                        cut += edge_us
                wake = sum(pool.cold_wake_us for (idx, pool), age in zip(pools.items(), idle)
                           if engine == idx and age > pool.spin_us)
                elapsed = cut + wake + region.estimated_us
                total = cost + elapsed
                ages = tuple(0. if idx == engine else min(age + elapsed, pool.spin_us + 1.)
                             for (idx, pool), age in zip(pools.items(), idle))
                next_owners = tuple(pair for pair in owners_tuple if last_use[pair[0]] >= j) + born
                key = (next_owners, ages)
                if key not in states[j] or total < states[j][key][0]:
                    states[j][key] = total, prev, region
    if not states[-1]:
        raise ValueError("hetero.H1_CAPABILITY / hetero.H2_PRECISION: no feasible engine assignment")
    key = min(states[-1], key=lambda x: states[-1][x][0])
    estimate = states[-1][key][0]
    path = []
    at = len(ops)
    while at:
        _, key, region = states[at][key]
        path.append(region)
        at = region.op_indices[0]

    regions = tuple(replace(r, region_id=i) for i, r in enumerate(reversed(path)))
    return regions, _boundaries(ops, regions, fabric, links), estimate


def _boundaries(ops, regions, fabric, links):
    owner = {i: r for r in regions for i in r.op_indices}
    cuts = []
    for r in regions:
        for p, size in _region_ext_preds(ops, r):
            src_r = owner[p]
            if src_r.engine_idx != r.engine_idx:
                nbytes, cast, us = _incoming_for_src(ops, r, p, src_r.engine_idx, fabric, links, size)
                cuts.append(HeteroBoundary(src_r.region_id, r.region_id, src_r.engine_idx,
                                           r.engine_idx, nbytes, cast, us))
    return tuple(cuts)


def _heft_choices(program, candidates, knowledge, links):
    """Reserve engines by upward rank, then return the assignments in source order."""
    ops, fabric = program.ops, knowledge.fabric
    # Fix the fusion boundaries before ranking so every vertex represents
    # the same work on all eligible engines, including paired projections.
    groups = {}
    owner = {}
    for block in _compute_path(candidates):
        start = block.op_indices[0]
        groups[start] = [replace(r, region_id=start) for r in candidates[start]
                         if r.op_indices == block.op_indices]
        owner.update((p, start) for p in block.op_indices)

    # Upward rank = mean service + longest successor path including the
    # mean directed communication cost over distinct eligible engines.
    rank = dict.fromkeys(groups, 0.)
    for i in reversed(groups):
        choices = groups[i]
        rank[i] += sum(r.estimated_us for r in choices) / len(choices)
        for p, size in _region_ext_preds(ops, choices[0]):
            pred = owner[p]
            sources = {r.engine_idx for r in groups[pred]}
            costs = [_incoming_for_src(ops, r, p, src, fabric, links, size)[2]
                     for src in sources for r in choices if src != r.engine_idx]
            rank[pred] = max(rank[pred], rank[i] + sum(costs) / max(1, len(costs)))

    assigned = {}

    def earliest_finish(region):
        # Keep already reserved higher-priority work ahead of this trial.
        # The clock includes chunk overlap, cold wake, fabric contention and
        # both queues of a column shard. Final replay uses real FIFO order.
        regions = (*assigned.values(), region)
        cuts = _boundaries(ops, regions, fabric, links)
        finish = {}
        _platform_timeline(replace(program, regions=regions, boundaries=cuts), knowledge, finish=finish)
        return finish[region.region_id]

    for i in sorted(groups, key=lambda i: -rank[i]):
        options = groups[i]
        assigned[i] = options[0] if len(options) == 1 else min(options, key=earliest_finish)
    return tuple((assigned[i],) if i in assigned else () for i in range(len(ops)))


def _hetero_checks(program, engines, fabric, promote, links=None):
    capability = precision = resident = zero_gpu = True
    order = []
    first_chain = next((idx for idx, eng in enumerate(engines) if eng.chain), -1)
    last_use = _last_uses(program.ops)
    for region in program.regions:
        e = region.engine_idx
        eng = engines[e]
        zero_gpu &= not eng.uses_gpu
        block = tuple(program.ops[i] for i in region.op_indices)
        order.extend(region.op_indices)
        supported = all(_supports(eng, op) for op in block)
        capability &= supported
        if eng.chain or region.shard_fractions:
            precision &= all(_promotable(op, promote) for op in block)
            resident &= not region.sram_spilled
            if region.shard_fractions:
                idx = first_chain if region.shard_engine_idx == -1 else region.shard_engine_idx
                if not eng.pool or not 0 <= idx < len(engines) or not engines[idx].chain:
                    capability = False
                    continue
                zero_gpu &= not engines[idx].uses_gpu
                if not supported or not all(_supports(engines[idx], op) and _parallel_projection(block[0], op)
                                            for op in block):
                    capability = False
                    continue
                try:
                    cost = _shard_cost(engines, e, idx, block, fabric, links or {}, region.shard_fractions)
                except ValueError:
                    capability = False
                    continue
                resident &= (isfinite(cost["us"]) and not cost["sram_spilled"]
                             and region.cout_shards >= cost["cout_shards"])
            else:
                capability &= _linear_chain(program.ops, region.op_indices, last_use)
                try:
                    cost = predict_chain_region(eng, block, spatial_bucket=region.spatial_bucket,
                                                instances=region.instances, async_depth=region.async_depth,
                                                cout_shards=region.cout_shards)
                    resident &= not cost["sram_spilled"] and _output_resident(
                        eng, block[-1], region.instances, region.cout_shards, region.spatial_bucket)
                except ValueError:
                    capability = False
                    resident = False
    ordered = order == list(range(len(program.ops)))
    required = _scheduled_scratch(program.ops, program.regions, last_use) if ordered else 0
    peak = program.total_weight_bytes + program.state_bytes + program.scratch_bytes
    return GuardrailReport((
        ("hetero.H1_CAPABILITY", capability),
        ("hetero.H2_PRECISION", precision),
        ("hetero.H3_SRAM_RESIDENCY", resident),
        ("hetero.H4_ZERO_GPU", zero_gpu),
        ("hetero.H5_RAM_BUDGET", required <= program.scratch_bytes and peak <= fabric.ram_bytes),
        ("hetero.H6_DEPENDENCY_ORDER", ordered and all(
            p < i for i, op in enumerate(program.ops) for p in op.preds)),
    ))


def _plan_digest(program, engines, fabric, links):
    geometry = asdict(program)
    del geometry["model_name"]
    for op in geometry["ops"]:
        del op["op_id"]
    for region in geometry["regions"]:
        del region["reason"]
    measurements = asdict(fabric)
    if not fabric.use_handoff_proxy:
        # An inactive proxy must leave legacy plan identities unchanged.
        for key in ("handoff_us", "roundtrip_us", "handoff_source", "use_handoff_proxy"):
            del measurements[key]
    data = (geometry, tuple(map(asdict, engines)), measurements, tuple(map(asdict, links)))
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def partition_heterogeneous(
    spec_or_ops, *, engines: tuple[EngineSpec, ...], fabric: FabricSpec,
    links: tuple[EngineLink, ...] = (), m: int = 1, ctx: int = 2048,
    codec_override: str | None = None, allow_fp16_promotion: bool = False,
    allow_column_sharding: bool = True, allow_chunk_pipeline: bool = True, heft: bool = False,
    translation: TranslationHierarchy | None = None, use_coupled_pricing: bool = False,
    uncertainty_us=0., min_margin_us=0.,
) -> HeterogeneousPlan:
    """Partition a model or a synthetic DAG across arbitrary N engines sharing a memory fabric.

    A tuple omitting all dependencies denotes a simple serial chain. Placement
    is exact for chains and up to 256 combinations of live owners. Wider DAGs
    fix excess owners to a minimum-compute path before pricing transfers.
    Optional HEFT placement must pass all checks and beat this plan in replay.
    """
    n_engines = len(engines)
    if (not engines or len(fabric.retention) != n_engines
            or not any(e.pool for e in engines)):
        raise ValueError("expected one or more engines matching fabric retention, with at least one pool engine")
    if any(type(x) is not int or x <= 0 for x in (m, ctx)):
        raise ValueError("expected positive row and context lengths")
    if any(type(x) is not bool for x in (
            allow_fp16_promotion, allow_column_sharding, allow_chunk_pipeline, heft)):
        raise ValueError("expected boolean partition options")
    directed = {(link.src, link.dst): link for link in links}
    if (len(directed) != len(links)
            or any(not (0 <= s < n_engines and 0 <= d < n_engines and s != d) for s, d in directed)):
        raise ValueError("invalid or duplicate engine link")
    if isinstance(spec_or_ops, ModelSpec):
        spec = spec_or_ops
        ops = extract_hetero_ops(spec, m=m, ctx=ctx, codec_override=codec_override,
                                 allow_fp16_promotion=allow_fp16_promotion)
        name = spec.name
        weights = sum(weight_pack_bytes(spec, codec_override=codec_override))
        state = state_slot_bytes(spec, ctx=ctx)
    else:
        ops = tuple(spec_or_ops)
        if not all(isinstance(op, HeteroOp) for op in ops):
            raise TypeError("expected a ModelSpec or a sequence of HeteroOp")
        if any(type(x) is not int or x < 1 for op in ops for x in (op.M, op.N, op.K)):
            raise ValueError("expected positive operation dimensions")
        if any(type(x) is not int or x < 0 for op in ops for x in (
                op.weight_bytes_native, op.act_in_bytes, op.act_out_bytes)):
            raise ValueError("expected nonnegative byte counts")
        if codec_override is not None:
            # Explicit projections describe their active matrix, including
            # selected experts. Apply the same padding and scales as a spec.
            def repack(op):
                if op.op_kind not in ("Linear", "GroupedMoE") or not op.weight_bytes_native:
                    return op
                w = WeightSpec("matrix", (op.N, op.K), codec_override, scale_dtype="float16")
                return replace(op, weight_codec=codec_override, weight_bytes_native=weight_nbytes(w))
            ops = tuple(map(repack, ops))
        if not any(op.preds for op in ops):
            ops = tuple(replace(op, preds=(i - 1,)) if i else op for i, op in enumerate(ops))
        name, state = "synthetic", 0
        weights = sum(op.weight_bytes_native for op in ops)
        if m == 1 and ops:
            m = ops[0].M
    if not ops:
        raise ValueError("expected a nonempty program")
    last_use = _last_uses(ops)
    candidates = tuple(_candidates(ops, engines, fabric, allow_fp16_promotion,
                                   allow_column_sharding, allow_chunk_pipeline, last_use, directed,
                                   translation=translation, use_coupled_pricing=use_coupled_pricing,
                                   uncertainty_us=uncertainty_us, min_margin_us=min_margin_us))

    def solve(choices):
        regions, cuts, us = _partition(ops, choices, engines, last_use, fabric, directed)
        scratch = _scheduled_scratch(ops, regions, last_use)
        return HeteroProgram(name, ops, regions, cuts, weights, state, scratch, m, ctx), us

    program, estimate = solve(candidates)
    streams = {r.op_indices for row in candidates for r in row if r.mode == "pipeline"}
    if streams or heft:
        knowledge = PlatformKnowledge(1, fabric, engines, links, ())
    if streams:
        # A slower isolated projection may release its host consumer sooner.
        # Compare this placement and the unrestricted DP against synchronous
        # execution on the full timeline, including fabric contention.
        synchronous = solve(([r for r in row if r.mode != "pipeline"] for row in candidates))
        alternatives = [synchronous, (program, estimate)]
        producers = {p for op in ops if op.family == "norm_act" and op.K == 1
                     and not op.dynamic_routing and not op.stateful_recurrent for p in op.preds}
        early = {ids for ids in streams if producers.intersection(ids)}
        if early:
            alternatives.append(solve(([r for r in row if r.mode != "chain" or r.op_indices not in early]
                                       for row in candidates)))
        program, estimate = min(alternatives, key=lambda pair: simulate_heterogeneous(
            pair[0], knowledge).wall_ms)
    checks = _hetero_checks(program, engines, fabric, allow_fp16_promotion, directed)
    if heft:
        proposal, serial = solve(_heft_choices(program, candidates, knowledge, directed))
        guards = _hetero_checks(proposal, engines, fabric, allow_fp16_promotion, directed)
        if (guards.passed and simulate_heterogeneous(proposal, knowledge).wall_ms
                < simulate_heterogeneous(program, knowledge).wall_ms):
            program, estimate, checks = proposal, serial, guards
    return HeterogeneousPlan(program, checks, estimate, _plan_digest(program, engines, fabric, links))


plan_heterogeneous = partition_heterogeneous
