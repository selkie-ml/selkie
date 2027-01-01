"""Immutable hardware observations, independent of device identities and SDKs.

Sizes are in bytes, bandwidths in decimal GB/s, and operation rates in TOP/s.
"""
from dataclasses import asdict, dataclass, field, fields, replace
import json
from math import isfinite, log2
import re
from statistics import median
from typing import Literal, get_args, get_origin

from .schedule import (TPU_MXU_DIMS, is_gpu_backend, is_schedule_arch, load_nvidia_table,
                       reference_builders, validate_tpu_receipt)


def _decode(field_type, value):
    if get_origin(field_type) is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError("expected an array")
        item_type, _ = get_args(field_type)
        return tuple(_decode(item_type, item) for item in value)
    if isinstance(field_type, type) and issubclass(field_type, _Record):
        return field_type.from_dict(value)
    return value


class _Record:
    __slots__ = ()

    def to_dict(self):
        return json.loads(json.dumps(asdict(self), sort_keys=True, allow_nan=False))

    @classmethod
    def from_dict(cls, data):
        schema = fields(cls)
        if not isinstance(data, dict):
            raise ValueError(f"incorrect {cls.__name__} fields")
        # Only fields added to a published schema may be absent in old records.
        if len(data) < len(schema):
            data = {f.name: f.default for f in schema if f.metadata.get("legacy_default")} | data
        if data.keys() != {f.name for f in schema}:
            raise ValueError(f"incorrect {cls.__name__} fields")
        return cls(**{f.name: _decode(f.type, data[f.name]) for f in schema})


def _ints(*values, minimum=1):
    if any(type(v) is not int or v < minimum for v in values):
        raise ValueError(f"expected integers >= {minimum}")


def _numbers(*values, minimum=0., maximum=None):
    for v in values:
        if (type(v) not in (int, float) or not isfinite(v)
                or minimum is not None and v < minimum
                or maximum is not None and v > maximum):
            raise ValueError("invalid numeric measurement")


def _rates(*values):
    _numbers(*values)
    if min(values) <= 0:
        raise ValueError("expected positive rates and durations")


def _flags(*values):
    if any(type(v) is not bool for v in values):
        raise ValueError("expected boolean flags")


def _names(*values):
    if any(type(v) is not str or not v.strip() for v in values):
        raise ValueError("expected nonempty names")


def _records(values, cls):
    if type(values) is not tuple or any(type(v) is not cls for v in values):
        raise ValueError(f"expected a tuple of {cls.__name__} records")


@dataclass(frozen=True, slots=True)
class MemoryLevel(_Record):
    name: str
    kind: Literal["main", "hw_cache", "scratchpad", "host"]
    scope: Literal["core_private", "group_shared", "chip_shared", "device_main", "host"]
    pool_id: int
    full_hit_bytes: int
    partial_hit_tail_bytes: int
    read_gbs: float
    write_gbs: float
    rw_gbs: float
    tail_gbs: float | None = None
    alloc_cap_bytes: int = 0
    unified_with_cache: bool = False
    bank_width_bytes: int = 0
    num_banks: int = 0
    bank_conflict_slowdown: float = 1.0
    async_copy: bool = False
    dma_overlap_eff: float = 0.0
    latency_us: float = 0.0

    def __post_init__(self):
        _names(self.name, self.kind, self.scope)
        if self.kind not in ("main", "hw_cache", "scratchpad", "host"):
            raise ValueError("invalid memory kind")
        if self.scope not in ("core_private", "group_shared", "chip_shared", "device_main", "host"):
            raise ValueError("invalid memory scope")
        _ints(self.full_hit_bytes, self.partial_hit_tail_bytes)
        if self.full_hit_bytes > self.partial_hit_tail_bytes:
            raise ValueError("full hit capacity exceeds the partial hit tail")
        _ints(self.pool_id, self.alloc_cap_bytes, self.bank_width_bytes, self.num_banks, minimum=0)
        if self.alloc_cap_bytes > self.full_hit_bytes:
            raise ValueError("allocation limit exceeds physical capacity")
        _rates(self.read_gbs, self.write_gbs, self.rw_gbs)
        if self.tail_gbs is not None:
            _rates(self.tail_gbs)
        _flags(self.unified_with_cache, self.async_copy)
        _numbers(self.bank_conflict_slowdown, minimum=1)
        _numbers(self.dma_overlap_eff, maximum=1)
        _numbers(self.latency_us)


@dataclass(frozen=True, slots=True)
class MemoryHierarchy(_Record):
    levels: tuple[MemoryLevel, ...]
    coherent_1tg_gbs: float
    cache_line_bytes: int = 128
    vec_load_bits: int = 128
    l2_swizzle_ws_frac: float = 0.75
    unified_host_memory: bool = field(default=False, metadata={"legacy_default": True})
    superpage_bytes: int = field(default=0, metadata={"legacy_default": True})
    va_preserves_superpage: bool = field(default=False, metadata={"legacy_default": True})
    mmu_tlb_sensitive: bool = field(default=False, metadata={"legacy_default": True})

    def __post_init__(self):
        _records(self.levels, MemoryLevel)
        if len({level.name for level in self.levels}) != len(self.levels):
            raise ValueError("duplicate memory level name")
        if sum(level.kind == "main" for level in self.levels) != 1:
            raise ValueError("expected exactly one main memory level")
        _rates(self.coherent_1tg_gbs, self.l2_swizzle_ws_frac)
        if self.l2_swizzle_ws_frac > 1:
            raise ValueError("swizzle working set exceeds cache capacity")
        _ints(self.cache_line_bytes, self.vec_load_bits)
        _ints(self.superpage_bytes, minimum=0)
        if self.superpage_bytes & (self.superpage_bytes - 1):
            raise ValueError("superpage_bytes must be zero or a power of two")
        _flags(self.unified_host_memory, self.va_preserves_superpage, self.mmu_tlb_sensitive)

    def main_level(self) -> MemoryLevel:
        return next(level for level in self.levels if level.kind == "main")

    def outer_cache(self) -> MemoryLevel | None:
        return max((level for level in self.levels if level.kind == "hw_cache"),
                   key=lambda level: (level.scope == "chip_shared", level.full_hit_bytes),
                   default=None)

    def scratchpad(self) -> MemoryLevel | None:
        return next((level for level in self.levels if level.kind == "scratchpad"), None)

    def host_level(self) -> MemoryLevel | None:
        return next((level for level in self.levels if level.kind == "host"), None)

    def shared_pool_capacity(self, pool_id: int) -> int:
        """Count aliased views once. A partial hit tail adds no physical storage."""
        return max((level.full_hit_bytes for level in self.levels if level.pool_id == pool_id),
                   default=0)


@dataclass(frozen=True, slots=True)
class ComputeAtom(_Record):
    tag: str
    a_dtype: str
    b_dtype: str
    acc_dtype: str
    a_bits: int
    b_bits: int
    acc_bits: int
    w_bytes_per_elem: float
    atom_m: int
    atom_n: int
    atom_k: int
    small_m_tile_m: int
    align_m: int
    align_n: int
    align_k: int
    resident_tops: float
    burst_tops: float
    sustained_tops: float
    reload_tops: float
    min_gemm_m: int = 1
    operand_spaces: tuple[str, ...] = ("direct", "scratchpad")
    relaxed_math: bool = False
    is_emulated: bool = False
    q_in_rw_bytes: float = 0.0
    ep_out_rw_bytes: float = 0.0
    ep_alu_ops: float = 0.0
    extra_launches: int = 0
    probe_duration_ms: float = 1.0

    def __post_init__(self):
        _names(self.tag, self.a_dtype, self.b_dtype, self.acc_dtype)
        _ints(self.a_bits, self.b_bits, self.acc_bits, self.atom_m, self.atom_n, self.atom_k,
              self.small_m_tile_m, self.align_m, self.align_n, self.align_k, self.min_gemm_m)
        _rates(self.w_bytes_per_elem, self.resident_tops, self.burst_tops, self.sustained_tops,
               self.reload_tops, self.probe_duration_ms)
        if type(self.operand_spaces) is not tuple or not self.operand_spaces:
            raise ValueError("expected a nonempty tuple of operand spaces")
        _names(*self.operand_spaces)
        _flags(self.relaxed_math, self.is_emulated)
        _numbers(self.q_in_rw_bytes, self.ep_out_rw_bytes, self.ep_alu_ops)
        _ints(self.extra_launches, minimum=0)


@dataclass(frozen=True, slots=True)
class StagingLaw(_Record):
    dtype_key: str
    packing: Literal["unpacked", "prepacked"]
    layout: str
    mode: Literal["direct_global", "sram_staged", "sram_staged_padded", "vmem_dma_double_buf"]
    realized_tops: float
    best_k_step: int
    min_vec_bytes: int = 16
    pad_bytes: int = 0
    barriers_per_k: int = 0
    smem_bytes: int = 0
    fused_epilogue: bool | None = None
    tmem_cols: int = field(default=0, metadata={"legacy_default": True})

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, dict):
            data = {"fused_epilogue": None} | data
        return super(StagingLaw, cls).from_dict(data)

    def __post_init__(self):
        _names(self.dtype_key, self.layout, self.packing, self.mode)
        if self.packing not in ("unpacked", "prepacked"):
            raise ValueError("invalid operand packing")
        if self.mode not in ("direct_global", "sram_staged", "sram_staged_padded", "vmem_dma_double_buf"):
            raise ValueError("invalid staging mode")
        _rates(self.realized_tops)
        _ints(self.best_k_step, self.min_vec_bytes)
        _ints(self.pad_bytes, self.barriers_per_k, self.smem_bytes, self.tmem_cols, minimum=0)
        if self.tmem_cols not in (0, 32, 64, 128, 256, 512):
            raise ValueError("invalid tensor memory allocation")
        if self.fused_epilogue is not None:
            _flags(self.fused_epilogue)


_UnpackMode = Literal["stock_f32", "lazy_f4", "lazy_h4", "rb2_h4", "rb2_f4", "native_fp4"]


@dataclass(frozen=True, slots=True)
class UnpackLaw(_Record):
    """Measured unpack performance for a codec up to an inclusive row limit."""
    codec: str
    max_rows: int
    mode: _UnpackMode
    exact_order: bool = field(default=True, metadata={"legacy_default": True})
    reg_l1_gbs: float = field(default=0.0, metadata={"legacy_default": True})
    rel_speedup: float = field(default=1.0, metadata={"legacy_default": True})

    def __post_init__(self):
        _names(self.codec, self.mode)
        _ints(self.max_rows)
        if self.mode not in get_args(_UnpackMode):
            raise ValueError("invalid unpack mode")
        _flags(self.exact_order)
        _numbers(self.reg_l1_gbs)
        _rates(self.rel_speedup)


@dataclass(frozen=True, slots=True)
class ExecutionConstraints(_Record):
    cores: int
    dies: int
    warp_size: int
    max_threads_per_group: int
    max_threads_per_core: int
    regs_per_core: int
    max_regs_per_thread: int
    max_bindings: int
    max_safe_ilp: int
    ilp_scaling_gain: float
    accum_spill_penalty: float
    k_call_spill_bytes: int
    opt_warps_per_group: int
    k_drain_max: int = 0
    requires_explicit_staging: bool = False
    supports_split_k_single_core: bool = True
    staging_laws: tuple[StagingLaw, ...] = ()
    unpack_laws: tuple[UnpackLaw, ...] = field(default=(), metadata={"legacy_default": True})
    tmem_bytes_per_sm: int = field(default=0, metadata={"legacy_default": True})

    def __post_init__(self):
        _ints(self.cores, self.dies, self.warp_size, self.max_threads_per_group,
              self.max_threads_per_core, self.regs_per_core, self.max_regs_per_thread,
              self.max_bindings, self.max_safe_ilp, self.opt_warps_per_group)
        _rates(self.ilp_scaling_gain)
        _numbers(self.accum_spill_penalty)
        _ints(self.k_call_spill_bytes, self.k_drain_max, self.tmem_bytes_per_sm, minimum=0)
        _flags(self.requires_explicit_staging, self.supports_split_k_single_core)
        _records(self.staging_laws, StagingLaw)
        if any(law.tmem_cols * 128 * 4 > self.tmem_bytes_per_sm for law in self.staging_laws):
            raise ValueError("staging exceeds tensor memory capacity")
        _records(self.unpack_laws, UnpackLaw)


@dataclass(frozen=True, slots=True)
class SyncGraphCapability(_Record):
    issue_us: float
    serial_drain_us: float
    scope_us: float
    enc_switch_us: float
    graph_launch_us: float
    graph_node_us: float
    eager_dispatch_us: float
    event_us: float
    has_graph: bool
    has_pdl: bool
    pdl_saved_us: float
    has_atomic_ltw: bool
    ltw_net_win_fraction: float
    supports_fused_flash_mask: bool = True
    has_concurrent_epochs: bool = False
    supports_indirect_cb: bool = False
    direct_encode_us_per_op: float = 0.0
    indirect_encode_us_per_op: float = 0.0
    indirect_gpu_delta_us_per_op: float = 0.0
    indirect_gpu_delta_us_per_war_barrier: float = 0.0
    indirect_gpu_delta_us_per_raw_barrier: float = 0.0
    indirect_gpu_delta_us_per_segment: float = 0.0
    direct_host_delta_us: float = 0.0
    single_core_read_gbs: float = 0.0
    exec_war_drain_us: float = -1.0
    ltw_max_coherent_bytes: int = 0
    bw_concurrency_cap: float = 0.85
    has_multi_cb_barrier_isolation: bool = False
    cross_stream_event_us: float = 0.0
    supports_device_forward_progress: bool = False
    has_intra_encoder_concurrency: bool | None = field(default=None, metadata={"legacy_default": True})
    has_graph_fork_join: bool = field(default=False, metadata={"legacy_default": True})
    fork_join_event_us: float = field(default=0.0, metadata={"legacy_default": True})

    @property
    def effective_has_intra_encoder_concurrency(self) -> bool:
        if self.has_intra_encoder_concurrency is None:
            return self.has_concurrent_epochs
        return self.has_intra_encoder_concurrency

    @property
    def effective_exec_war_drain_us(self) -> float:
        """Use the serial dependency cost until a WAR drain has been measured."""
        return self.serial_drain_us if self.exec_war_drain_us == -1 else self.exec_war_drain_us

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, dict):
            # Earlier records may lack command-buffer or synchronization measurements.
            defaults = {f.name: f.default for f in fields(cls)
                        if f.name not in data and (
                            f.name.startswith(("supports_indirect_", "direct_", "indirect_"))
                            or f.name in {"single_core_read_gbs", "exec_war_drain_us",
                                          "ltw_max_coherent_bytes", "bw_concurrency_cap",
                                          "has_multi_cb_barrier_isolation", "cross_stream_event_us",
                                          "supports_device_forward_progress"})}
            data = defaults | data
        return super(SyncGraphCapability, cls).from_dict(data)

    def __post_init__(self):
        # Measured time differences may be signed.
        _numbers(self.serial_drain_us, self.exec_war_drain_us, self.indirect_gpu_delta_us_per_op,
                 self.indirect_gpu_delta_us_per_war_barrier, self.indirect_gpu_delta_us_per_raw_barrier,
                 self.indirect_gpu_delta_us_per_segment, self.direct_host_delta_us, minimum=None)
        _rates(self.issue_us)
        _rates(self.issue_us + self.serial_drain_us)
        _numbers(self.scope_us, self.enc_switch_us, self.graph_launch_us, self.graph_node_us,
                 self.eager_dispatch_us, self.event_us, self.pdl_saved_us,
                 self.direct_encode_us_per_op, self.indirect_encode_us_per_op,
                 self.single_core_read_gbs, self.cross_stream_event_us, self.fork_join_event_us)
        if self.has_intra_encoder_concurrency is not None:
            _flags(self.has_intra_encoder_concurrency)
        _flags(self.has_graph_fork_join)
        _ints(self.ltw_max_coherent_bytes, minimum=0)
        _flags(self.has_graph, self.has_pdl, self.has_atomic_ltw,
               self.supports_fused_flash_mask, self.has_concurrent_epochs, self.supports_indirect_cb,
               self.has_multi_cb_barrier_isolation, self.supports_device_forward_progress)
        _numbers(self.ltw_net_win_fraction, maximum=1)
        if self.exec_war_drain_us != -1:
            _numbers(self.exec_war_drain_us)
        _rates(self.bw_concurrency_cap)
        if self.bw_concurrency_cap > 1:
            raise ValueError("concurrent bandwidth fraction exceeds one")


@dataclass(frozen=True, slots=True)
class DvfsLaw(_Record):
    idle_to_boost_slowdown: float
    sustained_to_boost_ratio: float
    warmup_lock_ms: float
    tdp_onset_compute_ms: float

    def __post_init__(self):
        _numbers(self.idle_to_boost_slowdown, minimum=1)
        _numbers(self.sustained_to_boost_ratio, maximum=1)
        if self.sustained_to_boost_ratio == 0:
            raise ValueError("expected a positive sustained to boost ratio")
        _numbers(self.warmup_lock_ms, self.tdp_onset_compute_ms)


_GRAPH_ARCH_MINIMUM = {89: (12, 4), 90: (12, 4), 100: (12, 8), 103: (12, 9)}


def _arch_min_runtime(arch):
    if not isinstance(arch, str):
        return None
    m = re.fullmatch(r"[a-z]{2}_?(\d+)a?", arch)
    return _GRAPH_ARCH_MINIMUM.get(int(m.group(1))) if m else None


def parse_runtime_version(version):
    if type(version) is str:
        m = re.fullmatch(r"(?:[A-Za-z]+-)?([0-9]{1,2})\.([0-9]{1,2})(?:\.[0-9]+)?", version)
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            return (major, minor) if major >= 1 else None
        if not re.fullmatch(r"[0-9]{4,5}", version):
            return None
        version = int(version)
    if type(version) is int and 1000 <= version < 100000:
        return version // 1000, version % 1000 // 10
    if (type(version) is tuple and len(version) in (2, 3)
            and all(type(x) is int and 0 <= x < 100 for x in version)):
        return (version[0], version[1]) if version[0] >= 1 else None
    return None


def graph_runtime_supported(hw, version, *, minimum=(12, 4), arch=None) -> bool:
    """The profile can supply the architecture when legacy hardware omits it."""
    req = _arch_min_runtime(arch or hw.schedule_arch)
    v = parse_runtime_version(version)
    return req is not None and hw.sync.has_graph is True and v is not None and v >= max(minimum, req)


@dataclass(frozen=True, slots=True)
class HardwareKnowledge(_Record):
    memory: MemoryHierarchy
    atoms: tuple[ComputeAtom, ...]
    execution: ExecutionConstraints
    sync: SyncGraphCapability
    dvfs: DvfsLaw
    schema_rev: int = 1
    mesh: tuple[int, ...] = (1,)
    ici_bw_gbs: float | None = None
    ici_latency_us: float | None = None
    fused_panel_ratio: float = 1.
    schedule_arch: str | None = None

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, dict):
            data = dict(mesh=(1,), ici_bw_gbs=None, ici_latency_us=None,
                        fused_panel_ratio=1., schedule_arch=None) | data
        return super(HardwareKnowledge, cls).from_dict(data)

    def __post_init__(self):
        if (type(self.memory) is not MemoryHierarchy or type(self.execution) is not ExecutionConstraints
                or type(self.sync) is not SyncGraphCapability or type(self.dvfs) is not DvfsLaw):
            raise ValueError("invalid hardware knowledge records")
        _records(self.atoms, ComputeAtom)
        if not self.atoms or len({atom.tag for atom in self.atoms}) != len(self.atoms):
            raise ValueError("expected compute atoms with unique tags")
        _ints(self.schema_rev)
        if self.schema_rev != 1:
            raise ValueError("unsupported hardware knowledge schema revision")
        if type(self.mesh) is not tuple or not self.mesh:
            raise ValueError("expected a nonempty mesh")
        _ints(*self.mesh)
        if self.ici_bw_gbs is not None:
            _rates(self.ici_bw_gbs)
        if self.ici_latency_us is not None:
            _numbers(self.ici_latency_us)
        _rates(self.fused_panel_ratio)
        if self.schedule_arch is not None and not is_schedule_arch(self.schedule_arch):
            raise ValueError("unknown schedule architecture")


def _ordered_sizes(values):
    if type(values) is not tuple or not values:
        raise ValueError("expected a nonempty tuple of sizes")
    _ints(*values)
    if values != tuple(sorted(set(values))):
        raise ValueError("sizes must be strictly increasing")


def _distinct_names(values):
    if type(values) is not tuple or not values:
        raise ValueError("expected a nonempty tuple of names")
    _names(*values)
    if len(set(values)) != len(values):
        raise ValueError("duplicate name")


@dataclass(frozen=True, slots=True)
class PoolLaw(_Record):
    svl_bytes: int
    workers: tuple[int, ...]
    switch_bytes: int
    reserve: int
    spin_us: float
    dram_read_gbs: float
    dram_write_gbs: float
    dram_rw_gbs: float
    slc_bytes: int
    slc_gbs: float
    fast_tier_gbs: float
    barrier_fast_us: float
    barrier_wide_us: float
    cold_wake_us: float

    def __post_init__(self):
        _ints(self.svl_bytes, self.switch_bytes, self.slc_bytes)
        _ints(self.reserve, minimum=0)
        _ordered_sizes(self.workers)
        _numbers(self.spin_us, self.barrier_fast_us, self.barrier_wide_us, self.cold_wake_us)
        _rates(self.dram_read_gbs, self.dram_write_gbs, self.dram_rw_gbs,
               self.slc_gbs, self.fast_tier_gbs)


@dataclass(frozen=True, slots=True)
class GatherLaw(_Record):
    """Streaming slope and startup time, with a separate arithmetic ceiling."""

    codec: str
    asymptotic_gbs: float
    startup_us_wide: float
    startup_us_fast: float
    sustained_tops: float

    def __post_init__(self):
        _names(self.codec)
        _rates(self.asymptotic_gbs, self.sustained_tops)
        _numbers(self.startup_us_wide, self.startup_us_fast)


@dataclass(frozen=True, slots=True)
class ChainLaw(_Record):
    spatial: tuple[int, ...]
    depths: tuple[int, ...]
    align_c: int
    max_layers: int
    hot_weight_bytes: int
    hot_live_bytes: int
    sync_dispatch_us: float
    async_dispatch_us: float
    async_submit_floor_us: float
    single_dram_gbs: float
    async_dual_dram_gbs: float
    hot_tops_per_instance: float
    spill_tops_per_instance: float
    dma_overlap_eff: float

    def __post_init__(self):
        _ordered_sizes(self.spatial)
        _ordered_sizes(self.depths)
        _ints(self.align_c, self.max_layers, self.hot_weight_bytes, self.hot_live_bytes)
        if self.depths[0] != 1 or self.hot_weight_bytes > self.hot_live_bytes:
            raise ValueError("invalid chain depth or weight capacity")
        _numbers(self.sync_dispatch_us, self.async_dispatch_us, self.async_submit_floor_us)
        _rates(self.single_dram_gbs, self.async_dual_dram_gbs,
               self.hot_tops_per_instance, self.spill_tops_per_instance)
        _numbers(self.dma_overlap_eff, maximum=1)


@dataclass(frozen=True, slots=True)
class RateEntry(_Record):
    key: str
    tops: float

    def __post_init__(self):
        _names(self.key)
        _rates(self.tops)


@dataclass(frozen=True, slots=True)
class EngineSpec(_Record):
    """One execution mechanism. Dot signatures list input, weight and accumulator."""

    instances: int
    cores_each: int
    bonded: bool
    dynamic_routes: bool
    state_mutation: bool
    dots: tuple[str, ...]
    codecs: tuple[str, ...]
    gemm_tops: tuple[RateEntry, ...]
    pool: tuple[PoolLaw, ...]
    chain: tuple[ChainLaw, ...]
    gathers: tuple[GatherLaw, ...]
    uses_gpu: bool = field(default=False, metadata={"legacy_default": True})

    def __post_init__(self):
        _ints(self.instances, self.cores_each)
        _flags(self.bonded, self.dynamic_routes, self.state_mutation, self.uses_gpu)
        _distinct_names(self.dots)
        _distinct_names(self.codecs)
        signatures = {"f32/f32/f32", "bf16/bf16/f32", "s8/s8/s32", "fp16/fp16/f32",
                      "fp16/fp16/fp16", "bf16/bf16/bf16", "fp16/fp16/opaque"}
        if not signatures.issuperset(self.dots):
            raise ValueError("unknown dot precision signature")
        _records(self.pool, PoolLaw)
        _records(self.chain, ChainLaw)
        _records(self.gathers, GatherLaw)
        _records(self.gemm_tops, RateEntry)
        if len(self.pool) + len(self.chain) != 1:
            raise ValueError("expected one pool or chain law")
        if self.pool:
            pool = self.pool[0]
            if pool.workers[-1] + pool.reserve > self.cores_each or not self.gemm_tops:
                raise ValueError("invalid pool worker budget or missing matrix rates")
        if len({rate.key for rate in self.gemm_tops}) != len(self.gemm_tops):
            raise ValueError("duplicate matrix rate key")
        codecs = {law.codec for law in self.gathers}
        if len(codecs) != len(self.gathers) or not codecs.issubset(self.codecs):
            raise ValueError("duplicate or unsupported gather codec")


@dataclass(frozen=True, slots=True)
class FabricSpec(_Record):
    ram_bytes: int
    cap_gbs: float
    joint_eff: float
    marginal_conc_kappa: float
    retention: tuple[float, ...]
    cast_gbs: float
    iosurf_lock_us: float
    handoff_us: float = field(default=0., metadata={"legacy_default": True})
    roundtrip_us: float = field(default=0., metadata={"legacy_default": True})
    handoff_source: str | None = field(default=None, metadata={"legacy_default": True})
    use_handoff_proxy: bool = field(default=False, metadata={"legacy_default": True})

    def __post_init__(self):
        _ints(self.ram_bytes)
        _rates(self.cap_gbs, self.cast_gbs)
        _numbers(self.iosurf_lock_us, self.handoff_us, self.roundtrip_us)
        _flags(self.use_handoff_proxy)
        if self.handoff_source is not None:
            _names(self.handoff_source)
        if type(self.retention) is not tuple or not self.retention:
            raise ValueError("expected per-engine retention")
        _rates(self.joint_eff, *self.retention)
        _numbers(self.joint_eff, self.marginal_conc_kappa, *self.retention, maximum=1)


@dataclass(frozen=True, slots=True)
class EngineLink(_Record):
    """Directional handoff timings exclude the receiving engine's dispatch."""

    src: int
    dst: int
    sync_us: float
    async_us: float
    zero_copy: bool

    def __post_init__(self):
        _ints(self.src, self.dst, minimum=0)
        if self.src == self.dst:
            raise ValueError("self link")
        _numbers(self.sync_us, self.async_us)
        _flags(self.zero_copy)


@dataclass(frozen=True, slots=True)
class CalibrationPoint(_Record):
    """One observed latency or throughput with ordered measurement axes.

    chain_us uses (layers, spatial, lanes, total weight bytes, K, N).
    async_us uses (lanes, depth, spatial, weight bytes).
    gather_us uses (codec, workers, active experts, K, N, total experts).
    gemm_us uses (codec, M, N, K, workers).
    fabric_gbs uses the solo rates in engine order.
    """

    engines: tuple[int, ...]
    metric: str
    axes: tuple[str | int | float, ...]
    values: tuple[float, ...]
    grade: str

    def __post_init__(self):
        _names(self.metric, self.grade)
        if self.grade not in ("measured", "heldout", "replicate"):
            raise ValueError("unknown measurement grade")
        arity = {"chain_us": 6, "async_us": 4, "gather_us": 6, "gemm_us": 5}
        if type(self.engines) is not tuple or not self.engines:
            raise ValueError("expected engine indices")
        _ints(*self.engines, minimum=0)
        if self.metric == "fabric_gbs":
            if (len(self.engines) < 2 or len(set(self.engines)) != len(self.engines)
                    or type(self.axes) is not tuple or len(self.axes) != len(self.engines)
                    or type(self.values) is not tuple or len(self.values) != 1):
                raise ValueError("invalid measurement metric or dimensions")
            _rates(*self.values)
            _rates(*self.axes)
            return
        if (type(self.axes) is not tuple or len(self.axes) != arity.get(self.metric)
                or type(self.values) is not tuple or len(self.values) != 1):
            raise ValueError("invalid measurement metric or dimensions")
        _rates(*self.values)
        if len(self.engines) != 1:
            raise ValueError("invalid measurement engine count")
        if self.metric in ("gather_us", "gemm_us"):
            _names(self.axes[0])
            _ints(*self.axes[1:])
            if self.metric == "gather_us" and self.axes[2] > self.axes[-1]:
                raise ValueError("active experts exceed total experts")
        else:
            _ints(*self.axes)


@dataclass(frozen=True, slots=True)
class PlatformKnowledge(_Record):
    schema_rev: int
    fabric: FabricSpec
    engines: tuple[EngineSpec, ...]
    links: tuple[EngineLink, ...]
    points: tuple[CalibrationPoint, ...]

    def __post_init__(self):
        _ints(self.schema_rev)
        if self.schema_rev != 1 or type(self.fabric) is not FabricSpec:
            raise ValueError("unsupported platform schema revision or fabric")
        _records(self.engines, EngineSpec)
        _records(self.links, EngineLink)
        _records(self.points, CalibrationPoint)
        if (not self.engines or len(self.fabric.retention) != len(self.engines)
                or not any(e.pool for e in self.engines)):
            raise ValueError("expected one or more engines matching fabric retention, with at least one pool engine")
        pairs = {(link.src, link.dst) for link in self.links}
        if len(pairs) != len(self.links) or any(max(pair) >= len(self.engines) for pair in pairs):
            raise ValueError("duplicate or out-of-range directed link")
        keys = set()
        for point in self.points:
            # A repeated run can share geometry with one primary measurement.
            key = (point.engines, point.metric, point.axes, point.grade == "replicate")
            if key in keys or max(point.engines) >= len(self.engines):
                raise ValueError("duplicate or out-of-range calibration point")
            if point.metric != "fabric_gbs":
                engine = self.engines[point.engines[0]]
                if bool(engine.pool) != (point.metric in ("gather_us", "gemm_us")):
                    raise ValueError("measurement does not match engine")
            keys.add(key)


@dataclass(frozen=True, slots=True)
class EngineBinding(_Record):
    backend: str
    endpoints: tuple[str, ...]
    placement: Literal["single", "dual_unbound", "dual_verified"]

    def __post_init__(self):
        _names(self.backend, self.placement)
        _distinct_names(self.endpoints)
        if self.placement not in ("single", "dual_unbound", "dual_verified"):
            raise ValueError("unknown placement")
        if len(self.endpoints) != (1 if self.placement == "single" else 2):
            raise ValueError("endpoint count disagrees with placement")


@dataclass(frozen=True, slots=True)
class HardwareProfile(_Record):
    """Bindings carry the device identity and are never part of cost modeling."""

    knowledge: PlatformKnowledge
    bindings: tuple[EngineBinding, ...]
    platform_id: str
    gpu_used: bool = False

    def __post_init__(self):
        _names(self.platform_id)
        _records(self.bindings, EngineBinding)
        _flags(self.gpu_used)
        if type(self.knowledge) is not PlatformKnowledge:
            raise ValueError("expected platform knowledge")
        if self.gpu_used != any(e.uses_gpu for e in self.knowledge.engines):
            raise ValueError("gpu_used disagrees with engine GPU usage")
        if len(self.bindings) != len(self.knowledge.engines):
            raise ValueError("expected one binding per engine")
        for engine, binding in zip(self.knowledge.engines, self.bindings):
            if is_gpu_backend(binding.backend) and not engine.uses_gpu:
                raise ValueError("GPU backend requires a GPU engine and gpu_used=True")
            if engine.instances != len(binding.endpoints):
                raise ValueError("endpoint count disagrees with engine instances")
        _distinct_names(tuple(name for binding in self.bindings for name in binding.endpoints))


def hw_with_runtime_overlay(hw: HardwareKnowledge, *, issue_us: float, serial_drain_us: float,
                            enc_switch_us: float = 0.0, graph_launch_us: float = 0.0,
                            eager_dispatch_us: float | None = None,
                            exec_war_drain_us: float | None = None,
                            has_graph: bool | None = None) -> HardwareKnowledge:
    """Replace dispatch measurements without changing independent device observations."""
    sync = replace(hw.sync, issue_us=issue_us, serial_drain_us=serial_drain_us,
                   exec_war_drain_us=hw.sync.exec_war_drain_us if exec_war_drain_us is None else exec_war_drain_us,
                   enc_switch_us=enc_switch_us, graph_launch_us=graph_launch_us,
                   eager_dispatch_us=issue_us if eager_dispatch_us is None else eager_dispatch_us,
                   has_graph=hw.sync.has_graph if has_graph is None else has_graph)
    return replace(hw, sync=sync)


def detect_cache_knees(sweep, intervals=None) -> tuple[int | None, int | None, float | None, float | None]:
    """Return measured full and partial footprints, followed by their bandwidths.

    Work in reciprocal bandwidth (time per byte). Look for the outermost
    separated drop with at least two hot and two slower observations. Without
    intervals the result is a point estimate, not a confidence decision.
    """
    samples = tuple(sweep)
    bands = tuple(intervals) if intervals is not None else tuple((v, v) for _, v in samples)
    previous = 0
    for (size, rate), (lo, hi) in zip(samples, bands, strict=True):
        _ints(size)
        _rates(rate, lo, hi)
        if size <= previous or not lo <= rate <= hi:
            raise ValueError("invalid bandwidth sweep")
        previous = size

    rates = [rate for _, rate in samples]
    for edge in range(len(samples) - 3, -1, -1):
        if (rates[edge] >= 1.25 * rates[-1]
                and max(rates[edge+1:]) <= .90 * rates[edge]
                and max(hi for _, hi in bands[edge+1:]) < bands[edge][0]):
            break
    else:
        return None, None, None, None

    # Trace a multi-step descent back to the last sample of its hot tier.
    # The fastest point in the terminal band is a conservative cold bound.
    start = edge
    while start and rates[start-1] >= 1.25 * rates[start]:
        start -= 1
    hot = rates[start]
    # The hot tier needs a second sample. A higher inner tier alone cannot
    # establish an outer plateau, nor can an isolated first peak.
    if not start or hot > 1.25 * rates[start-1]:
        return None, None, None, None
    cold = max(rate for rate in rates[edge+1:] if rate < 1.25 * rates[-1])

    def hit(rate):
        return (1 - cold / rate) / (1 - cold / hot)

    # A rebound after crossing a threshold or overlapping confidence
    # intervals leave that boundary unresolved.
    hits = [hit(rate) for rate in rates]
    if hits[start-1] < .90:
        return None, None, None, None
    full = max(i for i, h in enumerate(hits) if h >= .90)
    tail = max(i for i, h in enumerate(hits) if h >= .10)
    for knee, threshold in ((full, .90), (tail, .10)):
        if (min(hits[start:knee+1]) < threshold
                or any(hi >= bands[knee][0] for _, hi in bands[knee+1:])):
            return None, None, None, None
    return samples[full][0], samples[tail][0], rates[full], rates[tail]


def harmonic_cache_hit_rate(working_bytes: float, full_hit_bytes: int | None,
                            partial_hit_tail_bytes: int | None) -> float:
    """Interpolate the reciprocal-bandwidth mixing weight in log footprint."""
    _numbers(working_bytes)
    if full_hit_bytes is None:
        return 0.
    tail = full_hit_bytes if partial_hit_tail_bytes is None else partial_hit_tail_bytes
    _ints(full_hit_bytes, tail)
    if tail < full_hit_bytes:
        raise ValueError("partial hit tail precedes full hit capacity")
    if working_bytes <= full_hit_bytes:
        return 1.
    if working_bytes >= tail:
        return 0.
    return log2(tail / working_bytes) / log2(tail / full_hit_bytes)


def detect_emulated_cliff(sustained_tops: float, alu_f32_tops: float,
                          best_wider_or_equal_tops: float) -> bool:
    """Flag precision paths below the scalar or wider-operation threshold."""
    _numbers(sustained_tops, alu_f32_tops, best_wider_or_equal_tops)
    return sustained_tops < max(alu_f32_tops, .25 * best_wider_or_equal_tops)


def _cuda_memory(size, dram_rates, sweep, capacity, alloc_cap, gbs, conflict, coherent,
                 intervals=None):
    levels = [MemoryLevel("dram", "main", "device_main", 0, size, size, *dram_rates)]
    full, tail, hot_gbs, tail_gbs = detect_cache_knees(sweep, intervals)
    if full is not None:
        # Only reads were swept. Use the read ceiling for the other directions.
        levels.append(MemoryLevel("l2", "hw_cache", "chip_shared", 1, full, tail,
                                  hot_gbs, hot_gbs, hot_gbs, tail_gbs))
    levels.append(MemoryLevel(
        "smem", "scratchpad", "group_shared", 2, capacity, capacity, gbs, gbs, gbs,
        alloc_cap_bytes=alloc_cap, unified_with_cache=True, bank_width_bytes=4,
        num_banks=32, bank_conflict_slowdown=conflict))
    return MemoryHierarchy(tuple(levels), coherent)


def _cuda_stage1_memory(report):
    device = report["device"]
    attrs = device["attributes"]
    dram = report["dram"]
    rates = tuple(dram[k]["gbs"] for k in ("stream_read_f4", "store_f4", "copy_f4"))
    rows = report["cache_sweep"]
    if not rows:
        raise ValueError("missing cache samples")
    shared = max(report["shared"], key=lambda p: p["rows"]["shared_f4"]["tbs"])
    return _cuda_memory(
        device["memory_bytes"], rates, [(r["footprint_bytes"], r["gbs"]) for r in rows],
        attrs["sharedMemPerMP"], attrs.get("sharedMemPerBlockOptin") or attrs["sharedMemPerBlock"],
        shared["rows"]["shared_f4"]["tbs"] * 1000, shared["bank_conflict_slowdown"],
        report["bw_coh_1tg_gbs"], intervals=[r["gbs_ci"] for r in rows])


def _cuda_stage1_atoms(alu, tc_rates, gemm_rates, min_s8, *, bf16_emulated=False,
                       fp8_shape=None):
    """Combine long resident observations, paired slopes and whole GEMMs."""
    atoms = []
    # Each TC row measures one or more WMMA fragments. Keep the native
    # fragment dimensions separate from the CTA tile and library M floor.
    for tag, dtype, acc, bits, acc_bits, tile, k, library in (
        ("fp16_f32", "fp16", "fp32", 16, 32, 16, 16, "fp16"),
        ("fp16_f16", "fp16", "fp16", 16, 16, 16, 16, None),
        ("s8_s32", "s8", "s32", 8, 32, 16, 16, "int8"),
        ("s4_s32", "s4", "s32", 4, 32, 8, 32, None),
    ):
        if tag not in tc_rates:
            continue
        resident, burst, reload_rate, duration = tc_rates[tag]
        sustained, duration = gemm_rates.get(library, (resident, duration))
        tax = {}
        if dtype == "s8":
            # Stage-1 project(): fp16 -> s8, then an s32 write/read and fp16
            # output. Count the 9 quantization and 4 dequantization ops, with
            # optional M padding priced separately. Bytes are compulsory I/O.
            tax = dict(min_gemm_m=min_s8, q_in_rw_bytes=3., ep_out_rw_bytes=10.,
                       ep_alu_ops=3., extra_launches=13)
        atoms.append(ComputeAtom(tag, dtype, dtype, acc, bits, bits, acc_bits,
                                 bits / 8, tile, tile, k, tile, tile, tile, k,
                                 resident, burst, sustained, reload_rate,
                                 probe_duration_ms=duration, **tax))
    fp32, duration = gemm_rates["fp32"]
    atoms.append(ComputeAtom("fp32", "fp32", "fp32", "fp32", 32, 32, 32, 4.,
                             1, 1, 1, 1, 1, 1, 1, alu, alu, fp32, fp32,
                             probe_duration_ms=duration))
    if "bf16" in gemm_rates:
        rate, duration = gemm_rates["bf16"]
        native = tc_rates.get("bf16_f32")
        cliff = bf16_emulated or (native is None and detect_emulated_cliff(
            rate, alu, max(fp32, gemm_rates["fp16"][0])))
        resident, burst, reload_rate, _ = native or (rate, rate, rate, duration)
        # An emulated GEMM has a measured rate but no native MMA tile.
        dim = 1 if cliff else 16
        atoms.append(ComputeAtom("bf16", "bf16", "bf16", "fp32", 16, 16, 32, 2.,
                                 dim, dim, dim, dim, dim, dim, dim,
                                 resident, burst, rate, reload_rate, is_emulated=cliff,
                                 probe_duration_ms=duration))
    if fp8_shape is not None:
        rate, duration = gemm_rates["fp8"]
        resident, burst, reload_rate, _ = tc_rates.get("fp8_f32", (rate, rate, rate, duration))
        atoms.append(ComputeAtom("fp8", "fp8", "fp8", "fp32", 8, 8, 32, 1.,
                                 *fp8_shape, fp8_shape[0], *fp8_shape,
                                 resident, burst, rate, reload_rate,
                                 operand_spaces=("direct",), probe_duration_ms=duration))
    return tuple(atoms)


def _fp8_shape(row, probe, resident):
    # A verified library call establishes a legal unit of work, not an ISA
    # fragment. Require explicitly reported atom/tile geometry before exposing
    # FP8 as a selectable physical compute atom.
    for prefix in ("atom_", "tile_"):
        for source in (probe, resident, row):
            if any(prefix + axis in source for axis in "mnk"):
                shape = tuple(source[prefix + axis] for axis in "mnk")
                _ints(*shape)
                if any(row[axis] % size for axis, size in zip("mnk", shape)):
                    raise ValueError("incompatible FP8 geometry")
                return shape
    return None


def _cuda_stage1_compute(report):
    tc, precision = report["tensor_cores"], report["precision_cliff"]
    if "fp8" in tc and "fp8_f32" not in tc:
        tc = dict(tc, fp8_f32=tc["fp8"])
    tc_rates, unsupported = {}, set()
    fp8_resident = {}
    for tag in ("fp16_f32", "fp16_f16", "s8_s32", "bf16_f32", "s4_s32", "fp8_f32"):
        if tag not in tc:
            continue
        probe = tc[tag]
        _flags(probe["supported"])
        if not probe["supported"]:
            unsupported.add(tag)
            continue
        if not all(r["verified"] is True for r in probe["rows"]):
            raise ValueError(f"unverified tensor core probe for {tag}")
        long = max((r for r in probe["rows"] if r["mode"] == "resident"),
                   key=lambda r: r["passes"])
        tc_rates[tag] = (long["teraops_s"], probe["resident_tops"],
                         probe["global_reload_tops"], long["timing_us"]["median"] / 1000)
        _rates(*tc_rates[tag])
        if tag == "fp8_f32":
            fp8_resident = long
    if (not {"fp16_f32", "fp16_f16"} <= tc_rates.keys() or "s8_s32" not in tc
            or precision.get("bf16_native") is True and "bf16_f32" not in tc):
        raise ValueError("missing Stage-1 tensor core measurements")
    fp8_shape = None
    emulated = precision.get("bf16_emulated", False)
    _flags(emulated)
    gemm_rates = {}
    optional = {"int8": "s8_s32", "bf16": "bf16_f32", "fp8": "fp8_f32"}
    floor = 1
    for row in precision["rows"]:
        dtype = row["dtype"]
        if ((dtype == "int8" and "s8_s32" in unsupported)
                or (dtype == "fp8" and "fp8_f32" in unsupported)):
            continue
        # A library can reject a precision even when its native instructions
        # compiled. A rejection at a smaller shape applies only to that shape.
        if (dtype in optional and row.get("supported") is False
                and "explicit_bf16_emulation" not in row):
            if (not any(axis in row for axis in "mnk")
                    or row["m"] == row["n"] == row["k"] == 4096):
                tc_rates.pop(optional[dtype], None)
            continue
        if dtype == "int8" and "direct_error" in row:
            floor = max(floor, row["executed_m"])
        if not row["m"] == row["n"] == row["k"] == 4096:
            continue
        result = row
        if dtype == "bf16":
            if "explicit_bf16_emulation" in row:
                result = row["explicit_bf16_emulation"]
                emulated = True
            elif "bf16_f32" in unsupported and not emulated:
                continue
        _flags(result.get("supported", True))
        if result.get("supported", True) is False:
            continue
        if result["verified"] is not True:
            raise ValueError("unverified GEMM precision probe")
        if dtype == "fp8":
            fp8_shape = _fp8_shape(row, tc.get("fp8_f32", {}), fp8_resident)
        gemm_rates[dtype] = (result["teraops_s"], result["timing_us"]["median"] / 1000)
    required = {"fp32", "fp16"} | {dtype for dtype, tag in optional.items() if tag in tc_rates}
    if not required <= gemm_rates.keys():
        raise ValueError("missing Stage-1 precision measurements")
    return _cuda_stage1_atoms(report["alu_f32"]["tops"], tc_rates, gemm_rates, floor,
                              bf16_emulated=emulated, fp8_shape=fp8_shape)


def _cuda_stage1_staging(report, paths):
    modes = {"direct_global": "direct_global", "smem_unpadded": "sram_staged",
             "smem_padded": "sram_staged_padded"}
    # Compare like-sized GEMMs. Only the 2048 sweep varies K independently.
    best = {}
    for row in report["staging"] + report["k_step"]:
        if row["dtype"] not in paths or row["n"] != 2048:
            continue
        if row["verified"] is not True:
            raise ValueError("unverified Stage-1 staging measurement")
        _rates(row["teraops_s"])
        key = row["dtype"], row["mode"]
        if key not in best or row["teraops_s"] > best[key]["teraops_s"]:
            best[key] = row
    if any((dtype, mode) not in best for dtype in paths for mode in modes):
        raise ValueError("missing verified Stage-1 staging measurements")
    laws = []
    for (dtype, mode), row in best.items():
        packed = dtype == "s8_s32"
        laws.append(StagingLaw(
            "s8" if packed else "fp16", "prepacked" if packed else "unpacked",
            row["layout"], modes[mode], row["teraops_s"], row["k_step"],
            pad_bytes=row["padding_elements"] * (1 if packed else 2),
            barriers_per_k=0 if mode == "direct_global" else 2,
            smem_bytes=report["ptxas"][row["kernel"]]["driver_smem_bytes"]))
    return tuple(laws)


def _cuda_stage1_execution(report, atoms):
    paths = {a.tag for a in atoms} & {"fp16_f32", "s8_s32"}
    rates = {}
    spills = ("spill_loads_bytes", "spill_stores_bytes", "driver_lmem_bytes")
    for row in report["warp_ilp"]:
        if row["dtype"] not in paths or row["mode"] != "direct_global":
            continue
        if row["verified"] is not True:
            raise ValueError("unverified Stage-1 warp measurement")
        _rates(row["teraops_s"])
        resources = report["ptxas"][row["kernel"]]
        if any(resources[k] for k in spills):
            continue
        rates[row["dtype"], row["warps_per_cta"], row["ilp"]] = row["teraops_s"]
    # Pair against ILP=1 at the same dtype and warp count. Comparing raw
    # throughputs across precisions would bias the choice towards integer MMA.
    if {d for d, _, _ in rates} != paths:
        raise ValueError("missing verified Stage-1 warp measurements")
    ilp = max(i for _, _, i in rates)
    gains = {(d, w): rate / rates[d, w, 1] for (d, w, i), rate in rates.items()
             if i == ilp and (d, w, 1) in rates}
    winners = [max((w for d, w in gains if d == dtype), key=lambda w: rates[dtype, w, ilp])
               for dtype in {d for d, _ in gains}]
    device = report["device"]
    attrs = device["attributes"]
    # 255 registers/thread is the architectural limit. Use the same portable
    # binding budget as the existing CUDA projection.
    return ExecutionConstraints(
        device["sm_count"], 1, attrs["warpSize"], attrs["maxThreadsPerBlock"],
        attrs["maxThreadsPerMP"], attrs["regsPerMP"], 255, 64, ilp,
        median(gains.values()), 1., 0, min(winners), staging_laws=_cuda_stage1_staging(report, paths),
        tmem_bytes_per_sm=262144 if tuple(device.get("sm", ())) in ((10, 0), (10, 3)) else 0)


def _cuda_stage1_sync(report):
    graph = report["graph_us"]
    first = graph["graph_1"]["median"]
    node = (graph["graph_64"]["median"] - first) / 63
    joins = report["joins"]
    if not joins or not all(j["identity_verified"] for j in joins):
        raise ValueError("invalid five-arm join contrasts")
    wins = sum(j["delta_us"] < 0 for j in joins)
    return SyncGraphCapability(
        report["issue_us"]["median"], report["drain_us"]["median"], 0., 0.,
        first - node, node, graph["eager_64"]["median"] / 64, report["event_us"]["median"],
        True, False, 0., True, wins / len(joins), supports_fused_flash_mask=False,
        has_intra_encoder_concurrency=False, has_graph_fork_join=True,
        fork_join_event_us=report["event_us"]["median"])


def validate_cuda_stage1_receipt(report: dict) -> None:
    """Require live verification evidence independently of the summary verdict."""
    if (not isinstance(report, dict) or report.get("verdict") != "✓"
            or report.get("synthetic", False) is not False
            or report.get("mode") == "synthetic"
            or any(report.get(k) for k in ("errors", "failures", "failure_reasons", "error"))):
        raise ValueError("expected a successful live receipt")
    soak, wipe = report.get("graph_soak"), report.get("wipe")
    if not isinstance(soak, dict) or not isinstance(wipe, dict):
        raise ValueError("missing graph soak or wipe verification")
    rounds, delta = soak.get("rounds"), soak.get("delta", {})
    if (type(rounds) is not int or rounds < 200 or type(soak.get("verified")) is not int
            or soak["verified"] != rounds or soak.get("zero_leak") is not True
            or not isinstance(delta, dict) or any(delta.values())):
        raise ValueError("failed graph soak verification")
    counts = wipe.get("counts")
    if (not isinstance(counts, (list, tuple)) or not counts
            or wipe.get("verified", True) is not True
            or any(type(n) is not int or n != 0 for n in
                   (*counts, wipe.get("nonzero_count"), wipe.get("nonzero_u64_words", 0)))):
        raise ValueError("failed wipe verification")


def hw_from_cuda_stage1_receipt(report: dict) -> HardwareKnowledge:
    """Decode a successful Stage-1 discovery, excluding held-out layers."""
    validate_cuda_stage1_receipt(report)
    try:
        # Only the first pair starts at the observed idle clock. The post-burn
        # clock is power-limited. Burn duration bounds both transitions from above.
        dvfs = report["dvfs"]
        first = dvfs["pairs"][0]
        burn_ms = first["burn_us"] / 1000
        boost_mhz = report["device"]["attributes"]["clockRate"] / 1000
        law = DvfsLaw(first["cold"]["us"] / first["boosted"]["us"],
                      float(dvfs["boost"]["sm_mhz"]) / boost_mhz, burn_ms, burn_ms)
        atoms = _cuda_stage1_compute(report)
        return HardwareKnowledge(_cuda_stage1_memory(report), atoms,
                                 _cuda_stage1_execution(report, atoms), _cuda_stage1_sync(report), law)
    except (KeyError, IndexError, TypeError, AttributeError, ZeroDivisionError) as exc:
        raise ValueError(f"malformed Stage-1 receipt: {exc}") from exc


# Measured footprints in bytes and GB/s from the Stage 1 CUDA cache sweep.
_T4_CACHE_SWEEP = (
    (524_288, 1203.8760361781663),
    (1_048_576, 1274.6061632254127),
    (2_097_152, 1415.2415071563332),
    (3_145_728, 1123.4743024179888),
    (4_194_304, 1314.7601005981599),
    (6_291_456, 1003.1020363669056),
    (8_388_608, 525.0537402935987),
    (12_582_912, 322.22565731456604),
    (16_777_216, 293.2840529943907),
    (33_554_432, 272.43995951978167),
    (67_108_864, 268.24660761787806),
)


def _t4_reference() -> HardwareKnowledge:
    """Offline snapshot of the Stage 1 discovery summary, without trial logs."""
    # Long resident TOP/s, paired burst TOP/s, reload TOP/s, long probe ms.
    tc_rates = {
        "fp16_f32": (59.71602122875819, 79.52364159138226,
                      8.319673719770975, 0.17980799823999405),
        "fp16_f16": (58.888086212166606, 73.34530925011107,
                      7.144539518522121, 0.1823360025882721),
        "s8_s32": (113.76311503775742, 242.44531304593497,
                    17.315989727353262, 0.09438400343060493),
        "s4_s32": (38.095404120789375, 92.44372885491153,
                    1.8932245680333253, 0.035232000052928925),
    }
    # Library rates and probe durations for the largest square GEMM.
    gemm_rates = {
        "fp32": (5.33943889618627, 25.740336418151855),
        "fp16": (38.47209869198462, 3.5724319219589233),
        "bf16": (3.058668807180698, 44.93423843383789),
        "int8": (66.4207857524482, 2.069216012954712),
    }
    atoms = _cuda_stage1_atoms(6.458311154032435, tc_rates, gemm_rates, min_s8=32)
    memory = _cuda_memory(
        15_637_086_208, (260.47532571393566, 229.19068076754843, 226.33069187214113),
        _T4_CACHE_SWEEP, capacity=64 << 10, alloc_cap=64 << 10, gbs=4035.9784765711765,
        conflict=31.88345920605781, coherent=50.583756062214164)
    laws = (
        StagingLaw("fp16", "unpacked", "row A, column B", "direct_global", 6.602238544930914, 16),
        StagingLaw("fp16", "unpacked", "row A, column B", "sram_staged", 8.839418256808509, 32,
                   barriers_per_k=2, smem_bytes=8192),
        StagingLaw("fp16", "unpacked", "row A, column B", "sram_staged_padded",
                   18.55117203450745, 64, pad_bytes=16, barriers_per_k=2, smem_bytes=18432),
        StagingLaw("s8", "prepacked", "K16 panels", "direct_global", 48.489065522517954, 16),
        StagingLaw("s8", "prepacked", "K16 panels", "sram_staged", 30.316274826639763, 32,
                   barriers_per_k=2, smem_bytes=4096),
        StagingLaw("s8", "prepacked", "K16 panels", "sram_staged_padded", 25.322905602757967, 16,
                   pad_bytes=16, barriers_per_k=2, smem_bytes=4096),
    )
    execution = ExecutionConstraints(
        cores=40, dies=1, warp_size=32, max_threads_per_group=1024,
        max_threads_per_core=1024, regs_per_core=65536, max_regs_per_thread=255, max_bindings=64,
        max_safe_ilp=4, ilp_scaling_gain=2.190552806498125, accum_spill_penalty=1.0,
        k_call_spill_bytes=0, opt_warps_per_group=8, staging_laws=laws)
    sync = SyncGraphCapability(
        issue_us=1.6680000117048621, serial_drain_us=-0.5346663917104403,
        scope_us=0.0, enc_switch_us=0.0, graph_launch_us=2.6153651258302113,
        graph_node_us=1.0966349666612962, eager_dispatch_us=1.7114999936893582,
        event_us=0.09533339956154419, has_graph=True, has_pdl=False, pdl_saved_us=0.0,
        has_atomic_ltw=True, ltw_net_win_fraction=0.0, supports_fused_flash_mask=False,
        has_intra_encoder_concurrency=False, has_graph_fork_join=True,
        fork_join_event_us=0.09533339956154419)
    burn_ms = 402.09254336357117
    dvfs = DvfsLaw(2.354958198427486, 1260 / 1590, burn_ms, burn_ms)
    return HardwareKnowledge(memory, atoms, execution, sync, dvfs)


# The adapters below deliberately share only numeric mechanisms. The legacy
# adapter accepts a profile by protocol so this leaf never imports its caller.
def _main_memory(size, read, write, rw):
    return MemoryLevel("main", "main", "device_main", 0, size, size, read, write, rw)


def _cache_level(size, rate, tail=None, tail_rate=None):
    return MemoryLevel("outer", "hw_cache", "chip_shared", 1, size, tail or size,
                       rate, rate, rate, tail_gbs=tail_rate)


def _matrix_atom(tag, dtype, rate, shape, *, align=None, small_m=None, weight=None,
                 resident=None, reload=None, **kwargs):
    """A single reported rate is the only ceiling until separate probes exist."""
    weight = weight or dtype
    bits = {"s4": 4, "fp4": 4, "s8": 8, "fp8": 8, "fp16": 16, "bf16": 16,
            "tf32": 32, "fp32": 32}
    a_bits, b_bits = bits.get(dtype, 32), bits.get(weight, 32)
    acc = "s32" if dtype in ("s8", "s4") else "fp32"
    return ComputeAtom(tag, dtype, weight, acc, a_bits, b_bits, 32, b_bits / 8,
                       *shape, small_m or shape[0], *(align or shape),
                       resident or rate, rate, rate, reload or rate, **kwargs)


def _alu(rate):
    return _matrix_atom("fp32", "fp32", rate, (1, 1, 1), operand_spaces=("direct",))


def _vmem_levels(vmem_bytes, cap, bw, overlap, host_bytes, h2d, d2h, latency):
    yield MemoryLevel("vmem", "scratchpad", "core_private", 2, vmem_bytes, vmem_bytes,
                      bw, bw, bw, alloc_cap_bytes=cap, async_copy=True, dma_overlap_eff=overlap)
    # A real probe can omit host link measurements. Never silently substitute
    # a projected PCIe rate and enable offload in that case.
    if h2d is not None and d2h is not None:
        yield MemoryLevel("host", "host", "host", 3, host_bytes, host_bytes, h2d, d2h,
                          2 / (1 / h2d + 1 / d2h), async_copy=True, latency_us=latency)


def _mxu_atom(tag, dtype, rate, d, resident=None):
    # The array issues a d x d tile even when only one input row is useful.
    return _matrix_atom(tag, dtype, rate, (d, d, d), align=(8, 128, 128), small_m=1,
                        resident=resident, operand_spaces=("scratchpad",))


def _with_packed_weights(atoms):
    # Packed blocks include scale metadata. Arithmetic uses the same array
    # and issued rate as the unpacked activations.
    base = next((a for a in atoms if a.a_dtype == a.b_dtype == "bf16"), None)
    if base is None:
        return atoms
    return atoms + tuple(replace(base, tag=f"bf16_{weight}", b_dtype=weight,
                                 b_bits=4, w_bytes_per_elem=.5625)
                         for weight in ("q4_g64", "nvfp4"))


def _dma_laws(atoms):
    return tuple(
        StagingLaw(a.b_dtype, "prepacked", "block_tiled", "vmem_dma_double_buf", a.sustained_tops, 512)
        if a.b_bits == 4 else
        StagingLaw(a.a_dtype, "unpacked", "tiled", "vmem_dma_double_buf", a.sustained_tops, a.atom_k)
        for a in atoms if a.operand_spaces == ("scratchpad",))


def _legacy_atoms(profile):
    rates = dict(profile.matrix_tops)
    yield from _legacy_matrix_atoms(rates, profile.tpu)
    if "fp32" not in rates:
        yield _alu(profile.alu_f32_tops)


def _legacy_matrix_atoms(rates, tpu):
    # A useful small-M rate already includes underfill. Charging it as an
    # issued rate as well would apply the padding loss twice.
    for tag, rate in rates.items():
        dtype = tag.partition("_")[0].strip() or tag
        dtype = {"int8": "s8", "i8": "s8", "f16": "fp16", "f32": "fp32"}.get(dtype, dtype)
        if tpu is not None:
            if "_issued_" not in tag:
                continue
            d = tpu.mxu_dim
            prefix = tag.partition("_issued_")[0]
            tile = f"{prefix}_issued_{d}x{d}x{d}"
            large = f"{prefix}_issued_4096x4096x4096"
            if tag == large and tile in rates:
                continue
            yield _mxu_atom(tag, dtype, rates.get(large, rate) if tag == tile else rate, d, rate)
        elif not tag.endswith("_reload") or tag.removesuffix("_reload") not in rates:
            # A measured tile is a legal unit of work, not proof of an ISA.
            base = tag.removesuffix("_reload").removesuffix("_indep8")
            dims = base.rpartition("_")[-1].split("x")
            shape = (1, 1, 1)
            if len(dims) == 3 and all(x.isdecimal() and int(x) > 0 for x in dims):
                shape = tuple(map(int, dims))
            weight = "s4" if base.startswith(("s8_i4", "s8_s4")) else None
            yield _matrix_atom(tag, dtype, rate, shape, weight=weight,
                               reload=rates.get(tag + "_reload"))


def hw_from_legacy_profile(profile) -> HardwareKnowledge:
    """Lift available measurements without inferring capabilities from an identity."""
    levels = [_main_memory(profile.ram_bytes, profile.dram_read_gbs, profile.dram_write_gbs,
                           profile.dram_rw_gbs)]
    tpu = profile.tpu
    if tpu is not None:
        levels.extend(_vmem_levels(tpu.vmem_bytes, tpu.mosaic_limit_bytes, tpu.vmem_gbs,
                                   tpu.dma_overlap_eff, tpu.host_ram_bytes, tpu.h2d_gbs,
                                   tpu.d2h_gbs, tpu.h2d_latency_us or 0.))
    else:
        # The source probe had confidence intervals that the flat profile
        # does not retain. Point estimates may refine only a confirmed knee.
        if profile.cache_bytes is not None:
            full, tail, _, cold = detect_cache_knees(profile.cache_sweep)
            if full != profile.cache_bytes:
                tail = cold = None
            levels.append(_cache_level(profile.cache_bytes, profile.cache_gbs, tail, cold))
        size = profile.shared_bytes
        # Legacy GPU probes have no separate scratchpad bandwidth.
        bw = profile.cache_gbs or profile.dram_rw_gbs
        levels.append(MemoryLevel("shared", "scratchpad", "group_shared", 2,
                                  size, size, bw, bw, bw, alloc_cap_bytes=size))
    atoms = tuple(_legacy_atoms(profile))
    if tpu is not None:
        atoms = _with_packed_weights(atoms)
    # Without per-core limits assume only one full group can reside.
    threads = profile.max_threads
    execution = ExecutionConstraints(
        profile.key.cores, profile.key.dies, profile.warp_size, threads, threads,
        threads * profile.max_vgprs, profile.max_vgprs, profile.max_bindings, 1, 1., 1., 0, 1,
        requires_explicit_staging=tpu is not None, supports_split_k_single_core=tpu is None,
        staging_laws=_dma_laws(atoms))
    wins = sum(j.delta_us < 0 for j in profile.joins)
    has_graph = profile.has_graph
    if has_graph is None:  # Legacy records only retained the duration.
        has_graph = profile.graph_us > 0 or tpu is not None
    sync = SyncGraphCapability(
        profile.issue_us, profile.serial_drain_us, profile.scope_us, profile.enc_switch_us or 0.,
        profile.graph_us, 0., profile.issue_us, profile.event_us,
        has_graph, profile.has_pdl, 0., profile.ltw_enabled,
        wins / len(profile.joins) if profile.joins else 0.,
        has_concurrent_epochs=profile.enc_switch_us is not None)
    # Only the legacy unified GPU profiles recorded encoder boundaries.
    unified = tpu is None and profile.enc_switch_us is not None and profile.max_bindings <= 32
    return HardwareKnowledge(MemoryHierarchy(tuple(levels), profile.bw_coh_1tg_gbs,
                                             unified_host_memory=unified), atoms,
                             execution, sync, DvfsLaw(1., 1., 0., 0.),
                             mesh=tpu.mesh if tpu else (1,),
                             ici_bw_gbs=tpu.ici_bw_gbs if tpu else None,
                             ici_latency_us=tpu.ici_latency_us if tpu else None,
                             schedule_arch=profile.schedule_arch)


# W32-S1B M5 Ultra DRAM streams in GB/s, ordered read, write, mixed.
M5U_REALIZED_BW_GBS = (1017.82, 1025.87, 1049.77)


# Reference data is self-contained so importing the IR needs neither an SDK
# nor a checkout of the experiment receipts. Unprobed rates are projections,
# not measurements.
# brief_selkie_general_hw_knowledge_workshop.md, tables 1 and 2.
def _apple_reference(*, accelerated):
    if accelerated:
        cores, dies, regs = 80, 2, 128
        main = _main_memory(256 << 30, *M5U_REALIZED_BW_GBS)
        cache = _cache_level(128 << 20, 2200.)
        coherent, local = 35., 4500.  # low end of the measured L1 spill bandwidth
        shape = (16, 16, 16)
        atoms = (_alu(32.95), *(
            _matrix_atom(dtype, dtype, rate, shape, small_m=8, align=(8, 16, 16))
            for dtype, rate in (("s8", 261.5), ("bf16", 132.3), ("fp16", 132.3), ("fp8", 132.))
        ), _matrix_atom("s8_s4", "s8", 212., shape, weight="s4", small_m=8),
            _matrix_atom("fp32_relaxed", "fp32", 112.9, shape, relaxed_math=True),
            _matrix_atom("fp32_strict", "fp32", 27.5, shape, is_emulated=True))
        laws = (StagingLaw("s8", "unpacked", "nt", "direct_global", 225.7, 16),
                StagingLaw("s8", "unpacked", "nt", "sram_staged", 224.2, 16,
                           barriers_per_k=2, smem_bytes=2 * 16 * 16),
                StagingLaw("s8", "prepacked", "nt", "direct_global", 225.7, 16),
                StagingLaw("s4", "prepacked", "col_panel64", "direct_global", 212., 16),
                StagingLaw("s4", "prepacked", "nt", "direct_global", 212., 16))
        # One store + reload of a 16 x 16 accumulator per extra call. The
        # four-way ILP probe lost 78% throughput when this escaped L1.
        ilp, penalty, spill, drain = 2, 1 / (1 - .78), 2 * 16 * 16 * 4, 0
        issue, serial, wins = .43, 6.5, 14
        dvfs = DvfsLaw(2.55, 1., 40., 0.)
    else:
        cores, dies, regs = 40, 1, 80
        main = _main_memory(64 << 30, 380., 340., 355.)
        cache = _cache_level(48 << 20, 980.)
        coherent, local = 30., cache.rw_gbs
        # The stored weight is eight bits. Widen to half in threadgroup memory.
        shape = (8, 8, 8)
        atoms = (_alu(11.), _matrix_atom("fp16", "fp16", 5., shape),
                 _matrix_atom("s8", "fp16", 6., shape, weight="s8",
                              operand_spaces=("scratchpad",)))
        laws = (StagingLaw("s8", "unpacked", "nt", "sram_staged", 6., 8,
                           barriers_per_k=2, smem_bytes=8 * 8 * 2),)
        ilp, penalty, spill, drain = 1, 1., 0, 512
        issue, serial, wins = .45, 6., 13
        dvfs = DvfsLaw(1., 1., 0., 0.)
    size = 32 << 10
    shared = MemoryLevel("shared", "scratchpad", "group_shared", 2, size, size,
                         local, local, local, alloc_cap_bytes=size, unified_with_cache=True,
                         bank_conflict_slowdown=1.008 if accelerated else 1.)
    execution = ExecutionConstraints(cores, dies, 32, 1024, 1024, regs * 1024, regs, 31,
                                     ilp, 1., penalty, spill, 4, drain, staging_laws=laws)
    # Count delta_us < 0 in target._projection's 8 fan-ins x 3 domain
    # counts at 4096 bytes per stripe (14 of 24 and 13 of 24 respectively).
    sync = SyncGraphCapability(issue, serial, .05, .43, 0., 0., issue, 0., False,
                               False, 0., True, wins / 24, has_concurrent_epochs=accelerated,
                               has_intra_encoder_concurrency=None if accelerated else False,
                               fork_join_event_us=25.2 if accelerated else 0.)
    if accelerated:
        sync = replace(sync, supports_indirect_cb=True, single_core_read_gbs=8.,
                       ltw_max_coherent_bytes=393_216, direct_encode_us_per_op=.29,
                       indirect_encode_us_per_op=.055, indirect_gpu_delta_us_per_op=.73,
                       indirect_gpu_delta_us_per_segment=3.3,
                       has_multi_cb_barrier_isolation=True,
                       cross_stream_event_us=25.2,
                       supports_device_forward_progress=False)
    return HardwareKnowledge(MemoryHierarchy((main, cache, shared), coherent, unified_host_memory=True), atoms,
                             execution, sync, dvfs, fused_panel_ratio=.437 / .531 if accelerated else 1.)


def _tpu_reference(d, ram, dram, vmem, cap, bw, host, bf16, s8, alu, *,
                   dma_overlap=.75, issue=7., drain=3., bf16_resident=None, s8_resident=None,
                   h2d=24., d2h=22., host_latency=19.):
    main = _main_memory(ram, *dram)
    levels = _vmem_levels(vmem, cap, bw, dma_overlap, host, h2d, d2h, host_latency)
    atoms = _with_packed_weights((_mxu_atom("bf16", "bf16", bf16, d, resident=bf16_resident),
                                  _mxu_atom("s8", "s8", s8, d, resident=s8_resident), _alu(alu)))
    execution = ExecutionConstraints(1, 1, 1, 1, 1, 1, 1, 1, 1, 1., 1., 0, 1,
                                     requires_explicit_staging=True,
                                     supports_split_k_single_core=False,
                                     staging_laws=_dma_laws(atoms))
    sync = SyncGraphCapability(issue, drain, 0., 0., 0., 0., issue, 0., True, False, 0., False, 0.)
    return HardwareKnowledge(MemoryHierarchy((main, *levels), bw), atoms, execution,
                             sync, DvfsLaw(1., 1., 0., 0.))


def hw_from_tpu_stage1_receipt(mem_report: dict, mxu_report: dict | None = None, *,
                               hbm_bytes: int | None = None, vmem_bytes: int | None = None,
                               vmem_limit_bytes: int | None = None, mxu_dim: int | None = None,
                               host_ram_bytes: int = 48 << 30,
                               alu_tops: float | None = None) -> HardwareKnowledge:
    """Lift memory and matrix ceilings from a combined report or two successful reports."""
    geometry = dict(hbm_bytes=hbm_bytes, vmem_bytes=vmem_bytes,
                    vmem_limit_bytes=vmem_limit_bytes, mxu_dim=mxu_dim)
    metadata = {k: v for k, v in geometry.items() if v is not None}
    _ints(*metadata.values())
    if alu_tops is not None:
        _rates(alu_tops)
    required = ("hbm_read_gbs", "vmem_bw_gbs", "mxu_bf16_tflops", "mxu_i8_tops")
    optional = ("hbm_write_gbs", "hbm_rw_gbs", "pallas_bf16_tflops", "pallas_i8_tops",
                "dma_overlap_eff", "dispatch_overhead_us", "dispatch_intercept_us")
    aliases = {"vmem_4mib_gbs": "vmem_bw_gbs", "mxu_s8_tops": "mxu_i8_tops"}
    canonical_groups = ("ceilings", "hbm", "vmem", "mxu", "dma_overlap", "pallas")
    canonical_keys = frozenset(("vmem_bw_gbs", "mxu_i8_tops", *optional))
    rates = {}
    canonical = False

    def checked(row, field):
        if not isinstance(row, dict):
            raise ValueError(f"invalid Stage-1 {field}")
        if row.get("synthetic", False) is not False or row.get("mode", "live") != "live":
            raise ValueError(f"synthetic or non-live Stage-1 {field}")
        if (row.get("verdict", "✓") != "✓"
                or any(row.get(k) for k in ("errors", "failures", "failure_reasons", "error"))):
            raise ValueError("expected a successful live Stage-1 receipt")
        if "num_devices" in row and (type(row["num_devices"]) is not int or row["num_devices"] != 1):
            raise ValueError("expected num_devices=1")
        return row

    def reconcile(row, *, target=False):
        # Two probe arms can have different names while describing the same device.
        identity = ("arch", "device_kind", "platform", "num_devices", "sku", "device_uuid")
        if target:
            identity += ("name", "chip", "model")
        for name in (*geometry, *identity, "nominal_vmem_mib", "mosaic_limit_bytes"):
            if name not in row:
                continue
            value = row[name]
            if name == "nominal_vmem_mib":
                _ints(value)
                metadata[name] = value
                name, value = "vmem_bytes", value << 20
            elif name == "mosaic_limit_bytes":
                name = "vmem_limit_bytes"
            if name in geometry or name == "num_devices":
                _ints(value)
            else:
                _names(value)
            if metadata.setdefault(name, value) != value:
                raise ValueError(f"conflicting Stage-1 target metadata for {name}")
        if target:
            recognized = ("jax_version", "jaxlib_version", "libtpu_version",
                          "driver_version", "runtime_version", "sdk_version",
                          "accelerator_type")
            for name, value in row.items():
                if name not in recognized and not name.endswith("_ACCELERATOR_TYPE"):
                    continue
                if value is not None:
                    _names(value)
                if metadata.setdefault(name, value) != value:
                    raise ValueError(f"conflicting Stage-1 target metadata for {name}")

    def ingest(report):
        nonlocal canonical
        if checked(report, "report").get("verdict") != "✓":
            raise ValueError("expected a successful Stage-1 receipt")
        if any(key in report for key in canonical_groups):
            canonical = True
        audit = checked(report.get("pallas", {}), "pallas")
        cases = audit.get("cases", {})
        if audit.get("passed", True) is not True or not isinstance(cases, dict):
            raise ValueError("failed Pallas verification")
        for case in cases.values():
            checked(case, "Pallas case")
            if case.get("gate5") != "pass" or case.get("mlir") != "pass":
                raise ValueError("failed Pallas verification")
        groups = ("arm2_ceilings", "ceilings", "hbm", "vmem", "mxu")
        rows = [checked(report[key], key) for key in groups if key in report]
        for family in ("dma_overlap", "ragged_moe", "gated_deltanet"):
            if family not in report:
                continue
            group = checked(report[family], family)
            parity = checked(group.get("parity", {}), "parity")
            if parity.get("passed", True) is not True:
                raise ValueError(f"failed {family} parity")
            if family == "dma_overlap":
                rows.append(group)
        for row in (report, *rows):
            reconcile(row)
            for field in ("target", "static_profile_ref"):
                if field not in row:
                    continue
                target = row[field]
                if field == "target" and isinstance(target, str):
                    _names(target)
                    target = {"name": target}
                reconcile(checked(target, field), target=True)
            # Compare raw measurements before clamping overlap or the intercept.
            for key in (*required, *optional, *aliases):
                if key not in row:
                    continue
                if key in canonical_keys:
                    canonical = True
                name, value = aliases.get(key, key), row[key]
                if name in ("dma_overlap_eff", "dispatch_intercept_us"):
                    _numbers(value)
                else:
                    _rates(value)
                if rates.setdefault(name, value) != value:
                    raise ValueError(f"conflicting Stage-1 rate for {name}")

    ingest(mem_report)
    if mxu_report is not None:
        ingest(mxu_report)
    for key in required:
        if key not in rates:
            raise ValueError(f"missing Stage-1 rate for {key}")
    read, bw, bf16, s8 = (rates[key] for key in required)
    kind_dim = None
    if "device_kind" in metadata:
        lowered = metadata["device_kind"].lower()
        matches = {dim for arch_key, dim in TPU_MXU_DIMS.items()
                   if re.search(rf"(?<![a-z0-9])(?:{re.escape(arch_key)}|{re.escape(arch_key[:-1])}\s+lite)(?![a-z0-9])",
                                lowered)}
        if len(matches) > 1:
            raise ValueError("ambiguous Stage-1 target metadata for device_kind")
        kind_dim = next(iter(matches), None)
    nominal = metadata.get("nominal_vmem_mib")
    mxu_dim = metadata.get("mxu_dim")
    if mxu_dim is None:
        mxu_dim = 256 if nominal == 64 else (128 if nominal == 32 else None)
    if mxu_dim is None:
        mxu_dim = TPU_MXU_DIMS.get(metadata.get("arch"))
    if mxu_dim is None:
        mxu_dim = kind_dim
    if mxu_dim is None:
        mxu_dim = 256 if metadata.get("vmem_bytes") == 64 << 20 else 128
    if mxu_dim not in (128, 256):
        raise ValueError("invalid MXU dimension")
    if kind_dim is not None and kind_dim != mxu_dim:
        raise ValueError("conflicting Stage-1 target metadata for mxu_dim")
    validate_tpu_receipt(metadata, mxu_dim)
    large = mxu_dim == 256
    expected_vmem = (64 if large else 32) << 20
    if nominal is not None and nominal != (64 if large else 32):
        raise ValueError("nominal_vmem_mib conflicts with mxu_dim")
    if "vmem_bytes" in metadata and metadata["vmem_bytes"] != expected_vmem:
        raise ValueError("vmem_bytes conflicts with mxu_dim")
    hbm_bytes = metadata.get("hbm_bytes", (32 if large else 16) << 30)
    vmem_bytes = metadata.get("vmem_bytes", expected_vmem)
    vmem_limit_bytes = metadata.get("vmem_limit_bytes", 16 << 20)
    if vmem_limit_bytes > min(vmem_bytes, (48 if large else 16) << 20):
        raise ValueError("vmem_limit_bytes exceeds the Stage-1 allocation ceiling")
    # Legacy read-only reports use the published ratios and rounding.
    dram = (read, rates.get("hbm_write_gbs", round(read * (610 / 690), 2)),
            rates.get("hbm_rw_gbs", round(read * (645 / 690), 2)))
    drain = rates.get("dispatch_overhead_us", 3.)
    if "dispatch_intercept_us" in rates:
        drain = max(.001, rates["dispatch_intercept_us"])
    alu = alu_tops if alu_tops is not None else (bw / 4000. if canonical else 2.1)
    h2d, d2h, host_latency = (None, None, 0.) if canonical else (24., 22., 19.)
    return _tpu_reference(mxu_dim, hbm_bytes, dram, vmem_bytes, vmem_limit_bytes, bw,
                          host_ram_bytes, bf16, s8, alu,
                          dma_overlap=min(1., rates.get("dma_overlap_eff", .75)),
                          issue=rates.get("dispatch_overhead_us", 7.), drain=drain,
                          bf16_resident=rates.get("pallas_bf16_tflops"),
                          s8_resident=rates.get("pallas_i8_tops"),
                          h2d=h2d, d2h=d2h, host_latency=host_latency)


def _mma_rate_key(dtype, m, n, k):
    name = {"fp8": "fp8_e4m3", "fp4": "nvfp4_tcgen05"}.get(dtype, dtype)
    return f"{name}_{m}x{n}x{k}"


def hw_from_nvidia_table(table, row) -> HardwareKnowledge:
    """Use realized SKU observations for sustained work and staging.

    Dense ceilings exclude the 2:4 sparsity multiplier.
    """
    # Burst sources include NVIDIA Ada Appendix D, H100 SXM specifications,
    # Lenovo Press LP2226 (B200 SXM) and the JAX Scaling Book GPU table.
    main = _main_memory(int(row["ram_gib"] * 2**30), row["dram_read_gbs"], row["dram_write_gbs"],
                        row["dram_rw_gbs"])
    cache = _cache_level(int(row["l2_mib"] * 2**20), row["l2_gbs"])
    # Infer the SM clock sum from FP32 FMA throughput (two ops per lane/cycle).
    alu = row["alu_f32_tops"]
    local = alu * 1000 / (2 * table["fp32_lanes"]) * 32 * 4
    size = table["shared_pool_bytes"]
    scratch = MemoryLevel("shared", "scratchpad", "group_shared", 2, size, size,
                          local, local, local, alloc_cap_bytes=table["shared_bytes"],
                          unified_with_cache=True, bank_width_bytes=4, num_banks=32,
                          bank_conflict_slowdown=32., async_copy=table["has_cp_async"])
    memory = MemoryHierarchy((main, cache, scratch), row["bw_coh_1tg_gbs"])

    burst = row.get("burst_tops", {})
    atoms = [replace(_alu(alu), burst_tops=burst.get("fp32", alu))]
    laws = []
    shapes = dict(table["mma_shapes"])
    tf32 = row.get("tf32_tops", table.get("tf32_tops"))
    if tf32 is not None:
        shapes["tf32"] = (16, 8, 8)
    for name, shape in shapes.items():
        dtype = {"fp8_e4m3": "fp8", "nvfp4_tcgen05": "fp4"}.get(name, name)
        rate = tf32 if dtype == "tf32" else row["matrix_tops"][_mma_rate_key(dtype, *shape)]
        atom = _matrix_atom(dtype, dtype, rate, shape, relaxed_math=dtype == "tf32",
                            operand_spaces=("scratchpad",))
        atoms.append(replace(atom, burst_tops=burst.get(dtype, rate)))
        m, n, k = shape
        laws.append(StagingLaw(dtype, "unpacked", "nt", "sram_staged", rate, k,
                               barriers_per_k=2, smem_bytes=(m + n) * k * atom.a_bits // 8))
    warp = table["warp_size"]
    execution = ExecutionConstraints(
        row["cores"], row.get("dies", 1), warp, table["max_threads"],
        warp * table["max_warps_per_core"], 65536, table["max_vgprs"], table["max_bindings"],
        1, 1., 1., 0, 4, staging_laws=tuple(laws),
        tmem_bytes_per_sm=table.get("tmem_bytes_per_sm", 262144 if "nvfp4_tcgen05" in shapes else 0))
    # At full overlap a dependent launch can hide one issue interval.
    issue, pdl = row["issue_us"], table["has_pdl"]
    sync = SyncGraphCapability(issue, row["serial_drain_us"], 0., 0., row["graph_us"], 0.,
                               issue, row["event_us"], True, pdl, issue if pdl else 0., True, 0.,
                               supports_device_forward_progress=pdl, has_intra_encoder_concurrency=False,
                               has_graph_fork_join=True, fork_join_event_us=row["event_us"])
    return HardwareKnowledge(memory, tuple(atoms), execution, sync, DvfsLaw(1., 1., 0., 0.))


def _cuda_reference(sku):
    table = load_nvidia_table(sku.rsplit("_", 1)[1])
    return hw_from_nvidia_table(table, table["profiles"][sku])


_REFERENCE_BUILDERS = reference_builders(
    integrated=_apple_reference, legacy=_t4_reference, discrete=_cuda_reference,
    matrix128=lambda: _tpu_reference(128, 16 << 30, (682.46, 603.33, 637.95),
                                     32 << 20, 16 << 20, 3025.51, 48 << 30, 117.52, 209.93, 2.1),
    matrix256=lambda: _tpu_reference(256, 32 << 30, (1380., 1220., 1290.),
                                     64 << 20, 48 << 20, 17400., 176 << 30, 610., 1120., 4.35),
)
REFERENCE_HW_NAMES = tuple(_REFERENCE_BUILDERS)


def reference_hw_knowledge(name: str) -> HardwareKnowledge:
    """Return a portable reference, never a replacement for a live probe."""
    return _REFERENCE_BUILDERS[name]()
