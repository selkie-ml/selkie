"""Device timing in microseconds internally, milliseconds at the round interface.

Measured rates are already realized. A single bounded family coefficient may
scale the resource envelope. It never scales issue, synchronization or host time.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from math import ceil, exp, gcd, isfinite, lcm, log2
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np

from ._schedule import Schedule
from .hw_knowledge import (CalibrationPoint, EngineLink, EngineSpec, FabricSpec,
                           HardwareKnowledge, PlatformKnowledge, _ints, _numbers,
                           harmonic_cache_hit_rate, hw_with_runtime_overlay)
from .schedule import (Runtime, TPU_MAX_VMEM_BYTES, TPU_STAGE_GUARD, load_metal4_overlay,
                       native_runtime as _native_runtime, schedule_arch, validate_runtime_overlay)
from .target import (CalibrationCoeffs, PhysicalCalibrationOverlay, SYNTHETIC_M5U_PROFILE,
                     SkuFingerprint, TargetProfile, apply_tier_b_overlay, load_physical_overlay,
                     replace_profile_consistent)


def _coerce_physical_overlay(overlay, expected_sku=None):
    if isinstance(overlay, (str, Path)):
        return load_physical_overlay(overlay, expected_sku=expected_sku)
    if overlay is not None and not isinstance(overlay, PhysicalCalibrationOverlay):
        raise TypeError("expected a PhysicalCalibrationOverlay or path")
    return overlay


def _resolve_physical_profile(profile, physical_overlay, expected_sku=None):
    overlay = _coerce_physical_overlay(physical_overlay, expected_sku)
    if overlay is not None:
        profile = apply_tier_b_overlay(profile, overlay, expected_sku=expected_sku)
    return profile, overlay


# Same prior as the analytical coherent fold in TargetProfile._join_model.
_STEP_US = .014
# Three partial loads, empty and poison checks, max, two subtract/exp pairs,
# then two products and an add for each of mass and four numerator lanes.
_RESCALE_STEPS = 3 + 2 + 2 + 1 + 2*2 + 3*(1+4)


METAL4_DIRECT_EXEC_WAR_DRAIN_US = 2.08


def apply_metal4_overlay(profile: TargetProfile, runtime: str,
                         metal4_overlay: dict | None = None) -> tuple[TargetProfile, dict, dict]:
    """Return the calibrated profile, selected runtime and complete calibration table."""
    runtime = _native_runtime(runtime)
    validate_runtime_overlay(profile)
    metal4_overlay = load_metal4_overlay() if metal4_overlay is None else deepcopy(metal4_overlay)
    rt = metal4_overlay["runtimes"][runtime]
    # Flat fixtures use the reference compute projection. Keep their hardware
    # implicit so the overlay changes only dispatch and synchronization.
    hw = profile.hw
    has_graph = rt["icb_segments"] > 0
    if hw is not None:
        hw = hw_with_runtime_overlay(hw, issue_us=rt["issue_us"], serial_drain_us=rt["drain_us"],
                                     graph_launch_us=rt["graph_us"], has_graph=has_graph)
    updated = replace(profile, hw=hw, issue_us=rt["issue_us"], serial_drain_us=rt["drain_us"],
                      enc_switch_us=0., graph_us=rt["graph_us"], has_graph=has_graph)
    return updated, rt, metal4_overlay


def _lookup_host_us(rt, M, domain):
    """Round intermediate sensitivity widths up to the next compiled bucket."""
    bucket = "1" if M == 1 else "4" if M <= 4 else "8"
    hosts = rt["host_us"][bucket]
    return hosts.get(domain, hosts["default"])


def _tile_quanta(atom):
    """Physical issue dimensions, independent of useful small-M rows."""
    return (lcm(atom.align_m, atom.atom_m), lcm(atom.align_n, atom.atom_n),
            lcm(atom.align_k, atom.atom_k))


def _tile_aligned(atom, m, n, k):
    return all(type(x) is int and x > 0 and x % step == 0
               for x, step in zip((m, n, k), _tile_quanta(atom)))


def _scratchpad_capacity(scratch):
    return (scratch.alloc_cap_bytes or scratch.full_hit_bytes) if scratch else 0


@dataclass(frozen=True, slots=True)
class _SyncCosts:
    """Analytic edge costs shared by the simulator and the lowering pass."""
    hw: HardwareKnowledge

    @property
    def saved_us(self):
        sync = self.hw.sync
        return max(0., sync.serial_drain_us + sync.issue_us)

    @property
    def core_gbs(self):
        mem = self.hw.memory
        cache = mem.outer_cache()
        rate = mem.coherent_1tg_gbs
        if cache:
            rate = min(rate, cache.read_gbs / self.hw.execution.cores)
        return self.hw.sync.single_core_read_gbs or rate

    @property
    def coherent_cap(self):
        cache = self.hw.memory.outer_cache()
        return self.hw.sync.ltw_max_coherent_bytes or (
            min(cache.full_hit_bytes // 128, 393_216) if cache else 0)

    def chain_delta(self, weight_bytes, barriers_saved, parallel_read_us, serial_passes, grid=1):
        _ints(weight_bytes, barriers_saved, minimum=0)
        _ints(serial_passes, grid)
        _numbers(parallel_read_us)
        mem = self.hw.memory
        rate = (mem.outer_cache() or mem.main_level()).read_gbs
        serial = weight_bytes * serial_passes / (1000. * self.core_gbs)
        aggregate = grid * weight_bytes * serial_passes / (1000. * rate)
        return max(serial, aggregate) - parallel_read_us - barriers_saved * self.saved_us

    def ltw_delta(self, fanin, domains, coherent_bytes_per_tg, barriers_saved,
                  consumer_weight_bytes, parallel_read_us, serial_passes):
        _ints(fanin, minimum=2)
        _ints(domains, serial_passes)
        _ints(coherent_bytes_per_tg, barriers_saved, consumer_weight_bytes, minimum=0)
        _numbers(parallel_read_us)
        waves = ceil(domains / self.hw.execution.cores)
        coherent = waves * fanin * coherent_bytes_per_tg / (1000. * self.hw.memory.coherent_1tg_gbs)
        tail = waves * consumer_weight_bytes * serial_passes / (1000. * self.core_gbs)
        return coherent + max(0., tail - parallel_read_us) + .50 - barriers_saved * self.saved_us


def _reuse_bytes(atom, m, reuse_k):
    return (m * reuse_k * atom.a_bits + 7) // 8


def _swizzle_fits(cache, group, strip_bytes):
    if type(group) is not int or group < 1:
        return False
    return group == 1 or (cache is not None and 0 < group * strip_bytes <= cache.full_hit_bytes)


def ogate_nax_schedule(m: int, *, sliding: bool, capacity: int, k: int = 2304) -> tuple[int, int]:
    """Return (simdgroups, split_k) for the split output-gate matrix kernel."""
    if any(type(x) is not int or x < 1 for x in (m, capacity, k)):
        raise ValueError("Expected positive integer m, capacity and k")
    if type(sliding) is not bool:
        raise ValueError("Expected boolean sliding flag")
    if sliding:
        sg, sk = (2, 2) if m == 1 else (8, 2 if m <= 4 else 4)
    elif m == 1:
        sg, sk = (2, 4) if capacity <= 2048 else (4, 2)
    else:
        sg, sk = 8, 4 if m <= 4 or capacity <= 2048 else 2
    if k % (32 * sk):
        sk = next((s for s in (4, 2, 1) if k % (32 * s) == 0), 1)
    return sg, sk


def global_flash_splits(capacity: int) -> int:
    """Return the fixed global FlashAttention split count for a KV cache capacity."""
    if type(capacity) is not int or capacity < 1:
        raise ValueError("Expected positive integer KV capacity")
    if capacity <= 1024:
        return 0
    return 20 if capacity <= 4096 else 32


@dataclass(frozen=True, slots=True)
class MultiStreamSpec:
    """One decode round. Context lengths include the optional shared prefix.

    Active lanes come first. Positions override ctx with individual lengths.
    M counts verified rows per lane and E_L counts expected committed tokens.
    """
    B: int
    ctx: int = 2048
    active_B: int | None = None
    positions: tuple[int, ...] | None = None
    M: int = 1
    E_L: float = 1.0
    topology: Literal["synchronous", "lockstep"] = "synchronous"
    kv_mode: Literal["private", "shared_prefix"] = "private"
    prefix_len: int = 0
    shared_phase: Literal["step0", "all_steps", "steady"] = "steady"
    lm_head_tile_m: int | None = None
    domain: str = "greedy"
    max_ctx: int | None = None
    shared_prefix_cache_hit: float = 1.0

    def __post_init__(self):
        if self.active_B is None:
            object.__setattr__(self, "active_B", self.B)
        if any(type(n) is not int or n < 1 for n in (self.B, self.active_B, self.ctx, self.M)):
            raise ValueError("B, active_B, ctx and M must be positive integers")
        if self.active_B > self.B:
            raise ValueError("active_B cannot exceed B")
        if self.topology not in ("synchronous", "lockstep") or (
                self.topology == "lockstep" and self.B % 3):
            raise ValueError("expected synchronous or lockstep with B divisible by three")
        if self.kv_mode not in ("private", "shared_prefix"):
            raise ValueError("unknown kv_mode")
        if self.shared_phase not in ("step0", "all_steps", "steady"):
            raise ValueError("unknown shared_phase")
        if type(self.prefix_len) is not int or self.prefix_len < 0:
            raise ValueError("prefix_len must be a nonnegative integer")
        prefix = self.prefix_len if self.kv_mode == "shared_prefix" else 0
        if self.positions is None:
            if self.ctx < prefix:
                raise ValueError("shared prefix exceeds context")
        elif (type(self.positions) is not tuple or len(self.positions) not in (self.active_B, self.B)
              or any(type(n) is not int or n < 0 for n in self.positions)
              or min(self.positions[:self.active_B]) < prefix):
            raise ValueError("positions must contain a valid length for each active stream")
        if (type(self.E_L) not in (float, int) or not isfinite(self.E_L)
                or self.E_L <= 0 or self.E_L > self.M):
            raise ValueError("E_L must be finite and in (0, M]")
        if self.lm_head_tile_m is not None and (
                type(self.lm_head_tile_m) is not int or self.lm_head_tile_m not in (16, 32)):
            raise ValueError("lm_head_tile_m must be 16 or 32")
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("expected a nonempty domain")
        max_len = max(self.positions[:self.active_B]) if self.positions is not None else self.ctx
        if self.max_ctx is not None and (type(self.max_ctx) is not int or self.max_ctx < max(max_len, prefix)):
            raise ValueError("max_ctx must be an integer >= max(active_len, prefix_len)")
        if (type(self.shared_prefix_cache_hit) not in (float, int)
                or not isfinite(self.shared_prefix_cache_hit)
                or not 0.0 <= self.shared_prefix_cache_hit <= 1.0):
            raise ValueError("shared_prefix_cache_hit must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class MultiStreamReport:
    """Times per round (one macro-step for lockstep), rates per committed token."""
    spec: MultiStreamSpec
    active_B: int
    M_eff: int
    u_nvfp4: float
    u_mxfp8: float
    expected_runs_r8: float
    hw_gpu_ms: float
    agx_gpu_ms: float
    wall_ms: float
    agg_tok_s: float
    itl_ms: float
    itl_tok_s: float
    state_bytes: int
    bytes_per_tok: float
    lm_head_tile_m: int
    lm_head_sweeps: int
    breakdown_ms: dict[str, float]
    allocated_state_bytes: int = 0


def _stream_kv(spec):
    """Return logical state, allocated state, DRAM KV read bytes, and issued query bytes."""
    b = spec.active_B
    shared = spec.kv_mode == "shared_prefix"
    prefix = spec.prefix_len if shared else 0
    lengths = spec.positions[:b] if spec.positions else (spec.ctx,)
    copies = 1 if spec.positions else b
    suffix = [n - prefix for n in lengths]

    # FP8 K and V, eight 128-wide heads. The sliding ring retains at most
    # 1024 keys. Its common read is the union of all still-visible prefix tails.
    def kv(sliding, global_):
        return 2 * 8 * 128 * (40 * sliding + 8 * global_)

    conv_per_lane = 48 * 3 * (2 * 1024 + 2 * 2304) * 4  # 3,833,856 B/lane
    tails = copies * kv(sum(min(n, 1024) for n in suffix), sum(suffix))
    common = kv(min(prefix, max(0, 1024 - min(suffix))), prefix)
    queries = copies * kv(sum(min(n, 1024) for n in lengths), sum(lengths))
    state = kv(min(prefix, 1024), prefix) + tails + b * conv_per_lane
    # Physical episode slab allocation: 16 physical slots (or B if B > 16) at max_ctx
    # plus shared prefix KV & conv slabs when shared_prefix is enabled.
    cap_slots = max(16, spec.B)
    cap_ctx = spec.max_ctx if spec.max_ctx is not None else max(max(lengths), spec.ctx)
    allocated = cap_slots * (kv(1024, cap_ctx) + conv_per_lane)
    if shared and prefix > 0:
        allocated += kv(1024, prefix) + conv_per_lane
    # Effective DRAM KV traffic interpolates between unique bytes (cache_hit=1)
    # and uncached shader-issued reads (cache_hit=0) on the shared prefix.
    unique_reads = common + tails
    eff_reads = unique_reads + (1.0 - spec.shared_prefix_cache_hit) * max(0.0, queries - unique_reads)
    if spec.topology == "lockstep":
        lock_issued = queries / 3
        lock_unique = min(lock_issued, common / 2 + tails / 3)
        lock_eff = lock_unique + (1.0 - spec.shared_prefix_cache_hit) * max(0.0, lock_issued - lock_unique)
        return state, allocated, lock_eff, lock_issued
    return state, allocated, eff_reads, queries


@dataclass(frozen=True, slots=True)
class TransformerLayerSpec:
    """A stack of identical decoder layers with explicit projection dimensions."""
    d_model: int
    qkv_out: int
    o_in: int
    o_out: int
    ffn_hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ctx: int = 2048
    M: int = 1
    layers: int = 1
    dtype: str = "fp16"
    fused_epilogue: bool = False
    gated_mlp: bool = True
    masked_sdpa: bool = True
    kv_bytes_per_elem: int = 2

    def __post_init__(self):
        dimensions = (self.d_model, self.qkv_out, self.o_in, self.o_out, self.ffn_hidden,
                      self.heads, self.kv_heads, self.head_dim, self.ctx, self.M, self.layers,
                      self.kv_bytes_per_elem)
        if any(type(value) is not int or value <= 0 for value in dimensions):
            raise ValueError("Expected positive integer layer dimensions and KV element size")
        if self.dtype not in ("fp16", "bf16", "int8", "s8", "fp8", "fp4", "fp32"):
            raise ValueError(f"Unsupported layer dtype {self.dtype!r}")
        if any(type(flag) is not bool for flag in
               (self.fused_epilogue, self.gated_mlp, self.masked_sdpa)):
            raise ValueError("Expected boolean layer options")


@dataclass(frozen=True, slots=True)
class TransformerLayerCost:
    """Predicted milliseconds for the whole stack, including dispatch overhead."""
    norm_ms: float
    qkv_ms: float
    attn_ms: float
    o_proj_ms: float
    mlp_ms: float
    launch_ms: float
    total_ms: float
    atom_tag: str
    use_graph: bool
    tdp_scale: float


@dataclass(frozen=True, slots=True)
class OpSpec:
    """One dispatch. Reusable bytes are a subset of the total physical reads."""
    family: str
    grid: int
    read_bytes: float
    write_bytes: float = 0
    reusable_bytes: float = 0
    live_bytes: float = 0
    reuse_distance: float = 0
    alu_ops: float = 0
    M: int = 0
    N: int = 0
    K: int = 0
    schedule: Schedule = Schedule()
    matrix: str = "s8"
    latency_us: float = 0
    residency: str = "heavy"


@dataclass(frozen=True, slots=True)
class OpCost:
    us: float
    memory_us: float
    compute_us: float
    waves: int
    slc_hit: float
    dram_bytes: float
    l2_bytes: float
    serial_us: float
    alu_us: float
    matrix_us: float
    matrix_ops: int
    eta_pipe: float


def pareto_front(costs):
    """Stable non-dominated indices, minimizing time, bytes and numeric tier."""
    if not len(costs):
        return []
    x = np.asarray(costs, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite time, memory and numeric cost triples")
    # In lexicographic order only earlier points can dominate. Keep ties.
    front, best = [], {}
    previous = None
    for index in np.lexsort(x.T[::-1]):
        key = tuple(x[index])
        _, memory, tier = key
        if key == previous or not any(t <= tier and b <= memory for t, b in best.items()):
            front.append(int(index))
            best[tier] = memory
            previous = key
    return front


@dataclass(frozen=True, slots=True)
class TpuStage:
    """One physical step, repeated sequentially within a compiled executable.

    With no logical shape, matrix_ops is already expressed in the rate's basis.
    Launch, transfer and dependency counts describe the whole executable.
    """
    family: str
    read_bytes: int
    write_bytes: int
    vmem_traffic_bytes: int
    vmem_live_bytes: int
    matrix_ops: int
    matrix_rate_key: str
    vpu_ops: int
    vpu_rate_key: str
    tiles: int
    buffers: int
    sequential_steps: int = 1
    launches: int = 1
    serial_edges: int = 0
    ici_bytes: int = 0
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    split_k: int = 1
    block_shapes: tuple[tuple[int, ...], ...] = ()
    logical_m: int = 0
    logical_n: int = 0
    logical_k: int = 0
    tile_m: int = 0
    ple_host_overlap_us: float = 0.


@dataclass(frozen=True, slots=True)
class TpuStageCost:
    hbm_us: float
    vmem_us: float
    matrix_us: float
    vpu_us: float
    compute_us: float
    overlap_us: float
    body_us: float
    issue_us: float
    serial_drain_us: float
    ici_us: float
    h2d_us: float
    d2h_us: float
    total_us: float
    matrix_ops: int

    @property
    def mxu_us(self):
        return self.matrix_us

    @property
    def us(self):
        return self.total_us


def _transfer_us(size, bandwidth, latency):
    if not size:
        return 0.
    if bandwidth is None or latency is None:
        raise ValueError("missing transfer bandwidth or latency")
    return latency + size / (1000 * bandwidth)


def _tpu_ops(stage, dim):
    m, n, k = stage.logical_m, stage.logical_n, stage.logical_k
    if not (m or n or k):
        return stage.matrix_ops
    if min(m, n, k) <= 0:
        raise ValueError("partial matrix shape")
    if "_useful_" in stage.matrix_rate_key:
        if not stage.matrix_rate_key.endswith(f"_useful_m{m}_n{n}_k{k}"):
            raise ValueError("wrong shape for useful matrix rate")
        return 2*m*n*k
    tile = stage.tile_m or dim
    return 2 * ceil(m/tile)*tile * ceil(n/dim)*dim * ceil(k/dim)*dim


@dataclass(frozen=True, slots=True, eq=False)
class _StageSequence:
    """Cache key for a compiler-owned immutable sequence, without rehashing every op."""
    stages: tuple[TpuStage, ...]

    def __hash__(self):
        return id(self.stages)

    def __eq__(self, other):
        return isinstance(other, _StageSequence) and self.stages is other.stages


@lru_cache(maxsize=16)
def _prepared_costs(profile, sequence, physical_overlay_sha256="", regime_key=()):
    # Only static hardware and work counts enter this cache. Keep host
    # overlap and round totals outside it, as they vary between invocations.
    # The caller already applied Tier B. Preserve the remaining pricing inputs
    # even when two artifacts yield identical hardware rates.
    sim = SelkieSim(profile)
    sim.physical_overlay_sha256 = physical_overlay_sha256
    sim._regime_key = regime_key
    # Dataclass equality aliases True, 1 and 1.0. Validate every stage
    # before reusing an equal geometry's price.
    unique = {}
    for stage in sequence.stages:
        sim._validate_tpu_stage(stage)
        if stage not in unique:
            unique[stage] = sim._price_tpu_stage(stage)
    return tuple(map(unique.__getitem__, sequence.stages))


@dataclass(frozen=True, slots=True)
class HeteroOp:
    """One visit. Weight traffic and N include the selected experts only."""
    op_id: str
    op_kind: str
    family: str
    M: int
    N: int
    K: int
    weight_codec: str
    weight_bytes_native: int
    act_in_bytes: int
    act_out_bytes: int
    dynamic_routing: bool = False
    stateful_recurrent: bool = False
    requires_fp32_range: bool = False
    fp16_safe: bool = True
    active_experts: int = 0
    total_experts: int = 0
    preds: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class HeteroRegion:
    region_id: int
    engine_idx: int
    op_indices: tuple[int, ...]
    mode: str
    spatial_bucket: int = 0
    async_depth: int = 1
    instances: int = 1
    cout_shards: int = 1
    shard_fractions: tuple[float, ...] = ()
    sram_spilled: bool = False
    estimated_us: float = 0.
    reason: str = ""
    shard_engine_idx: int = -1


@dataclass(frozen=True, slots=True)
class HeteroBoundary:
    src_region: int
    dst_region: int
    src_engine: int
    dst_engine: int
    nbytes: int
    cast_needed: bool
    exposed_us: float


@dataclass(frozen=True, slots=True)
class HeteroProgram:
    model_name: str
    ops: tuple[HeteroOp, ...]
    regions: tuple[HeteroRegion, ...]
    boundaries: tuple[HeteroBoundary, ...]
    total_weight_bytes: int
    state_bytes: int
    scratch_bytes: int
    m: int
    ctx: int
    e_l: float = 1.
    extrapolated: bool = False


@dataclass(frozen=True, slots=True)
class PlatformReport:
    """Wall time is the union of engine busy time plus exposed boundary time.

    Solo host time and speedup are both zero if the primary pool lacks the
    arithmetic needed to run the whole program.
    """
    model_name: str
    platform_id: str = field(compare=False)
    m: int
    ctx: int
    e_l: float
    cpu_busy_ms: float
    accel_busy_ms: float
    overlap_ms: float
    boundary_ms: float
    wall_ms: float
    solo_host_ms: float
    speedup_vs_host: float
    peak_ram_bytes: int
    ram_budget_bytes: int
    fits_ram: bool
    tok_per_s: float
    per_engine_ms: tuple[float, ...]
    region_costs_us: tuple[float, ...]
    gpu_used: bool = False
    extrapolated: bool = False

    def to_dict(self):
        return asdict(self)


_POOL_DOTS = {
    "bf16_f32": "bf16/bf16/f32", "bf16_bf16": "bf16/bf16/bf16",
    "fp16_f32": "fp16/fp16/f32", "fp16_fp16": "fp16/fp16/fp16",
    "fp32": "f32/f32/f32", "s8_s32": "s8/s8/s32",
}
_POOL_RATES = {
    "bf16": ("bf16_f32", "bf16_bf16"), "fp16": ("fp16_f32", "fp16_fp16"),
    "f32": ("fp32",), "fp32": ("fp32",),
    "w8a8": ("s8_s32",), "s8": ("s8_s32",), "int8": ("s8_s32",),
}
_DEQUANT_CODECS = ("q4_g64", "nvfp4", "mxfp8")


def _pool_math(engine, op):
    """Select a measured gather or a dot with matching operands, accumulator and rate."""
    codec = op.weight_codec
    if codec not in engine.codecs:
        return None
    gather = next((g for g in engine.gathers if g.codec == codec), None)
    keys = ("fp32", "bf16_f32") if codec in _DEQUANT_CODECS else _POOL_RATES.get(codec, ())
    rate = next((r for key in keys if _POOL_DOTS[key] in engine.dots
                 for r in engine.gemm_tops if r.key == key), None)
    if rate is None and codec not in _DEQUANT_CODECS:
        return None
    if gather and (op.M <= 4 or rate is None):
        return gather.sustained_tops, gather
    return (rate.tops, None) if rate else None


def pool_supports_op(engine: EngineSpec, op: HeteroOp) -> bool:
    """Weightless non-matrix operations need no matrix arithmetic capability."""
    return bool(engine.pool) and ((op.op_kind != "Linear" and not op.weight_bytes_native)
                                  or _pool_math(engine, op) is not None)


def predict_pool_op(engine: EngineSpec, op: HeteroOp, *, workers: int | None = None) -> dict:
    """Warm pool roofline. Stream weights once and allow cache reuse on activations."""
    pool, = engine.pool
    weight = op.weight_bytes_native
    act = op.act_in_bytes + op.act_out_bytes
    arithmetic = _pool_math(engine, op)
    if arithmetic is None and (op.op_kind == "Linear" or weight):
        raise ValueError(f"no compatible dot and rate for {op.weight_codec!r}")
    tops, gather = arithmetic or (0., None)
    if workers is None:
        workers = (pool.workers[0] if weight + act < pool.switch_bytes else
                   pool.workers[min(1, len(pool.workers)-1)] if gather and op.M <= 4
                   else pool.workers[-1])
    if type(workers) is not int or workers <= 0:
        raise ValueError("expected a positive worker count")
    workers = min(workers, pool.workers[-1], max(1, engine.cores_each - pool.reserve))
    fast = workers <= pool.workers[0]
    barrier = pool.barrier_fast_us if fast else pool.barrier_wide_us
    hit = harmonic_cache_hit_rate(weight + act, pool.slc_bytes, 2 * pool.slc_bytes)
    read = pool.fast_tier_gbs if fast else pool.dram_read_gbs
    if gather:
        # The gather sweep measures the whole call including its startup barrier.
        # Small row groups only partially fill the wide tier.
        occupancy = 0. if fast else weight / (weight + pool.switch_bytes)
        startup = gather.startup_us_fast + occupancy * (gather.startup_us_wide - gather.startup_us_fast)
        read = min(read, gather.asymptotic_gbs)
    else:
        startup = barrier
    bw = (pool.dram_rw_gbs if op.act_in_bytes and op.act_out_bytes else
          pool.dram_write_gbs if op.act_out_bytes else read)
    memory = (weight / read + act * (hit / pool.slc_gbs + (1-hit) / bw)) / 1000
    compute = 2 * op.M * op.N * op.K / (tops * 1e6) if tops else 0.
    us = startup + max(memory, compute)
    return dict(us=us, total_us=us, workers=workers, memory_us=memory, compute_us=compute,
                barrier_us=barrier, startup_us=startup, slc_hit=hit, tops=tops,
                demand_gbs=(weight + act * (1-hit)) / (1000 * us))


def split_aligned_cout(channels: int, instances: int, align_c: int) -> tuple[int, ...]:
    """Return nonempty aligned output shard widths shared by solver, guards, and emitters."""
    if instances <= 0 or align_c <= 0 or channels <= 0:
        raise ValueError("expected positive channels, instances, and alignment")
    if instances == 1:
        return (channels,)
    if channels < instances * align_c or channels % align_c:
        raise ValueError(f"expected {instances} nonempty {align_c}-channel-aligned shards")
    base, rem = divmod(channels // align_c, instances)
    return tuple((base + (i >= instances - rem)) * align_c for i in range(instances))


def _chain_layers(engine, ops, sp, instances):
    """Yield per-instance output width and parallelism for each emitted layer."""
    law, = engine.chain
    sequential = any(op.stateful_recurrent for op in ops)
    spatial = not engine.bonded and not sequential and ceil(ops[0].M / sp) >= instances
    for i, op in enumerate(ops):
        # Spatial replicas see a whole chunk. Output splitting duplicates the
        # prefix so each final projection sees all its input channels.
        split = not spatial and (engine.bonded or i == len(ops) - 1)
        if split and instances > 1:
            width = (ceil(op.N / instances) if engine.bonded
                     else max(split_aligned_cout(op.N, instances, law.align_c)))
        else:
            width = op.N
        yield op, width, instances if spatial or split else 1


def _concat_spills(law, sp, width, shards):
    # Both the input tiles and the joined output are live in half precision.
    return shards > 1 and 4 * sp * width > law.hot_live_bytes


def _chain_bandwidth(engine, instances, depth):
    law, = engine.chain
    lanes = instances if engine.bonded else min(engine.instances, instances * depth)
    return min(law.async_dual_dram_gbs, lanes * law.single_dram_gbs)


def chain_cout_shards(engine: EngineSpec, ops: tuple[HeteroOp, ...], *,
                      spatial_bucket: int, instances: int) -> int:
    """Smallest number of aligned output tiles per instance keeping every op resident."""
    law, = engine.chain
    shards = 1
    layers = tuple(_chain_layers(engine, ops, spatial_bucket, instances))
    for op, width, _ in layers:
        k = op.K if op.weight_bytes_native else 0
        room = law.hot_live_bytes // 2 - spatial_bucket * op.K
        cols = room // (k + spatial_bucket)
        if k:
            cols = min(cols, law.hot_weight_bytes // (2*k))
        cols -= cols % law.align_c
        if cols <= 0:
            raise ValueError("no aligned output tile fits the live byte budget")
        shards = max(shards, ceil(width / cols))
    if any(_concat_spills(law, spatial_bucket, width, shards) for _, width, _ in layers):
        raise ValueError("concat exceeds per-op SRAM limit")
    return shards


def predict_chain_region(engine: EngineSpec, ops: tuple[HeteroOp, ...], *,
                         spatial_bucket: int | None = None, instances: int = 1,
                         async_depth: int = 1, cout_shards: int = 1) -> dict:
    """One fused graph per chunk. Instances divide chunks or final output columns.

    Spatial replicas price first completion at single-instance service latency,
    apply aggregate throughput across subsequent independent chunks, and count
    incomplete final waves.
    """
    law, = engine.chain
    if (not ops or len(ops) > law.max_layers or not 1 <= instances <= engine.instances
            or async_depth not in law.depths or cout_shards < 1):
        raise ValueError("invalid static chain geometry")
    m = ops[0].M
    sp = (next((s for s in law.spatial if s >= m), law.spatial[-1])
          if spatial_bucket is None else spatial_bucket)
    if sp not in law.spatial or m <= 0:
        raise ValueError("invalid spatial bucket or row count")
    chunks = ceil(m / sp)
    sequential = any(op.stateful_recurrent for op in ops)
    spatial = not engine.bonded and not sequential and chunks >= instances and instances > 1
    depth = 1 if sequential else min(async_depth, chunks)
    weights = request_compute = steady_compute = 0.
    spilled = False
    for op, width, parallelism in _chain_layers(engine, ops, sp, instances):
        cols = ceil(width / (cout_shards * law.align_c)) * law.align_c
        tile = 2 * op.K * cols if op.weight_bytes_native else 0
        live = tile + 2 * sp * (op.K + cols)
        spill = (tile > law.hot_weight_bytes or live > law.hot_live_bytes
                 or _concat_spills(law, sp, width, cout_shards))
        spilled |= spill
        tops = law.spill_tops_per_instance if spill else law.hot_tops_per_instance
        req_par = 1 if spatial else parallelism
        request_compute += 2 * sp * op.K * op.N / (req_par * tops * 1e6)
        steady_compute += 2 * sp * op.K * op.N / (parallelism * tops * 1e6)
        if tile:
            weights += 2 * op.K * op.N * (instances // parallelism)
    input_copies = instances if not engine.bonded and (chunks < instances or sequential) else 1
    activation = 2 * sp * (input_copies * ops[0].K + ops[-1].N)
    traffic = weights + activation
    # A deeper ring can feed more lanes, but cannot shorten a single request.
    memory = traffic / (1000 * _chain_bandwidth(engine, instances, depth))
    request_bw = (_chain_bandwidth(engine, instances, 1) / instances
                  if spatial else _chain_bandwidth(engine, instances, 1))
    request_memory = traffic / (1000 * request_bw)
    dispatch = law.sync_dispatch_us if depth == 1 else law.async_dispatch_us
    service = (max(request_memory, request_compute)
               + (1 - law.dma_overlap_eff) * min(request_memory, request_compute))
    latency = dispatch + service
    if spatial:
        waves = ceil(chunks / instances)
        if depth == 1:
            interval = cycle = latency
            q, tail = waves - 1, 0
            us = waves * latency
            chunk_durations = (us,)
        else:
            interval = max(law.async_submit_floor_us, memory, steady_compute)
            lane_interval = instances * interval
            cycle = max(latency, depth * lane_interval)
            stagger = law.async_submit_floor_us
            completions = []
            for j in range(chunks):
                q_k, r_k = divmod(j // instances, depth)
                completions.append(latency + (j % instances) * stagger
                                   + q_k * cycle + r_k * lane_interval)
            q, tail = divmod(waves - 1, depth)
            us = completions[-1]
            chunk_durations = (completions[0],) + tuple(
                completions[j] - completions[j - 1] for j in range(1, chunks))
    else:
        # An independent chunk may prefetch while the previous chunk computes.
        interval = service if depth == 1 else max(law.async_submit_floor_us, memory, steady_compute)
        # A slot is reusable only after its previous request finishes. Count
        # complete traversals before the final request and drain the remaining slots.
        cycle = max(latency, depth * interval)
        q, tail = divmod(chunks - 1, depth)
        us = latency + q * cycle + tail * interval
        wrap = cycle - (depth - 1) * interval
        chunk_durations = (latency,) + tuple(
            interval if j % depth else wrap for j in range(1, chunks))
    return dict(us=us, total_us=us, memory_us=chunks*memory, compute_us=chunks*steady_compute,
                demand_gbs=chunks*traffic / (1000*us), dispatch_us=dispatch,
                sram_spilled=spilled, spatial_bucket=sp, async_depth=depth,
                chunks=chunks, q=q, tail=tail, latency_us=latency, interval_us=interval,
                cycle_us=cycle, chunk_durations=chunk_durations)


def shared_fabric_contention(demands_gbs: tuple[float, ...],
                             fabric: FabricSpec) -> tuple[float, tuple[float, ...]]:
    """Return aggregate efficiency and per-engine bandwidth after weighted water filling."""
    if any(not isfinite(d) or d < 0 for d in demands_gbs):
        raise ValueError("invalid fabric demand")
    total = sum(demands_gbs)
    if not total:
        return 1., demands_gbs
    dominant = max(demands_gbs)
    combined = min(fabric.cap_gbs, dominant + fabric.marginal_conc_kappa*(total-dominant))
    if combined == total:
        return 1., demands_gbs
    weights = [d*r for d, r in zip(demands_gbs, fabric.retention[:len(demands_gbs)], strict=True)]
    rates = list(demands_gbs)
    remaining = combined
    # Highest retention saturates first. Redistribute only the remaining budget.
    for i in sorted(range(len(rates)), key=fabric.retention.__getitem__, reverse=True):
        if weights[i]:
            rates[i] = min(rates[i], remaining * weights[i] / sum(weights))
            remaining -= rates[i]
            weights[i] = 0.
    return combined / total, tuple(rates)


@dataclass(slots=True)
class _Lane:
    """Solo service left on one engine. Compute and memory overlap after startup."""
    remaining_us: float
    demand_gbs: float
    cut_us: float = 0.
    startup_us: float = 0.
    compute_us: float = 0.

    @property
    def done(self):
        return not (self.cut_us or self.startup_us or self.remaining_us or self.compute_us)

    def next_us(self, speed):
        return self.cut_us or self.startup_us or self.remaining_us / speed or self.compute_us

    def advance(self, dt, speed):
        if self.cut_us:
            self.cut_us -= dt
        elif self.startup_us:
            self.startup_us -= dt
        else:
            self.compute_us = max(0., self.compute_us - dt)
            self.remaining_us -= dt * speed
            if self.remaining_us <= 1e-9:
                self.remaining_us = 0.


def _advance_lanes(lanes, fabric):
    """Share bandwidth only for the duration of the current set of reads."""
    demands = tuple(lane.demand_gbs if lane and not lane.cut_us and not lane.startup_us
                    and lane.remaining_us else 0. for lane in lanes)
    _, rates = shared_fabric_contention(demands, fabric)
    speeds = [rate / d if d else 1. for d, rate in zip(demands, rates)]
    dt = min(lane.next_us(speed) for lane, speed in zip(lanes, speeds) if lane)
    for lane, speed in zip(lanes, speeds):
        if lane:
            lane.advance(dt, speed)
    return dt


def _handoff_us(fabric, link, buffers, *, asynchronous=False, return_leg=None):
    """Floor synchronization alone. A column split has one shared return fence."""
    def leg(edge, payload):
        latency = (edge.async_us if asynchronous else edge.sync_us) if edge else fabric.iosurf_lock_us
        copy = edge is not None and not edge.zero_copy
        size = sum(n for n, cast in payload if copy or cast)
        return latency, 2*size/(1000*fabric.cast_gbs)

    forward, copy = leg(link, buffers)
    if return_leg is None:
        if fabric.use_handoff_proxy:
            forward = max(forward, fabric.handoff_us)
        return forward + copy
    reverse, back_copy = leg(*return_leg)
    if fabric.use_handoff_proxy:
        return max(forward + reverse, fabric.roundtrip_us) + copy + back_copy
    return (forward + copy) + (reverse + back_copy)


def _column_lanes(host, accel, ops, fabric, fractions, fwd_link, rev_link):
    """Return two solo workloads. Only the event loop charges contention."""
    pool, = host.pool
    law, = accel.chain
    instances = accel.instances
    sp = law.spatial[0]
    bw = _chain_bandwidth(accel, instances, 1)
    solo = pool.dram_read_gbs
    k, n = ops[0].K, sum(op.N for op in ops)
    weights = sum(op.weight_bytes_native for op in ops)
    if fractions:
        if len(fractions) != 2 or min(fractions) <= 0 or abs(sum(fractions)-1) > 1e-9:
            raise ValueError("invalid column fractions")
        cols = round(fractions[1]*n)
    else:
        # Balance the reads including the host prefix streamed during dispatch.
        _, (bh, ba) = shared_fabric_contention((solo, bw), fabric)
        b = weights / (n*k)
        if b*ba <= 2*(solo-bh):
            return None
        prefix = max(0., law.sync_dispatch_us-pool.barrier_wide_us) * 1000 * solo
        quantum = instances * law.align_c
        ideal = ((weights-prefix)*ba - 2*sp*k*bh) / (b*k*ba + 2*(k+sp)*bh)
        cols = round(ideal / quantum) * quantum
    if not 0 < cols < n:
        return None
    shard = replace(ops[0], N=cols, weight_bytes_native=2*k*cols)
    try:
        tiles = chain_cout_shards(accel, (shard,), spatial_bucket=sp, instances=instances)
    except ValueError:
        return None

    # Parallel projections share one input. Use the slowest supported rate
    # if a group contains different weight formats.
    host_tops = min(predict_pool_op(host, op)["tops"] for op in ops)
    host_compute = 2 * ops[0].M * k * (n - cols) / (host_tops * 1e6)
    accel_compute = 2 * sp * k * cols / (instances * law.hot_tops_per_instance * 1e6)
    host_lane = _Lane(weights * (1-cols/n) / (1000*solo), solo,
                      startup_us=pool.barrier_wide_us, compute_us=host_compute)
    accel_lane = _Lane((2*k*cols + 2*sp*(k+cols)) / (1000*bw), bw,
                       startup_us=law.sync_dispatch_us, compute_us=accel_compute)

    # Parallel projections share one input and one return fence.
    inputs = ((ops[0].act_in_bytes, ops[0].weight_codec != "fp16"),)
    outputs = ((op.act_out_bytes*cols/n, op.weight_codec != "fp16") for op in ops)
    boundary_us = _handoff_us(fabric, fwd_link, inputs, return_leg=(rev_link, outputs))
    return host_lane, accel_lane, boundary_us, tiles, cols/n


def predict_column_shard(host: EngineSpec, accel: EngineSpec, ops, fabric: FabricSpec, *,
                         fractions: tuple[float, ...] = (), fwd_link: EngineLink | None = None,
                         rev_link: EngineLink | None = None) -> dict:
    """Run a paired projection in isolation using the same lane clock as the timeline."""
    if isinstance(ops, HeteroOp):
        ops = (ops,)
    split = _column_lanes(host, accel, ops, fabric, fractions, fwd_link, rev_link)
    if split is None:
        return dict(us=float("inf"))
    host_lane, accel_lane, boundary_us, tiles, fraction = split
    lanes = [host_lane, accel_lane]
    elapsed = [0., 0.]
    while any(lanes):
        dt = _advance_lanes(lanes, fabric)
        for e, lane in enumerate(lanes):
            if lane:
                elapsed[e] += dt
                if lane.done:
                    lanes[e] = None
    return dict(us=max(elapsed) + boundary_us, host_fraction=1-fraction, accel_fraction=fraction,
                host_us=elapsed[0], accel_us=elapsed[1], boundary_us=boundary_us,
                cout_shards=tiles, sram_spilled=False)


def _predict_observation(knowledge, metric, axes, engines=()):
    pool_idx = engines[0] if engines else next(i for i, e in enumerate(knowledge.engines) if e.pool)
    chain_idx = engines[0] if engines else next(i for i, e in enumerate(knowledge.engines) if e.chain)
    if metric == "fabric_gbs":
        demands = [0.] * len(knowledge.engines)
        idxs = engines or tuple(range(len(axes)))
        for idx, val in zip(idxs, axes, strict=True):
            demands[idx] = val
        return sum(shared_fabric_contention(tuple(demands), knowledge.fabric)[1])
    if metric == "gemm_us":
        host = knowledge.engines[pool_idx]
        codec, m, n, k, workers = axes
        item = 1 if codec == "s8" else 2
        op = HeteroOp("matrix", "Linear", "dense", m, n, k, codec, item*k*n, item*m*k, 4*m*n)
        return predict_pool_op(host, op, workers=workers)["us"]
    if metric == "gather_us":
        host = knowledge.engines[pool_idx]
        codec, workers, active, k, n, total = axes
        # The four-bit formats store four metadata bytes per 64 weights.
        row = k+4 if codec == "w8a8" else k//2 + k//16
        op = HeteroOp("gather", "GroupedMoE", "moe", 1, active*n, k, codec, row*n*active,
                      k, 4*n*active, dynamic_routing=True, active_experts=active, total_experts=total)
        return predict_pool_op(host, op, workers=workers)["us"]
    if metric == "chain_us":
        accel = knowledge.engines[chain_idx]
        layers, sp, lanes, weights, k, n = axes
        if weights != 2*layers*k*n:
            raise ValueError("inconsistent chain weight size")
        op = HeteroOp("matrix", "Linear", "dense", sp, n, k, "fp16", weights//layers, 2*sp*k, 2*sp*n)
        # This sweep timed independent replicas, each executing the entire graph.
        return predict_chain_region(accel, (op,)*layers, spatial_bucket=sp)["us"] / lanes
    if metric == "async_us":
        accel = knowledge.engines[chain_idx]
        # Steady-state throughput of independent requests across outstanding slots.
        lanes, depth, sp, weights = axes
        law, = accel.chain
        slots = lanes * depth
        active = lanes if accel.bonded else min(slots, accel.instances)
        latency = law.async_dispatch_us + weights/(1000*_chain_bandwidth(accel, 1, 1))
        bandwidth = _chain_bandwidth(accel, lanes, depth)
        return max(law.async_submit_floor_us, latency / slots, weights/(1000*bandwidth),
                   weights*sp/(1e6*active*law.hot_tops_per_instance))
    raise ValueError(f"unknown calibration metric {metric!r}")


def evaluate_platform_mape(knowledge: PlatformKnowledge, observations: tuple[dict, ...] | list[dict]) -> dict:
    """Score CalibrationPoint records or their dictionaries, without refitting."""
    errors = {}
    for row in observations:
        if isinstance(row, CalibrationPoint):
            row = row.to_dict()
        metric = row["metric"]
        actual, = row["values"]
        if not isfinite(actual) or actual <= 0:
            raise ValueError("expected a positive finite observation")
        predicted = _predict_observation(knowledge, metric, row["axes"], tuple(row.get("engines", ())))
        errors.setdefault(metric, []).append(abs(predicted/actual - 1)*100)
    if not errors:
        raise ValueError("no platform observations")
    points = [v for suite in errors.values() for v in suite]
    overall = sum(points)/len(points)
    return dict(overall_mape_pct=overall,
                per_suite_mape_pct={key: sum(v)/len(v) for key, v in errors.items()},
                max_err_pct=max(points), n_points=len(points), passed=overall < 10.)


@dataclass(slots=True)
class _PlatformEvent:
    region: int
    chunk: int
    deps: tuple[tuple[int, int], ...]
    lane: _Lane
    peer: int = -1


def _platform_events(program, knowledge, *, partial=False):
    """Expand the visit order into per-engine FIFO queues with chunk completion dependencies."""
    engines = knowledge.engines
    n_engines = len(engines)
    ops, regions = program.ops, program.regions
    ids = {r.region_id: i for i, r in enumerate(regions)}
    owner = {j: i for i, r in enumerate(regions) for j in r.op_indices}
    if (len(ids) != len(regions) or (not partial and sorted(owner) != list(range(len(ops))))
            or sum(len(r.op_indices) for r in regions) != len(owner)):
        raise ValueError("invalid region identifiers or visit coverage")
    preds = [{owner[p] for j in r.op_indices for p in ops[j].preds if owner[p] != i}
             for i, r in enumerate(regions)]
    cuts = [0.] * len(regions)
    links = {(edge.src, edge.dst): edge for edge in knowledge.links}
    for edge in program.boundaries:
        if not isfinite(edge.exposed_us) or edge.exposed_us < 0:
            raise ValueError("invalid boundary cost")
        i = ids[edge.dst_region]
        preds[i].add(ids[edge.src_region])
        us = edge.exposed_us
        if knowledge.fabric.use_handoff_proxy and edge.src_engine != edge.dst_engine:
            link = links.get((edge.src_engine, edge.dst_engine))
            us = max(us, _handoff_us(knowledge.fabric, link, ((edge.nbytes, edge.cast_needed),),
                                     asynchronous=regions[i].async_depth > 1))
        cuts[i] += us
    queues = tuple([] for _ in range(n_engines))
    chunks = []
    chain_idx = next((idx for idx, eng in enumerate(engines) if eng.chain), None)
    for i, r in enumerate(regions):
        block = tuple(ops[j] for j in r.op_indices)
        if not block or not 0 <= r.engine_idx < n_engines or any(p >= i for p in preds[i]):
            raise ValueError("regions must follow dependency order")
        eng = engines[r.engine_idx]
        if r.shard_fractions:
            peer = chain_idx if r.shard_engine_idx == -1 else r.shard_engine_idx
            if not eng.pool or peer is None or not 0 <= peer < n_engines or not engines[peer].chain:
                raise ValueError("invalid column-sharded region")
            split = _column_lanes(eng, engines[peer], block, knowledge.fabric, r.shard_fractions,
                                  links.get((r.engine_idx, peer)), links.get((peer, r.engine_idx)))
            if split is None:
                raise ValueError("invalid column-sharded region")
            host_lane, accel_lane, handoff, _, _ = split
            host_lane.cut_us = accel_lane.cut_us = cuts[i] + handoff
            deps = tuple((p, chunks[p]) for p in preds[i])
            queues[r.engine_idx].append(_PlatformEvent(i, 1, deps, host_lane, peer))
            queues[peer].append(_PlatformEvent(i, 1, deps, accel_lane, r.engine_idx))
            chunks.append(1)
            continue
        if eng.chain:
            timing = predict_chain_region(eng, block, spatial_bucket=r.spatial_bucket or None,
                                          instances=r.instances, async_depth=r.async_depth,
                                          cout_shards=r.cout_shards)
            demand = timing["demand_gbs"]
            durations = [timing["us"]]
            if r.mode == "pipeline":
                durations = list(timing["chunk_durations"])
        else:
            costs = [predict_pool_op(eng, op) for op in block]
            duration = sum(c["us"] for c in costs)
            demand = sum(c["us"] * c["demand_gbs"] for c in costs) / duration
            durations = [duration]
            # Expose row-local pool consumers of pipelined output as soon as
            # each chunk arrives. Stateful, routed and reduction work waits.
            if all(not o.stateful_recurrent and not o.dynamic_routing and o.K == 1
                   and o.family == "norm_act" for o in block):
                count = max((chunks[p] for p in preds[i]), default=1)
                if count > 1:
                    startup = sum(c["startup_us"] for c in costs)
                    durations = [startup + (duration-startup)/count]*count
        count = len(durations)
        chunks.append(count)
        for chunk, duration in enumerate(durations, 1):
            deps = tuple((p, chunk if chunks[p] == count else chunks[p]) for p in preds[i])
            if not isfinite(duration) or duration <= 0:
                raise ValueError("expected a positive finite event duration")
            lane = _Lane(duration, demand, cut_us=cuts[i]/count)
            queues[r.engine_idx].append(_PlatformEvent(i, chunk, deps, lane))
    return queues


def _platform_timeline(program, knowledge, *, finish=None):
    """Optionally record completion times for a dependency-closed subset during placement."""
    engines = knowledge.engines
    n_engines = len(engines)
    queues = _platform_events(program, knowledge, partial=finish is not None)
    next_event = [0] * n_engines
    active = [None] * n_engines
    busy = [0.] * n_engines
    last_pool = [0.] * n_engines
    completed = set()
    costs = [0.] * len(program.regions)
    wall = boundary = overlap = 0.
    while any(next_event[e] < len(queues[e]) for e in range(n_engines)):
        for e, queue in enumerate(queues):
            if active[e] or next_event[e] == len(queue):
                continue
            event = queue[next_event[e]]
            if any(dep not in completed for dep in event.deps):
                continue
            peer = event.peer
            if peer >= 0:
                # Only the host launches the pair, and only at both FIFO heads.
                if not engines[e].pool or active[peer]:
                    continue
                partner = queues[peer][next_event[peer]]
                if partner.region != event.region:
                    continue
                active[peer] = partner
            if engines[e].pool and wall - last_pool[e] > engines[e].pool[0].spin_us:
                event.lane.cut_us += engines[e].pool[0].cold_wake_us
                if peer >= 0:
                    active[peer].lane.cut_us = event.lane.cut_us
            active[e] = event

        computing = [e for e, event in enumerate(active) if event and not event.lane.cut_us]
        dt = _advance_lanes([event.lane if event else None for event in active], knowledge.fabric)
        if len(computing) >= 2:
            overlap += (len(computing) - 1) * dt
        elif not computing:
            boundary += dt
        wall += dt
        # Paired lanes contribute one region interval and two busy intervals.
        for region in {active[e].region for e in computing}:
            costs[region] += dt
        for e in computing:
            event = active[e]
            busy[e] += dt
            if not event.lane.done:
                continue
            if engines[e].pool:
                last_pool[e] = wall
            next_event[e] += 1
            active[e] = None
            peer = event.peer
            if peer < 0 or not active[peer] or active[peer].region != event.region:
                completed.add((event.region, event.chunk))
                if finish is not None:
                    finish[program.regions[event.region].region_id] = wall
    if wall <= 0:
        raise ValueError("expected a nonempty program")
    return wall, busy, overlap, boundary, costs, queues


def simulate_heterogeneous(program: HeteroProgram, knowledge: PlatformKnowledge, *,
                           platform_id: str = "opaque") -> PlatformReport:
    """Advance to each transfer or compute completion, sharing DRAM across N engines only during overlap."""
    engines = knowledge.engines
    primary_pool = next(i for i, e in enumerate(engines) if e.pool)
    host = engines[primary_pool]
    if all(pool_supports_op(host, op) for op in program.ops):
        solo = sum(predict_pool_op(host, op)["us"] for op in program.ops)
    else:
        solo = 0.
    wall, busy, overlap, boundary, costs, queues = _platform_timeline(program, knowledge)
    peak = program.total_weight_bytes + program.state_bytes + program.scratch_bytes
    budget = knowledge.fabric.ram_bytes
    times = tuple(b/1000 for b in busy)
    host_ms = times[primary_pool]
    accel_ms = sum(t for idx, t in enumerate(times) if idx != primary_pool)
    return PlatformReport(program.model_name, platform_id, program.m, program.ctx, program.e_l,
                          host_ms, accel_ms, overlap/1000, boundary/1000, wall/1000, solo/1000,
                          solo/wall, peak, budget, peak <= budget, 1e6*program.e_l/wall,
                          times, tuple(costs),
                          gpu_used=any(queue and eng.uses_gpu for queue, eng in zip(queues, engines)),
                          extrapolated=program.extrapolated)


@dataclass(frozen=True, slots=True)
class MoePrunePolicy:
    """Opt-in block-level unrenormalized MoE route pruning policy (default off)."""
    name: str = "off"
    mode: Literal["off", "singleton", "l2"] = "off"
    stage_taus: tuple[float, float, float] = (0.0, 0.0, 0.0)
    k_min: int = 4
    root_protect: bool = True
    small_block_scale: float = 0.875

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Expected non-empty MoE prune policy name")
        if self.mode not in ("off", "singleton", "l2"):
            raise ValueError(f"Unsupported MoE prune mode {self.mode!r}")
        if (not isinstance(self.stage_taus, tuple) or len(self.stage_taus) != 3
                or any(isinstance(t, bool) or not isinstance(t, (int, float))
                       or not isfinite(t) or not 0.0 <= t <= 0.5 for t in self.stage_taus)):
            raise ValueError("Expected three finite stage_taus in [0.0, 0.5]")
        object.__setattr__(self, "stage_taus", tuple(float(t) for t in self.stage_taus))
        if type(self.k_min) is not int or not 1 <= self.k_min <= 8:
            raise ValueError("Expected integer k_min in 1..8")
        if type(self.root_protect) is not bool:
            raise ValueError("Expected boolean root_protect")
        if (isinstance(self.small_block_scale, bool)
                or not isinstance(self.small_block_scale, (int, float))
                or not isfinite(self.small_block_scale) or not 0.0 < self.small_block_scale <= 2.0):
            raise ValueError("Expected finite small_block_scale in (0.0, 2.0]")
        object.__setattr__(self, "small_block_scale", float(self.small_block_scale))

    @property
    def enabled(self) -> bool:
        return self.mode != "off" and any(t > 0.0 for t in self.stage_taus)

    def tau_for_stage(self, stage: int, m: int) -> float:
        if type(stage) is not int or not 0 <= stage <= 2:
            raise ValueError("Expected stage index in 0..2 (prelude, loop, coda)")
        if type(m) is not int or m < 1:
            raise ValueError("Expected positive verify width m")
        if not self.enabled or m <= 1:
            return 0.0
        base = self.stage_taus[stage]
        if base <= 0.0:
            return 0.0
        return base * (self.small_block_scale if m <= 4 else 1.0)


MOE_PRUNE_PRESETS: MappingProxyType[str, MoePrunePolicy] = MappingProxyType({
    "off": MoePrunePolicy("off", "off", (0.0, 0.0, 0.0), 8, True, 1.0),
    "conservative": MoePrunePolicy("conservative", "l2", (0.0, 0.09, 0.0), 4, True, 0.875),
    "fast": MoePrunePolicy("fast", "l2", (0.05, 0.10, 0.05), 4, True, 0.875),
})


def resolve_moe_prune_policy(policy: str | MoePrunePolicy | None) -> MoePrunePolicy:
    """Resolve None, a named preset, or a custom MoePrunePolicy."""
    if policy is None:
        return MOE_PRUNE_PRESETS["off"]
    if isinstance(policy, MoePrunePolicy):
        return policy
    if isinstance(policy, str):
        key = policy.strip().lower()
        if key in MOE_PRUNE_PRESETS:
            return MOE_PRUNE_PRESETS[key]
        raise ValueError(f"Unknown moe_prune preset {policy!r}; expected one of {tuple(MOE_PRUNE_PRESETS)}")
    raise TypeError(f"Expected moe_prune preset name or MoePrunePolicy, got {type(policy).__name__}")


def expected_unique_experts(num_experts: int, top_k: int, m: int,
                            policy: str | MoePrunePolicy = "off", *,
                            stage: int = 1, exponent: float = 0.58,
                            base_unique: float | None = None) -> float:
    """Analytical expected unique experts per MoE visit under block-level pruning.

    Uses finite-difference marginal singletons from the unpruned occupancy curve
    with a scale-invariant z = tau * K tail CDF, bounded by root protection and
    the per-token k_min safety floor. Exact no-op when policy is off or m <= 1.
    """
    if any(type(v) is not int or v < 1 for v in (num_experts, top_k, m)) or top_k > num_experts:
        raise ValueError("Expected positive integer num_experts >= top_k and m >= 1")
    if not isfinite(exponent) or not 0.0 < exponent <= 1.0:
        raise ValueError("Expected occupancy exponent in (0.0, 1.0]")
    pol = resolve_moe_prune_policy(policy)
    u = min(float(num_experts), top_k * (m ** exponent)) if base_unique is None else float(base_unique)
    if not isfinite(u) or u <= 0.0:
        raise ValueError("Expected positive finite base_unique")
    if pol.enabled and pol.k_min > top_k:
        raise ValueError(f"moe_prune k_min={pol.k_min} exceeds top_k={top_k}")
    tau = pol.tau_for_stage(stage, m)
    if tau <= 0.0 or pol.k_min == top_k:
        return u
    u_prev = (min(float(num_experts), top_k * ((m - 1) ** exponent)) if base_unique is None
              else u * (((m - 1) / m) ** exponent))
    du = max(0.0, u - u_prev)
    prunable_tokens = m - 1 if pol.root_protect else m
    prunable = prunable_tokens * du
    z = tau * top_k
    p_sing = 1.0 - exp(-((z / 1.06) ** 2.65))
    l2_mult = 1.08 if (pol.mode == "l2" and m >= 4) else 1.0
    max_frac = max(0.0, (top_k - pol.k_min) / top_k)
    max_removable = float(prunable_tokens * (top_k - pol.k_min))
    drop = min(prunable * min(1.0, p_sing * l2_mult, max_frac / 0.50), max_removable)
    floor = max(float(top_k if pol.root_protect else pol.k_min), u - max_removable)
    return max(floor, u - drop)


class SelkieSim:
    simulate_heterogeneous = staticmethod(simulate_heterogeneous)
    evaluate_platform_mape = staticmethod(evaluate_platform_mape)
    predict_chain_region = staticmethod(predict_chain_region)
    shared_fabric_contention = staticmethod(shared_fabric_contention)
    predict_pool_op = staticmethod(predict_pool_op)

    def __init__(self, profile: TargetProfile, coeffs: CalibrationCoeffs | None = None, *,
                 moe_bytes=1., w27_lm_mlp_2stage: bool = False, w27_lm_head_m4_sg4: bool = False,
                 runtime: Runtime = "auto",
                 metal4_overlay: dict | None = None,
                 moe_prune: str | MoePrunePolicy = "off",
                 split_ogate_parallel_attn: bool = False, sliding_tilem_s16: bool = False,
                 global_kpref: bool = False,
                 physical_overlay: PhysicalCalibrationOverlay | str | Path | None = None,
                 expected_sku: SkuFingerprint | None = None):
        profile, overlay = _resolve_physical_profile(profile, physical_overlay, expected_sku)
        self.physical_overlay = overlay
        self.physical_overlay_sha256 = overlay.payload_sha256 if overlay else ""
        self._regime_key = tuple((r.kernel_class, r.params) for r in overlay.regimes
                                 if r.decision in ("enabled", "prediction_only")) if overlay else ()
        if coeffs is not None and coeffs.key != profile.key:
            raise ValueError("calibration and target device keys differ")
        if not isfinite(moe_bytes) or moe_bytes <= 0:
            raise ValueError("invalid expert byte multiplier")
        self.moe_prune = resolve_moe_prune_policy(moe_prune)
        self.runtime = runtime if runtime == "auto" else _native_runtime(runtime)
        self._native = None
        if runtime != "auto":
            profile, self._native, metal4_overlay = apply_metal4_overlay(
                profile, self.runtime, metal4_overlay)
            self._removed = {(j.fanin, j.domains, j.partial_bytes): j.removed_us
                             for j in profile.joins}
        self._metal4_overlay = metal4_overlay if self._native is not None else None
        self.profile, self.coeffs, self.moe_bytes = profile, coeffs, moe_bytes
        self.w27_lm_mlp_2stage = bool(w27_lm_mlp_2stage)
        self.w27_lm_head_m4_sg4 = bool(w27_lm_head_m4_sg4)
        self.split_ogate_parallel_attn = bool(split_ogate_parallel_attn)
        self.sliding_tilem_s16 = bool(sliding_tilem_s16)
        self.global_kpref = bool(global_kpref)
        self._beta = dict(coeffs.family_beta) if coeffs else {}
        # Fitted observations use "attn", generic reports use "attention".
        self._beta.setdefault("attention", self._beta.get("attn", 1.))
        self._beta.setdefault("attn", self._beta["attention"])
        self._rho = dict(coeffs.overlap_rho) if coeffs else {}
        self._host = dict(coeffs.host_us) if coeffs else {}
        self._fraction = coeffs.cache_fraction if coeffs else .5
        self._resident = dict(profile.residency)
        self._matrix = dict(profile.matrix_tops)
        # Per-instance bounded shape caches. Never retain model data or observations.
        self._projection = lru_cache(256)(self._projection_cost)
        self._base = lru_cache(64)(self._shape_cost)
        self._parts = lru_cache(256)(self._shape_cost)
        self._join = lru_cache(128)(profile.ltw_delta_us)

    def predict_transformer_layer(self, layer: TransformerLayerSpec, *,
                                  use_graph: bool | None = None) -> TransformerLayerCost:
        """Price a warm stack from hardware observations, without calibration.

        All stage times exclude launches. The clock multiplier is the ratio
        of compute time to boost-clock time, applied before resource overlap.
        Eager dispatch uses raw launch measurements as a proxy. Framework
        overhead is unmeasured and can dominate short chains of small kernels.
        """
        hw = self.profile.knowledge
        sync, limits = hw.sync, hw.execution
        if use_graph is None:
            use_graph = sync.has_graph
        if type(use_graph) is not bool or (use_graph and not sync.has_graph):
            raise ValueError("Expected a supported graph or eager dispatch mode")
        dtype = "s8" if layer.dtype == "int8" else layer.dtype
        # Prefer native, strict math and wide accumulation at the requested
        # weight precision. A forced emulated atom remains measurable.
        atoms = {}
        for a in sorted(hw.atoms, key=lambda a: (a.is_emulated, a.relaxed_math,
                                                 -a.acc_bits, -a.sustained_tops)):
            atoms.setdefault(a.b_dtype, a)
        if dtype not in atoms:
            raise ValueError(f"No compute atom for {layer.dtype!r}")
        atom = atoms[dtype]
        # Quantization applies to the projections only. Keep attention and
        # residuals at floating precision, preferring half precision.
        floating = next((atoms[k] for k in ("fp16", "bf16", "fp32") if k in atoms), atom)
        attn = floating if atom.b_bits < 16 else atom
        elem = attn.a_bits / 8
        alu = atoms.get("fp32", attn).resident_tops
        main, cache = hw.memory.main_level(), hw.memory.outer_cache()

        def traffic(size, live=None):
            # Cold streams pay the mixed read/write rate. Only intermediate
            # buffers with a known reuse footprint can hit the outer cache.
            if cache is None or live is None:
                return size / (1e6 * main.rw_gbs)
            hit = harmonic_cache_hit_rate(live, cache.full_hit_bytes, cache.partial_hit_tail_bytes)
            return size * ((1-hit)/main.rw_gbs + hit/cache.rw_gbs) / 1e6

        m, depth, d = layer.M, layer.layers, layer.d_model
        hidden = layer.ffn_hidden
        up = (1 + layer.gated_mlp) * hidden
        projections = ((d, layer.qkv_out), (layer.o_in, layer.o_out), (d, up), (hidden, d))
        rows = max(m, atom.min_gemm_m)
        issue_m_step = max(atom.small_m_tile_m, atom.atom_m)
        issued = ceil(rows / issue_m_step) * issue_m_step

        def issued_ops(k, n):
            padded_k = ceil(k / atom.atom_k) * atom.atom_k
            padded_n = ceil(n / atom.atom_n) * atom.atom_n
            return 2 * issued * padded_k * padded_n

        scores = m * layer.heads * layer.ctx
        # QK and PV each perform one multiply-add per score and head lane.
        attn_work = 4 * scores * layer.head_dim / (1e9 * attn.sustained_tops)
        gemm_work = sum(issued_ops(k, n) for k, n in projections) / (1e9 * atom.sustained_tops)
        # Interpolate in time per operation over the measured power ramp.
        # Streaming, scalar bookkeeping and launches consume no matrix budget.
        onset = hw.dvfs.tdp_onset_compute_ms
        duty = min(1., depth * (gemm_work + attn_work) / onset) if onset else 1.
        tdp_scale = 1 + duty * (1/hw.dvfs.sustained_to_boost_ratio - 1)

        def dense(k, n):
            # Each warp owns an M fragment, with ILP across N fragments.
            grid = (ceil(issued / (atom.small_m_tile_m * limits.opt_warps_per_group))
                    * ceil(n / (atom.atom_n * limits.max_safe_ilp)))
            waves = ceil(grid / limits.cores)
            ops = issued_ops(k, n) * (waves * limits.cores / grid)
            # The unfused output traffic includes the accumulator store and
            # final conversion. Assign only the store to the GEMM envelope.
            acc_store = 0. if layer.fused_epilogue else min(atom.acc_bits/8, atom.ep_out_rw_bytes)
            operands = k*n*atom.w_bytes_per_elem + rows*k*atom.a_bits/8 + m*n*(acc_store or elem)
            bandwidth = main.read_gbs if rows == 1 else main.rw_gbs
            # Count each compulsory stream once. Burst math and streaming
            # share a timeline with sustained GEMM service. Only the portion
            # above the burst floor can hide these transfers.
            compute = ops * tdp_scale / 1e9
            body = max(compute / atom.sustained_tops,
                       compute / atom.burst_tops + operands / (1e6 * bandwidth))
            if rows > m:
                # Zero fill, copy the valid rows, then discard padded outputs.
                body += traffic((rows + 2*m)*k*atom.a_bits/8 + (rows-m)*n*atom.acc_bits/8)
            if layer.fused_epilogue:
                return body
            tax = traffic(m * (k*atom.q_in_rw_bytes + n*(atom.ep_out_rw_bytes - acc_store)))
            if dtype == "s8" and atom.q_in_rw_bytes:
                # Dynamic per-row scaling leaves FP32 temporaries. Input
                # conversion, abs, amax, three in-place passes and final load
                # touch 1 + 2 + 1 + 3*2 + 1 words per input. The accumulator
                # cast and scaled result each make one FP32 round trip.
                tax += traffic(m*k*(1+2+1+3*2+1)*4, 2*m*k*4)
                tax += traffic(m*n*2*2*4, 2*m*n*4)
            return body + tax + m*(k+n)*atom.ep_alu_ops*tdp_scale / (1e9 * alu)

        qkv, output, gate_up, down = (dense(k, n) for k, n in projections)
        # Two RMS norms (reduce, reread and write), and two residual adds.
        norm = 2 * traffic(3*m*d*elem, 2*m*d*elem)
        residual = traffic(3*m*d*elem, 3*m*d*elem)
        activation = (2 + 3*layer.gated_mlp) * m*hidden*elem
        mlp = gate_up + traffic(activation, (up+hidden)*m*elem) + down + residual

        # Grouped attention folds queries onto KV heads. A query tile
        # streams one KV pair per head. In the first wave idle cores cannot
        # provide bandwidth, even when the entire cache is addressable.
        tile = attn.small_m_tile_m * limits.opt_warps_per_group
        tiles = ceil(m * layer.heads / (layer.kv_heads * tile))
        fill = min(1., tiles * layer.kv_heads / limits.cores)
        kv = 2 * layer.kv_heads * layer.ctx * layer.head_dim * layer.kv_bytes_per_elem
        memory = (kv / (1e6 * main.read_gbs) + traffic((tiles-1)*kv, kv)) / fill
        materialize = layer.masked_sdpa and not sync.supports_fused_flash_mask
        if materialize:
            # FP32 logits and probabilities, each written and read once.
            memory += traffic(4 * scores * 4, 2 * scores * 4)
        rotary = m * (layer.heads + layer.kv_heads) * layer.head_dim * elem
        # Rotary products, pairwise sums and concatenation, then KV update.
        rotate = traffic((2*3 + 3 + 2) * rotary, 2 * rotary)
        update = kv * m / layer.ctx / (1e6 * main.write_gbs)
        attention = max(attn_work * tdp_scale, memory) + rotate + update

        # Two norms, projections, residuals, activation, two rotary transforms
        # (four products, two sums and concatenate), KV writes, layouts, SDPA.
        nodes = (2*6 + len(projections) + 2 + (1 + layer.gated_mlp)
                 + 2*7 + 2 + 2 + (3 if materialize else 1))
        if not layer.fused_epilogue:
            nodes += len(projections) * atom.extra_launches
        if rows > m:
            nodes += 2 * len(projections)
        if use_graph:
            launch = sync.graph_launch_us + depth * nodes * sync.graph_node_us
        else:
            # Layer-granularity pipeline. The first layer pays both submission
            # and dependent issue. Subsequent submissions can run ahead.
            submit, issue = sync.eager_dispatch_us, sync.issue_us + sync.serial_drain_us
            launch = nodes * (submit + issue + (depth-1)*max(submit, issue))
        stages = (depth*norm, depth*qkv, depth*attention, depth*(output+residual),
                  depth*mlp, launch/1000)
        return TransformerLayerCost(*stages, sum(stages), atom.tag, use_graph, tdp_scale)

    def predict_transformer_layers(self, layer: TransformerLayerSpec, *,
                                   use_graph: bool | None = None) -> TransformerLayerCost:
        """Price all layers in the spec, sharing one graph submission."""
        return self.predict_transformer_layer(layer, use_graph=use_graph)

    def check_tpu_guardrails(self, stage: TpuStage) -> "GuardrailReport":
        p = self.profile
        arch = schedule_arch(p) if p.tpu else None
        family = stage.family.lower().replace("_", "")
        legal = (p.tpu is not None and not p.ltw_enabled and not p.tpu.ltw_enabled
                 and p.tpu.mosaic_limit_bytes <= TPU_MAX_VMEM_BYTES.get(arch, 0)
                 and not any(x in family for x in ("ltw", "lasttilewins", "atomic"))
                 and type(stage.split_k) is int and stage.split_k > 0
                 and (stage.split_k == 1 or p.key.cores > 1)
                 and type(stage.vmem_live_bytes) is int
                 and 0 < stage.vmem_live_bytes < p.tpu.mosaic_limit_bytes
                 and type(stage.block_shapes) is tuple
                 and all(type(shape) is tuple and len(shape) >= 2
                         and all(type(d) is int and d > 0 for d in shape)
                         and shape[-2] % 8 == shape[-1] % 128 == 0
                         for shape in stage.block_shapes))
        return GuardrailReport(((TPU_STAGE_GUARD, legal),))

    def tpu_stage_cost(self, stage: TpuStage) -> TpuStageCost:
        self._validate_tpu_stage(stage)
        return self._price_tpu_stage(stage)

    def _validate_tpu_stage(self, stage):
        if not self.check_tpu_guardrails(stage).passed:
            raise ValueError(f"{TPU_STAGE_GUARD} violation in {stage.family}")
        if (any(type(v) is not int or v < 0 for v in (
                stage.read_bytes, stage.write_bytes, stage.vmem_traffic_bytes, stage.matrix_ops, stage.vpu_ops,
                stage.launches, stage.serial_edges, stage.ici_bytes, stage.h2d_bytes,
                stage.d2h_bytes, stage.logical_m, stage.logical_n, stage.logical_k, stage.tile_m))
                or any(type(v) is not int or v <= 0 for v in (stage.sequential_steps, stage.tiles, stage.buffers))
                or not isfinite(stage.ple_host_overlap_us) or stage.ple_host_overlap_us < 0):
            raise ValueError("invalid stage geometry, traffic or arithmetic")

    def _price_tpu_stage(self, stage):
        p, caps = self.profile, self.profile.tpu
        r, w, steps = stage.read_bytes, stage.write_bytes, stage.sequential_steps
        paired = min(r, w)
        read_gbs = p.dram_read_gbs
        if stage.family in ("moe_gather", "gqa_paged_decode"):
            params = dict(dict(self._regime_key).get(stage.family, ()))
            read_gbs = params.get("bw_gather_read_gbs", read_gbs)
        hbm = steps * (2*paired/p.dram_rw_gbs + (r-paired)/read_gbs
                       + (w-paired)/p.dram_write_gbs) / 1000
        vmem = steps * stage.vmem_traffic_bytes / (1000 * caps.vmem_gbs)
        ops = steps * _tpu_ops(stage, caps.mxu_dim)
        mxu = ops / (1e6 * p.matrix_rate_exact(stage.matrix_rate_key)) if ops else 0.
        vpu = (steps * stage.vpu_ops / (1e6 * dict(caps.vpu_tops)[stage.vpu_rate_key])
               if stage.vpu_ops else 0.)
        compute = max(mxu, vpu, vmem)
        phi = (stage.tiles - 1) / stage.tiles if stage.buffers >= 2 else 0.
        overlap = caps.dma_overlap_eff * phi * min(hbm, compute)
        body = hbm + compute - overlap
        issue = stage.launches * p.issue_us
        drain = stage.serial_edges * p.serial_drain_us
        ici = 0.
        if stage.ici_bytes:
            if caps.chips == 1:
                raise ValueError("ICI needs multiple chips")
            ici = 2 * (caps.chips - 1) * _transfer_us(
                stage.ici_bytes / caps.chips, caps.ici_bw_gbs, caps.ici_latency_us)
        h2d = _transfer_us(stage.h2d_bytes, caps.h2d_gbs, caps.h2d_latency_us)
        d2h = _transfer_us(stage.d2h_bytes, caps.d2h_gbs, caps.d2h_latency_us)
        total = body + issue + drain + ici + d2h + max(0., h2d - stage.ple_host_overlap_us)
        return TpuStageCost(hbm, vmem, mxu, vpu, compute, overlap, body, issue,
                            drain, ici, h2d, d2h, total, ops)

    def prepare_tpu_stages(self, stages) -> tuple[TpuStageCost, ...]:
        """Check and price static launch geometries once at plan construction."""
        return _prepared_costs(self.profile, _StageSequence(tuple(stages)),
                               self.physical_overlay_sha256, self._regime_key)

    def simulate_tpu_stages(self, stages, *, ple_host_bytes=0, overlapped_l0_us=0.) -> dict:
        """Sum the prepared device spans and expose only unhidden host latency."""
        caps = self.profile.tpu
        if (caps is None or type(ple_host_bytes) is not int or ple_host_bytes < 0
                or not isfinite(overlapped_l0_us) or overlapped_l0_us < 0):
            raise ValueError("expected a staged matrix profile and nonnegative host traffic and overlap")
        costs = self.prepare_tpu_stages(stages)
        device = sum(c.total_us for c in costs)
        transfer = _transfer_us(ple_host_bytes, caps.h2d_gbs, caps.h2d_latency_us)
        stall = max(0., transfer - overlapped_l0_us)
        return dict(stages=costs, device_us=device, ple_h2d_us=transfer, ple_stall_us=stall,
                    total_us=device + stall, tpu_ms_per_round=device / 1000,
                    wall_ms_per_round=(device + stall) / 1000)

    def custom_op_spec(self, node, *, rows=1, context=1, backward=False, registry=None):
        from .registry import custom_op_cost
        cost = custom_op_cost(node, rows=rows, context=context, backward=backward,
                              profile=self.profile, registry=registry)
        return OpSpec("norm_act", self.profile.key.cores, cost.read_bytes, cost.write_bytes,
                      alu_ops=cost.flops, latency_us=cost.latency_us)

    def op_cost(self, op, *, registry=None, rows=1, context=1, backward=False) -> OpCost:
        if not isinstance(op, OpSpec):
            from .ops import OpKind
            if op.op is not OpKind.CustomOp:
                raise ValueError("Expected OpSpec or CustomOp")
            op = self.custom_op_spec(op, registry=registry, rows=rows, context=context, backward=backward)
        p = self.profile
        r, w, u, grid = op.read_bytes, op.write_bytes, op.reusable_bytes, op.grid
        if (type(grid) is not int or grid <= 0 or u > r or
                any(not isfinite(x) or x < 0 for x in
                    (r, w, u, op.live_bytes, op.reuse_distance, op.alu_ops, op.latency_us))):
            raise ValueError("invalid grid, traffic, latency or arithmetic count")
        h = 0.
        if p.cache_bytes is not None and p.cache_gbs is not None:
            h = min(1., max(0., (self._fraction*p.cache_bytes - op.live_bytes) /
                           max(1., op.reuse_distance)))
        cached = h*u
        r -= cached
        paired = min(r, w)
        memory = (2*paired/p.dram_rw_gbs + (r-paired)/p.dram_read_gbs +
                  (w-paired)/p.dram_write_gbs + (cached/p.cache_gbs if cached else 0.)) / 1000
        alu = op.alu_ops / (1e6*p.alu_f32_tops)
        matrix, count, eta = 0., 0, 1.
        if op.M or op.N or op.K:
            s = op.schedule
            if min(op.M, op.N, op.K, s.tile_m, s.tile_n, s.tile_k, s.split_k) <= 0:
                raise ValueError("expected positive matrix and tile dimensions")
            count = 2*ceil(op.M/s.tile_m)*s.tile_m*op.K*op.N
            steps = op.K / (s.tile_k*s.split_k)
            eta = steps / (steps + 1.5)
            tile = f"{op.matrix}_{s.tile_m}x{s.tile_n}x"
            key = tile + str(s.tile_k)
            if key not in self._matrix:
                # A short split may have a smaller K step than its measured
                # tile. Keep the same M/N layout and its paired reload rate.
                key = next((k for k in self._matrix if k.startswith(tile)
                            and not k.endswith("_reload")), key)
            rate = self._matrix.get(key) or p.matrix_rate(op.matrix)
            if op.family in ("dense", "lm_head", "draft"):
                # A fresh weight panel per K step is limited by the measured
                # reload throughput, even if the resident tile runs faster.
                rate = min(rate, self._matrix.get(key + "_reload", rate))
            matrix = count / (1e6*rate*eta)
        compute = max(alu, matrix)
        tier = op.residency
        if tier == "default":
            tier = "heavy"
        groups = self._resident.get(tier, min(self._resident.values(), default=1))
        capacity = p.key.cores*groups
        waves = ceil(grid/capacity)
        tail = waves*capacity/grid
        serial = waves*op.latency_us
        time = p.issue_us + self._beta.get(op.family, 1.)*max(tail*memory, tail*compute, serial)
        return OpCost(time, memory, compute, waves, h, r+w, cached, serial, alu, matrix, count, eta)

    def epoch_drain_us(self, barrier: str = "serial") -> float:
        sync = self.profile.knowledge.sync
        if barrier == "none":
            return 0.
        if barrier == "serial":
            return max(0., sync.serial_drain_us)
        if barrier == "exec_war":
            # Preserve the serialized overlay record and its measured serial slope.
            if self.runtime == "m4_direct" and sync.exec_war_drain_us == -1:
                return self._native.get("exec_war_drain_us", METAL4_DIRECT_EXEC_WAR_DRAIN_US)
            return sync.effective_exec_war_drain_us
        raise ValueError("unknown epoch barrier")

    def epoch_net_delta_us(self, ops, rho: float, *, barrier: str = "serial") -> float:
        ops = tuple(ops)
        costs = [self.op_cost(op) for op in ops]
        return (self._epoch_body_and_issue(ops, costs, rho) - sum(c.us for c in costs)
                - (len(ops) - 1) * self.epoch_drain_us(barrier))

    def epoch_us(self, ops, rho: float) -> float:
        """Price launches only. Boundary savings belong to epoch_net_delta_us."""
        ops = tuple(ops)
        return self._epoch_body_and_issue(ops, [self.op_cost(op) for op in ops], rho)

    def _epoch_body_and_issue(self, ops, costs, rho):
        if not costs or not 0 <= rho <= 1:
            raise ValueError("expected non-empty epoch and overlap in [0,1]")
        p = self.profile
        bodies, dram, groups = [], [], []
        slc = matrix = alu = compute = waves = packed = 0.
        for op, cost in zip(ops, costs):
            beta = self._beta.get(op.family, 1.)
            body = max(0., cost.us - p.issue_us)
            bodies.append(body)
            cached = (beta * cost.l2_bytes / (1000 * p.cache_gbs)
                      if p.cache_gbs and cost.l2_bytes > 0 else 0.)
            slc += cached
            dram.append(max(0., beta * cost.memory_us - cached))
            matrix += beta * cost.matrix_us
            alu += beta * cost.alu_us
            compute += beta * cost.compute_us
            tier = "heavy" if op.residency == "default" else op.residency
            resident = self._resident.get(tier, min(self._resident.values(), default=1))
            groups.append(resident)
            omega = op.grid / (p.key.cores * resident)
            waves += omega
            packed += body * omega / cost.waves
        # The two largest residency limits give the smallest pair footprint.
        groups.sort(reverse=True)
        exclusive = len(groups) >= 2 and 1/groups[0] + 1/groups[1] > 1
        longest = max(dram)
        contention = longest + (sum(dram) - longest) / p.knowledge.sync.bw_concurrency_cap
        bound = max(max(bodies), contention, slc, matrix, alu)
        if exclusive:
            bound = max(bound, compute, packed * ceil(waves) / max(1e-9, waves))
        serial = sum(bodies)
        return len(costs)*p.issue_us + max(contention, min(serial, (1-rho)*serial + rho*bound))

    def overhead_us(self, *, edges=0, scopes=0, switches=0, graphs=0, events=0):
        p = self.profile
        if any(type(n) is not int or n < 0 for n in (edges, scopes, switches, graphs, events)):
            raise ValueError("event counts must be nonnegative integers")
        if switches and p.enc_switch_us is None:
            raise ValueError("target lacks an encoder switch measurement")
        return (edges*p.serial_drain_us + scopes*p.scope_us + switches*(p.enc_switch_us or 0.)
                + graphs*p.graph_us + events*p.event_us)

    def _drain(self, edges):
        """Dependency time in ms. The measured slope already includes die traffic."""
        return self.overhead_us(edges=edges)*.001

    def sram_chain_delta_us(self, weight_bytes, *, barriers_saved=1, parallel_read_us=0.0,
                            serial_passes=1, grid=1) -> float:
        """Cost of serial reads on one core, net of displaced reads and launches."""
        return _SyncCosts(self.profile.knowledge).chain_delta(
            weight_bytes, barriers_saved, parallel_read_us, serial_passes, grid)

    def ltw_continuation_delta_us(self, fanin, domains, coherent_bytes_per_tg, *,
                                  barriers_saved=1, consumer_weight_bytes=0,
                                  parallel_read_us=0.0, serial_passes=1) -> float:
        """Cost of winner waves including election, before checking fusion legality."""
        return _SyncCosts(self.profile.knowledge).ltw_delta(
            fanin, domains, coherent_bytes_per_tg, barriers_saved,
            consumer_weight_bytes, parallel_read_us, serial_passes)

    def delta_ltw(self, fanin, domains, partial_bytes, *, reduction="sum", rows=1):
        """Incremental winner cost in µs versus a two-stage reducer.

        The probe already charges coherent reads, a vector sum, election and
        the eliminated launch/drain. Add only workload-specific serialization.
        Ordered folds use a scalar dependency prior, not fitted timing data.
        """
        if type(rows) is not int or rows <= 0:
            raise ValueError("expected positive rows per winner")
        delta = self._join(fanin, domains, partial_bytes)
        if reduction == "sum":
            return delta
        p = self.profile
        waves = ceil(domains/p.key.cores)
        if reduction in ("draft", "global"):
            # Draft stripes 3*M row/head pairs over eight SIMD groups. Global
            # uses three groups per row and serializes rows with two barriers.
            rounds = ceil(3*rows/8) if reduction == "draft" else rows
            barriers = 2*rows if reduction == "global" else 0
            steps = fanin*(rounds*_RESCALE_STEPS - 1) + barriers
            return delta + waves*steps*_STEP_US
        if reduction == "nucleus":
            # Stock and winner perform identical compensated merges and bin
            # crossing. The new coherent layout interleaves five 32-bit fields
            # per bin. Model one transaction per touched warp-width line per
            # field, including the final partial warp, instead of a flat read.
            if partial_bytes % 20:
                raise ValueError("expected five words per histogram bin")
            bins = partial_bytes//20
            whole, tail = divmod(bins, p.warp_size)
            lines = whole*5 + ceil(tail*5/p.warp_size)
            extra = lines*5*p.warp_size*4 - partial_bytes
            return delta + waves*fanin*extra/(1000*p.bw_coh_1tg_gbs)
        raise ValueError(f"unrecognized winner reduction {reduction!r}")

    def _shape_join(self, fanin, domains, partial_bytes):
        """Native counts already omit the second launch and its dependency."""
        key = (fanin, domains, partial_bytes)
        delta = self.delta_ltw(*key)
        if self._native is None:
            return delta
        # Exact probe contrasts use the paired removed_us. Interpolated
        # contrasts subtract the current profile's issue and drain slopes.
        return delta + self._removed.get(key, self.profile.issue_us + self.profile.serial_drain_us)

    def check_hw_guardrails(self, *, tile_m: int, tile_n: int, tile_k: int, ilp: int = 1,
                            simdgroups: int = 1, sram_bytes: int = 0, split_k: int = 1,
                            atom_tag: str | None = None, allow_emulated: bool = False,
                            use_pdl: bool = False, use_ltw: bool = False,
                            swizzle_group: int = 1, reuse_k: int | None = None) -> "GuardrailReport":
        """Check a proposed tile, defaulting to the first native matrix atom.

        Swizzled groups reuse A panels of shape (tile_m, reuse_k). Pass the
        workload's full K for reuse across the reduction. The default checks
        one tile when the rest of the workload is unknown.
        """
        hw = self.profile.knowledge
        limits = hw.execution
        scratch = hw.memory.scratchpad()
        cache = hw.memory.outer_cache()
        if atom_tag is None:
            atom = next((a for a in hw.atoms if not a.is_emulated and a.atom_k > 1),
                        hw.atoms[0])
        else:
            atom = next((a for a in hw.atoms if a.tag == atom_tag), None)
        aligned = atom is not None and _tile_aligned(atom, tile_m, tile_n, tile_k)
        depth = tile_k if reuse_k is None else reuse_k
        panel_ok = atom is not None and type(tile_m) is int and tile_m > 0
        depth_ok = type(depth) is int and depth > 0
        strip = _reuse_bytes(atom, tile_m, depth) if panel_ok and depth_ok else 0
        swizzle_ok = depth_ok and _swizzle_fits(cache, swizzle_group, strip)
        return GuardrailReport((
            ("atom", atom is not None),
            ("alignment", aligned),
            ("sram_bytes", type(sram_bytes) is int and
             0 <= sram_bytes <= _scratchpad_capacity(scratch)),
            ("ilp", type(ilp) is int and 0 < ilp <= limits.max_safe_ilp),
            ("threads", type(simdgroups) is int and
             0 < simdgroups * limits.warp_size <= limits.max_threads_per_group),
            ("split_k", type(split_k) is int and split_k > 0 and
             (split_k == 1 or limits.cores > 1 or limits.supports_split_k_single_core)),
            ("emulated", atom is not None and (not atom.is_emulated or allow_emulated is True)),
            ("pdl", not use_pdl or hw.sync.has_pdl),
            ("ltw", not use_ltw or hw.sync.has_atomic_ltw),
            ("swizzle", swizzle_ok),
        ))

    def guardrails(self, *, consumer_grid=None, producer_grid=0, panels=1, consumer_planes=1,
                   carrier_bytes=0, eager_bytes=0, repeat_us=0., saved_us=0., partial_width=1,
                   single_simd=True, live_bytes=0, cold_win=0., bindings=0, shared_bytes=0,
                   vgprs=0, threads=1, resident_groups=1, reassociate=False, bounded=False,
                   cross_fence=False, slice_rotate=False, poison_safe=True, sibling_grids=(),
                   combined_gbs=0., measured_win=False, packed_grid=None, slots=None, split_win=False,
                   paired_region=False):
        """G4 uses fractional cold savings. G7 and G8 require separate measured wins."""
        p, cores = self.profile, self.profile.key.cores
        slots = cores if slots is None else slots
        if slots <= 0 or any(g <= 0 for g in sibling_grids):
            raise ValueError("invalid wave geometry")
        overloaded = (sum(g >= cores for g in sibling_grids) >= 2 and
                      combined_gbs > 1.15*p.dram_read_gbs)
        return dict(
            G1=consumer_grid is None or consumer_grid >= max(producer_grid, .5*cores),
            G2=not single_simd or (0 < panels <= 128 and consumer_planes == 1 and
                                   0 <= carrier_bytes <= 2*eager_bytes and 0 <= repeat_us <= .5*saved_us),
            G3=0 < partial_width and (not single_simd or partial_width <= 32),
            G4=live_bytes >= 0 and (live_bytes <= 16 << 20 or cold_win >= .05),
            G5=(0 <= bindings <= p.max_bindings - int(paired_region) and 0 <= shared_bytes <= p.shared_bytes and
                0 <= vgprs <= p.max_vgprs and 0 < threads <= p.max_threads and
                0 < resident_groups <= max(self._resident.values(), default=1)),
            G6=(not reassociate or bounded) and not cross_fence and not slice_rotate and poison_safe,
            G7=not overloaded or measured_win,
            G8=(packed_grid is None or split_win or bool(sibling_grids) and
                sum(ceil(g/slots) for g in sibling_grids) <= ceil(packed_grid/slots)))

    @staticmethod
    def _gemv(family, K, N):
        # Each group shares an FP32 input vector across its output channels.
        # The first load is cold. Later groups can reuse it from cache.
        channels = Schedule().channels_per_tg
        groups = ceil(N/channels)
        vector = K*4
        return OpSpec(family, groups, K*N + groups*vector, N*4, (groups-1)*vector,
                      vector, K*channels, alu_ops=2*K*N)

    @staticmethod
    def _projection_producer(M, K, N, split_k, schedule, qkv_planes, local_quant):
        s = replace(schedule or Schedule(), split_k=split_k)
        if min(s.tile_n, s.panels_per_tg, s.tile_m, s.tile_k, split_k) <= 0:
            raise ValueError("invalid split projection geometry")
        if K % split_k == 0:
            # A panel cannot straddle a split boundary. The packed QKV
            # projection has 576-wide pieces, hence nine 64-wide steps.
            s = replace(s, tile_k=gcd(s.tile_k, K//split_k))
        panels = ceil(N/(s.tile_n*s.panels_per_tg))
        domains = panels*ceil(M/s.tile_m)
        scratch = M*N*4*split_k
        # Only the output projection rereads FP32 inputs for panel-local
        # quantization. QKV uses either one or three prequantized planes.
        plane = M*(K*4 if local_quant else K+4)
        inputs = (qkv_planes or 1)*plane
        repeats = panels*plane - inputs
        return OpSpec("dense", domains*split_k, (K+4)*N + inputs + repeats, scratch, repeats,
                      inputs, K*N/panels, M=M, N=N, K=K, schedule=s)

    def _projection_cost(self, M, K, N, split_k, schedule, ltw, *, qkv_planes=0, local_quant=False):
        """Return resource time, dispatch count, RAW edges, incremental LTW time."""
        producer = self._projection_producer(M, K, N, split_k, schedule, qkv_planes, local_quant)
        p = self.profile
        resource = self.op_cost(producer).us - p.issue_us
        if split_k == 1:
            return resource, 1, 0, 0.
        s = producer.schedule
        scratch, inputs = producer.write_bytes, producer.live_bytes
        payload = min(M, s.tile_m)*s.tile_n*s.panels_per_tg*4
        domains = producer.grid//split_k
        # Paired Q/K/V heads share 40 leaders. Splitting off the output
        # gate moves its 48 single arrivals out of the projection grid.
        if qkv_planes:
            singles = 7 if N == 87*64 else 55
            domains = 40 + singles
        reducer = OpSpec("dense", min(4*p.key.cores, ceil(split_k/16)*domains),
                         scratch, M*N*2, scratch, inputs, scratch, M*N*split_k)
        resource += self.op_cost(reducer).us - p.issue_us
        delta = self._shape_join(split_k, domains, payload) if ltw else 0.
        if qkv_planes and ltw:
            delta = (singles*delta + 40*self._shape_join(2*split_k, domains, payload))/domains
        if ltw and self._native is not None:
            return resource, 1, 0, delta
        return resource, 2, 1, delta

    def projection_us(self, M, K, N, split_k, *, schedule=None, ltw=True):
        """Mean per-visit cost for schedule search, matching the isolated bucket."""
        if M == 1:
            return self.op_cost(self._gemv("dense", K, N)).us
        # The optimizer replaces all 48 dense visits. Half have independent
        # Q/K/V activations and half share a single quantized input.
        planes = (1, 3) if (K, N) in ((2304, 135*64), (2304, 87*64)) else (0,)
        total = 0.
        for count in planes:
            resource, issues, edges, delta = self._projection(
                M, K, N, split_k, schedule, ltw, qkv_planes=count,
                local_quant=(K, N) == (3072, 2304))
            total += resource + issues*self.profile.issue_us + self.overhead_us(edges=edges) + delta
        return total / len(planes)

    def _draft_attention_us(self, M, ctx):
        """Resource cost only. The draft block already includes both dispatches."""
        total = 0.
        # The first two layers query every mask position. The last may slice
        # its queries, but all eight proposal keys and values remain visible.
        local = min(ctx, 1023)+8
        for rows, span, splits in ((8, local, 8), (8, ctx+8, 16), (M-1, local, 8)):
            kv = 2*8*128*span*2  # BF16 K and V, shared across the draft rows
            scratch = 8*splits*rows*3*(128+2)*4
            output = rows*3072*4
            producer = OpSpec("draft", 8*splits, kv, scratch, alu_ops=4*3072*rows*span)
            merge = OpSpec("draft", 8, scratch, output, scratch, output, scratch,
                           scratch//4, latency_us=ceil(3*rows/8)*_RESCALE_STEPS*splits*_STEP_US)
            total += self.op_cost(producer).us + self.op_cost(merge).us - 2*self.profile.issue_us
        return total

    def _shape_cost(self, phase, M, ctx, domain, flash_splits, capacity=None):
        """Sparse MoE verification geometry, grouped by visits as in the phase profiler.

        The portable model prices two dispatches, one RAW edge and the signed J-Q contrast.
        Native runtimes price the surviving dispatch and only the winner body.
        """
        full = phase.startswith("full")
        if full and ctx:
            # Only KV attention depends on context. Cache the other visit classes
            # across adjacent decoding positions, including changing acceptance.
            base = dict(self._base("full", M, 0, domain, None, None))
            for name, ms in self._parts("iso_attn_indep", M, ctx, domain, flash_splits, capacity):
                base[name] = base.get(name, 0.) + ms
            if M > 1:
                base["draft"] += self._draft_attention_us(M, ctx)*.001
            return tuple(base.items())
        family = phase.split("_")[1] if phase.startswith("iso_") else phase
        family = {"lm": "lm_head", "attention": "attn", "draft": "draft"}.get(family, family)
        if not full and family not in ("moe", "attn", "dense", "lm_head", "draft"):
            raise ValueError(f"unknown simulation phase {phase!r}")
        p = self.profile
        d, f, vocab = 2304, 1152, 3126*64
        costs = {}
        issues = edges = scopes = events = 0
        joins = 0.
        independent = phase.endswith("_indep")

        def add(count, op):
            nonlocal issues
            issues += count
            costs[op.family] = costs.get(op.family, 0.) + count*(self.op_cost(op).us - p.issue_us)

        if full or family == "moe":
            # Expert-union prior, capped for masked breadth-first proposal trees.
            # NVFP4 carries a scale per 16 values, MXFP8 one per 32 values.
            active = min(M, 4) if domain == "coupled" else M
            if self.moe_prune.enabled and active > 1:
                groups = ((6, 9/16, .56, 0), (36, 9/16, .56, 1), (2, 9/16, .56, 2),
                          (4 if full else 0, 33/32, .63, 2))
            else:
                groups = ((44, 9/16, .56, None), (4 if full else 0, 33/32, .63, None))
            for visits, codec, exponent, stage in groups:
                if not visits:
                    continue
                base_u = min(128., 8*active**exponent)
                unique = (base_u if stage is None else expected_unique_experts(
                    128, 8, active, self.moe_prune, stage=stage, exponent=exponent, base_unique=base_u))
                reads = d*f*unique*codec*self.moe_bytes
                alu = d*f*(4*unique + 16*active)
                activated = 8*active*f*2
                projected = 8*active*d*2
                add(visits, OpSpec("moe", f*8, 2*reads + active*d*2, activated,
                                   alu_ops=2*alu, residency="light"))
                add(visits, OpSpec("moe", d//4, reads+activated, projected, alu_ops=alu))
                add(visits, OpSpec("moe", d//4, projected, M*d*2, projected, activated, projected,
                                   alu_ops=16*active*d, residency="medium"))
                edges += 2*visits
            if not full and not independent:
                edges += 43*5  # five dependencies between adjacent expert visits

        if full or family == "dense":
            costs["dense"] = 0.
            proj_n = (87 if self.split_ogate_parallel_attn else 135)*64
            if M == 1:
                add(48, self._gemv("dense", d, proj_n))
                add(48, self._gemv("dense", 3072, d))
            else:
                for visits, (body, dispatch, raw, delta) in (
                    (24, self._projection(M, d, proj_n, 4, None, True, qkv_planes=1)),
                    (24, self._projection(M, d, proj_n, 4, None, True, qkv_planes=3)),
                    (48, self._projection(M, 3072, d, 12, None, True, local_quant=True)),
                ):
                    costs["dense"] += visits*body
                    issues += visits*dispatch
                    edges += visits*raw
                    joins += visits*delta
            if not full and not independent:
                edges += 95*2

        if family == "attn":
            # Two TGs per KV head and row for sliding, four rows per global tile.
            # Each head accumulates three query vectors, a max and a mass.
            cap = ctx if capacity is None else capacity
            g_splits = global_flash_splits(cap)
            global_uses_flash = flash_splits is not None or g_splits > 0
            splits = flash_splits if flash_splits is not None else (g_splits if g_splits > 0 else 2)
            tiled = self.sliding_tilem_s16 and M in (4, 8)
            gate_bytes = M*3072*2
            # Assume 80% overlap for the split gate / attention pair until
            # a device-specific calibration supplies the coefficient.
            rho = self._rho.get("ogate_attn", .8)
            sliding = (40, min(ctx, 1024), 1 if tiled else M, 16 if tiled else 2)
            global_visit = (8, ctx, ceil(M/4) if global_uses_flash else M, splits)
            for visits, span, groups, fanin in (sliding, global_visit):
                local = visits == 40
                kv = 2*8*128*span
                payload = 3*(128+2)*4
                scratch = 8*M*fanin*payload
                # Stock sliding (and <=1024 global fallback) assigns eight SIMD
                # groups per split across keys, flash assigns four, while tiled
                # sliding assigns one query row per SIMD group so each row still
                # walks ceil(span / fanin) keys.
                uses_kvrow = local or not global_uses_flash
                key_lanes = fanin if (local and tiled) else (8 if uses_kvrow else 4)*fanin
                chain = ceil(span/key_lanes)*3*(2+2+1)*_STEP_US
                rel_bytes = 16*span*2
                # A shared sliding tile unpacks KV once for all query rows.
                unpack = 1 if local and tiled else M
                producer = OpSpec("attn", 8*groups*fanin, (kv + rel_bytes)*groups, scratch,
                                  (kv + rel_bytes)*(groups-1), scratch, kv + rel_bytes,
                                  kv*(4*unpack + M*3*(2+4)), latency_us=chain,
                                  residency="medium" if local and tiled else "heavy")
                if self.split_ogate_parallel_attn:
                    sg, sk = ogate_nax_schedule(M, sliding=local, capacity=cap, k=d)
                    gate = self._projection_producer(
                        M, d, 48*64, sk, Schedule(simdgroups=sg, split_k=sk), 1, False)
                    if sk > 1:
                        # The winning group rereads INT32 partials in the gate
                        # dispatch. Only the BF16 vector reaches the attention merge.
                        partials = gate.write_bytes
                        gate = replace(gate, read_bytes=gate.read_bytes + partials,
                                       reusable_bytes=gate.reusable_bytes + partials,
                                       reuse_distance=max(gate.reuse_distance, partials),
                                       write_bytes=partials + gate_bytes, alu_ops=partials//4)
                    else:
                        gate = replace(gate, write_bytes=gate_bytes)
                    issues += 2*visits
                    body = self.epoch_us((gate, producer), rho) - 2*p.issue_us
                else:
                    issues += visits
                    body = self.op_cost(producer).us - p.issue_us
                if not local and global_uses_flash and self.global_kpref and (M <= 4 or cap <= 4096):
                    # Assume a 2% saving on exposed producer time. The gate,
                    # merge, issue and drain costs do not benefit from prefetch.
                    gate_us = self.op_cost(gate).us - p.issue_us if self.split_ogate_parallel_attn else 0.
                    body -= .02*max(0., body - gate_us)
                costs["attn"] = costs.get("attn", 0.) + visits*body
                # Tiled sliding merge folds two ordered 8-slot halves then combines
                # each half into the sink (16 inner + 2 outer sequential rescales).
                depth = fanin + 2 if local and tiled else fanin
                add(visits, OpSpec("attn", 8*M, scratch + gate_bytes, M*3072*4, scratch,
                                   M*3072*4, scratch, scratch//4,
                                   latency_us=_RESCALE_STEPS*depth*_STEP_US))
                edges += visits
                if M > 1 and local and not (tiled or self.split_ogate_parallel_attn):
                    joins += visits*self._shape_join(fanin, 8*M, payload)
                    if self._native is not None:
                        issues -= visits
                        edges -= visits
            if not independent:
                edges += 47*5

        if full or family == "lm_head":
            logits = "logits" in phase or full and not domain.endswith("greedy")
            if M == 1:
                head = self._gemv("lm_head", d, vocab)
                stats, entries = head.write_bytes, vocab
            else:
                panels = 3126 if (M > 4 or (self.w27_lm_head_m4_sg4 and not logits)) else 1563
                inputs = M*(d+4)  # prequantized INT8 plus one FP32 row scale
                stats, entries = M*panels*12, M*panels
                head = OpSpec("lm_head", panels, vocab*(d+4) + panels*inputs, stats + logits*4*vocab*M,
                              (panels-1)*inputs, inputs, d*vocab//panels, M=M, N=vocab, K=d)
            add(1, head)
            if not logits:
                add(1, OpSpec("lm_head", M, stats, 4*M, stats, 0, stats, 4*entries))
                edges += 1

        if (full or family == "draft") and M > 1:
            # Three draft blocks. QKV, output, gate/up and down are separate
            # matrices, so short-K fill and padding are evaluated independently.
            def draft(count, rows, K, N):
                panels, inputs = N//64, rows*K*4
                add(count, OpSpec("draft", panels, K*N + panels*inputs, rows*N*2,
                                  (panels-1)*inputs, inputs, K*64, M=rows, N=N, K=K))

            draft(3, M, d, 2048)  # committed taps to context K and V
            draft(3, 8, d, 5120)
            for K, N in ((3072, d), (d, 2*9216), (9216, d)):
                draft(2, 8, K, N)
                draft(1, M-1, K, N)
            panels, inputs = vocab//64, (M-1)*d*4
            add(1, OpSpec("draft", panels, vocab*d*9/16 + panels*inputs, (M-1)*vocab*4,
                          (panels-1)*inputs, inputs, d*64*9/16, alu_ops=4*vocab*d,
                          M=M-1, N=vocab, K=d))
            if ctx:
                costs["draft"] += self._draft_attention_us(M, ctx)
            # Static Markov terms project the committed feature once and the
            # block hidden states together into the three gate vectors.
            rank = 256
            gates = 3*rank
            panels = gates//64
            for rows in (1, M-1):
                inputs = rows*d*4
                add(1, OpSpec("draft", panels, d*gates*4 + panels*inputs, rows*gates*4,
                              (panels-1)*inputs, inputs, d*64*4, alu_ops=2*rows*d*gates))
            # Three 16-bit recurrent maps over state and token embedding. The
            # fused W8 fold loads one FP32 latent per 32 vocabulary entries,
            # plus the base logit, scale and bias per entry.
            recurrent = gates*2*rank
            add(M-1, OpSpec("draft", rank, recurrent*2 + 2*rank*4, 2*rank*4,
                            alu_ops=2*recurrent))
            groups, latent = ceil(vocab/32), rank*4
            winners = groups*8
            add(M-1, OpSpec("draft", groups, vocab*(rank + 3*4) + groups*latent, winners,
                            (groups-1)*latent, latent, 32*rank, 2*vocab*rank))
            add(M-1, OpSpec("draft", 1, winners, 8, winners, latent, winners, 2*groups))
            issues += 3*11 + 3*(M-1)  # row prep, attention, recurrent decisions, and draft KV/FIFO commit
            edges += 82 + 8*(M-1)
        if full:
            # One slab clear, then QKV/attention/projection and router/expert
            # chains with interleaved LoopMix. Internal RAW edges counted above.
            # Each layer executes ~13 serialized dispatches (block read, QKV,
            # post-QKV, KV scatter, attention, o_proj, conv/norm/res, router,
            # ballot/sort, MoE gate/up/down/reduce).
            issues += 1 + 48*2
            edges += 48*13 + 24
            # Price the two-stage router and LoopMix controls before applying
            # the signed winner contrasts. The single-token path keeps both
            # stages. Each of 16 router tiles shares one input across 8 logits.
            router = 128*d*2 + 128*4
            inputs = M*d*4
            logits = M*128*4
            add(48, OpSpec("router", 16*M, M*router + 16*inputs, logits,
                           (M-1)*router + 15*inputs, inputs, router, 2*M*128*d))
            add(48, OpSpec("router", M, logits, M*8*8, logits, inputs, logits,
                           8*M*128, latency_us=8*ceil(128/p.warp_size)*_STEP_US))
            # One MLP and three QKV planes. Each consumes the shared residual,
            # its own message, and two BF16 gates expanded from rank 64.
            for planes in (1, 3):
                rows = M*planes
                weights = planes*2*d*64*2
                raw = M*d*4
                low = rows*64*2
                partials = rows*16*160*4
                reads = M*weights + 2*planes*raw + 16*low
                repeats = (M-1)*weights + (planes-1)*raw + 15*low
                add(24, OpSpec("loopmix", rows*16, reads, partials, repeats, raw+low,
                               weights, 2*rows*2*d*64))
                outputs = rows*d*2 + (rows*(d+4) if planes == 3 else 0)
                add(24, OpSpec("loopmix", rows, partials + d*2, outputs, partials, raw,
                               partials, partials//4, latency_us=16*_STEP_US))
            edges += 96
            if M > 1:
                pruned_nvfp4 = 0
                if self.moe_prune.enabled:
                    pruned_nvfp4 = sum(v for v, st in ((6, 0), (36, 1), (2, 2))
                                       if self.moe_prune.tau_for_stage(st, M) > 0.0)
                unpruned_nvfp4 = 44 - pruned_nvfp4
                joins += (unpruned_nvfp4*self._shape_join(16, M, 8*4)
                          + (4 + pruned_nvfp4)*self._shape_join(16*M, 1, 8*4))
                two_stage = self.w27_lm_mlp_2stage and 6 <= M <= 8
                mlp_ltw = 0. if two_stage else self._shape_join(16, M, 160*4)
                joins += 24*(mlp_ltw + self._shape_join(16, 3*M, 160*4))
                if self._native is not None:
                    collapsed = 48 + 24 + (0 if two_stage else 24)
                    issues -= collapsed
                    edges -= collapsed
            if M > 1 and domain.endswith("greedy"):
                # The child read is present even without an enabled overlap.
                child = OpSpec("draft", M, M*d*2, M*4, alu_ops=2*M*d)
                rho = self._rho.get("head_child", 0.)
                overlap = self.epoch_us((head, child), rho) - self.op_cost(head).us
                costs["draft"] += overlap - p.issue_us
                issues += 1
                scopes += int(bool(rho))
                events += 2 if rho and p.event_us else 0
        if self._native is None:
            switches = 24 if full and p.enc_switch_us is not None else 0
            graphs = int(full and p.knowledge.sync.has_graph)
        else:
            switches = 0
            graphs = int(self._native["icb_segments"]) if full else 0
        overhead = self.overhead_us(scopes=scopes, events=events, switches=switches, graphs=graphs)
        costs.update(overhead=issues*p.issue_us + overhead, joins=joins)
        return tuple((k, us*.001) for k, us in costs.items()) + (("serial_drain", self._drain(edges)),)

    def breakdown(self, phase, M, ctx, domain, E_L, *, flash_splits=None, capacity=None):
        if (type(M) is not int or type(ctx) is not int or M <= 0 or ctx <= 0 or
                not isfinite(E_L) or E_L <= 0 or not domain or
                flash_splits is not None and (type(flash_splits) is not int or flash_splits <= 0) or
                capacity is not None and (type(capacity) is not int or capacity < ctx)):
            raise ValueError("expected positive width, context, capacity, acceptance and split count")
        return dict(self._parts(phase, M, ctx, domain, flash_splits, capacity))

    def predict(self, phase, M, ctx, domain, E_L, *, capacity=None):
        return sum(self.breakdown(phase, M, ctx, domain, E_L, capacity=capacity).values())

    def simulate_round(self, M, ctx, domain, E_L, *, capacity=None):
        parts = self.breakdown("full", M, ctx, domain, E_L, capacity=capacity)
        if self._native is not None:
            return self._native_round(parts, M, domain, E_L)
        gpu = sum(parts.values())
        wall = gpu + self._host.get(domain, self._host.get("full", 0.))*.001
        return dict(gpu_ms_per_round=gpu, wall_ms_per_round=wall, gpu_tok_s=1000*E_L/gpu,
                    wall_tok_s=1000*E_L/wall, **{k+"_ms": v for k, v in parts.items()})

    def _native_round(self, parts, M, domain, E_L):
        host = _lookup_host_us(self._native, M, domain)
        gap = self._native["agx_minus_hw_us"]
        hw = sum(parts.values())
        agx = hw + gap/1000
        wall = agx + host/1000  # wall minus AGX already includes CPU encoding
        return dict(runtime=self.runtime, hw_gpu_ms_per_round=hw, agx_gpu_ms_per_round=agx,
                    agx_minus_hw_us=gap, host_us=host, gpu_ms_per_round=agx,
                    wall_ms_per_round=wall, gpu_tok_s=1000*E_L/agx, wall_tok_s=1000*E_L/wall,
                    **{k+"_ms": v for k, v in parts.items()})

    def simulate_tape_round(self, payload_ms, *, dispatches, barriers, segments, M,
                            domain="greedy", E_L=1.0, none_barriers: int = 0,
                            sram_chain_us: float = 0.0):
        """Price a native tape after LTW collapse, with payload excluding launch costs.

        NONE edges are included in barriers and contribute zero drain.
        sram_chain_us is a signed adjustment. Count each saved launch or
        barrier only once when supplying a net chain delta.
        """
        if self._native is None:
            raise ValueError("tape simulation requires a native runtime")
        if (type(M) is not int or M <= 0 or not domain or not isfinite(E_L) or E_L <= 0
                or not isfinite(payload_ms) or payload_ms < 0
                or any(type(n) is not int or n < 0 for n in (dispatches, barriers, segments, none_barriers))
                or none_barriers > barriers):
            raise ValueError("invalid tape geometry, payload or acceptance")
        _numbers(sram_chain_us, minimum=None)
        overhead = dispatches*self.profile.issue_us + self.overhead_us(graphs=segments)
        parts = dict(payload=payload_ms, overhead=overhead/1000,
                     serial_drain=self._drain(barriers - none_barriers))
        if sram_chain_us:
            parts["sram_chain"] = sram_chain_us / 1000
            if sum(parts.values()) < 0:
                raise ValueError("negative tape duration")
        return self._native_round(parts, M, domain, E_L)

    def predict_unique_experts(self, active_B: int, *, M: int = 1, kv_mode: str = "private",
                               shared_phase: str = "steady", topology: str = "synchronous"
                               ) -> tuple[float, float, float]:
        """Stage 1A mean expert unions and sorted NVFP4 runs of up to eight routes."""
        # A partially filled lockstep batch still occupies three physical cohorts.
        if type(active_B) is not int or active_B < 1:
            raise ValueError("active_B must be a positive integer")
        capacity = 3 * ceil(active_B / 3) if topology == "lockstep" else active_B
        MultiStreamSpec(capacity, active_B=active_B, M=M, topology=topology,
                        kv_mode=kv_mode, shared_phase=shared_phase)
        rows = active_B * M
        shared = kv_mode == "shared_prefix"
        if shared and shared_phase == "step0":
            # Each of the eight common experts receives one route per
            # verified row, including all M rows of a speculative stream.
            return 8., 8., 8. * ceil(rows / 8)
        if shared:
            # Interpolate the observed phase-specific divergence in log2(batch),
            # continuing the last doubling slope above the largest measured B.
            def divergence(values):
                x = log2(rows)
                i = min(3, int(x))
                return values[i] + (x - i) * (values[i+1] - values[i])

            if shared_phase == "all_steps":
                nv = divergence((8., 11.73, 16.62, 22.32, 28.17))
                mx = divergence((8., 11.68, 16.37, 21.32, 26.64))
                overflow = .1588
            else:
                nv = divergence((8., 12.65, 19.28, 26.96, 34.01))
                mx = divergence((8., 12.46, 18.73, 25.82, 31.77))
                overflow = .10156
        else:
            def gamma(eta):
                r = 2.2
                return 128 - 120 * (1 + eta * 8 * (rows - 1) / (120 * r))**(-r)

            nv, mx = gamma(.93), gamma(.955)
            overflow = .0057 if M == 1 else .0095 if M < 8 else .01893
        correlation = float(np.interp(M, (1, 4, 8), (1., .75, .67)))
        if topology == "lockstep":
            correlation *= 1.198 if shared else 1.029
        limit = min(128, 8 * rows)
        nv, mx = (min(float(limit), u * correlation) for u in (nv, mx))
        # Fraction of experts with a second run at 16 rows. Beyond this,
        # extrapolate subject to the minimum runs needed to fit all routes.
        runs = max(rows, nv * (1 + overflow * max(0, rows - 8) / 8))
        return nv, mx, min(8. * rows, runs)

    def _stream_stage(self, rows, occupancy, nv_visits, mx_visits):
        """Col-panel-64 and sorted ALU service, plus weight bytes.

        Portable timings include Stage 1B per-op launch gaps; native Metal 4 tapes
        price all 833 dispatches and 832 barriers separately in simulate_tape_round.
        """
        p = self.profile
        visits = nv_visits + mx_visits
        tiles = ceil(rows / 16)
        # The second NAX tile fills idle groups. Each further pair needs
        # another wave. Both tiles sweep weights, including the router.
        waves = ceil(tiles / 2)
        scale = visits / 48 * SYNTHETIC_M5U_PROFILE.dram_read_gbs / p.dram_read_gbs
        native = self._native is not None
        if native:
            proj = 1.72 + .85 * max(0., (16 - rows) / 15)
            oproj = 1.30
            nv_rates, mx_rates = (360, 680, 790, 920), (480, 720, 880, 980)
        else:
            proj = 2.92 + 1.25 * max(0., (16 - rows) / 15)
            oproj = 2.50
            nv_rates, mx_rates = (232, 665, 740, 840), (381, 685, 875, 950)
        parts = dict(proj6=(proj * waves + .28 * (tiles // 2)) * scale,
                     o_proj=(oproj * waves + .10 * (tiles // 2)) * scale)
        traffic = visits * 29_977_184 * tiles
        nv, mx, runs = occupancy
        # Repeated runs reload an expert. Use the NV overflow fraction for
        # MX, with its own union and wider weights. Rates ramp with grid fill.
        for name, count, union, codec, rates in (
                ("moe_nvfp4", nv_visits, nv, 9/16, nv_rates),
                ("moe_mxfp8", mx_visits, mx, 33/32, mx_rates)):
            weights = count * 3 * 2304 * 1152
            reads = weights * codec * union * (runs / nv) * self.moe_bytes
            traffic += reads
            gbs = float(np.interp(union, (8, 22, 48, 76), rates))
            gbs *= p.dram_read_gbs / SYNTHETIC_M5U_PROFILE.dram_read_gbs
            alu_ms = 2 * weights * 8 * rows / (1e9 * p.alu_f32_tops)
            parts[name] = max(reads / (1e6 * gbs), alu_ms)
        return parts, traffic

    def simulate_multistream(self, spec: MultiStreamSpec, *,
                             tape_counts: dict | None = None) -> MultiStreamReport:
        """Price one steady-state round, optionally with native tape counts.

        The breakdown sums to hardware time. Bytes per committed token cover
        target weight sweeps and FP8 KV traffic as in the Stage 1A roofline.
        """
        if tape_counts is not None and self._native is None:
            raise ValueError("tape simulation requires a Metal 4 runtime")
        b, m = spec.active_B, spec.M
        rows = b * m
        lock = spec.topology == "lockstep"
        # Partial cohorts pay for the widest edge stage. Completions are
        # averaged over the three macro-steps that serve every active lane.
        k = ceil(b / 3) if lock else b
        width = k * m
        occupancy = self.predict_unique_experts(b, M=m, kv_mode=spec.kv_mode,
                                                shared_phase=spec.shared_phase,
                                                topology=spec.topology)
        bw = self.profile.dram_read_gbs
        if lock:
            edge = self.predict_unique_experts(k, M=m, kv_mode=spec.kv_mode,
                                               shared_phase=spec.shared_phase)
            pre, pre_bytes = self._stream_stage(width, edge, 6, 0)
            loop, loop_bytes = self._stream_stage(rows, occupancy, 12, 0)
            coda, coda_bytes = self._stream_stage(width, edge, 2, 4)
            traffic = pre_bytes + loop_bytes + coda_bytes
            # Independent cohorts can co-issue. In the absence of measured
            # overlap assume half of the shorter service overlaps, bounded
            # by a sustained 85% read roof. Apportion time across families.
            edges = sum(pre.values()) + sum(coda.values())
            middle = sum(loop.values())
            service = max(edges + middle - .5 * min(edges, middle), traffic / (1e6 * .85 * bw))
            parts = {key: (pre[key] + loop[key] + coda[key]) * service / (edges + middle)
                     for key in loop}
        else:
            parts, traffic = self._stream_stage(rows, occupancy, 44, 4)

        tile = spec.lm_head_tile_m or (16 if width <= 16 else 32)
        sweeps = ceil(width / tile)
        scale = SYNTHETIC_M5U_PROFILE.dram_read_gbs / bw
        # The second tile partially reuses the first weight sweep.
        parts["lm_head"] = (.65 * ceil(sweeps / 2) + .39 * (sweeps // 2)) * scale
        state, allocated, reads, queries = _stream_kv(spec)
        traffic += 461_747_688 * sweeps + reads
        # Fit to the independent attention slope (~0.36 ms / 2K lane).
        # Sharing removes reads while each query still runs its own softmax.
        fraction = .5 if lock else 1.
        attn_base = .55 if self._native is not None else 2.95
        attn_rbw = 520e6 if self._native is not None else 420e6
        parts["attn"] = (attn_base * fraction + reads / attn_rbw + queries * m / 1470e6) * scale
        parts["draft"] = 0.
        if m > 1:
            def draft_ms(length):
                return self.breakdown("iso_draft", m, max(1, length), spec.domain, spec.E_L)["draft"]

            # Average over active cohorts for lockstep, retaining the same
            # edge service width k as the prelude, coda and head.
            lengths = spec.positions[:b] if spec.positions else (spec.ctx,)
            if lengths.count(lengths[0]) == len(lengths):
                parts["draft"] = k * draft_ms(lengths[0])
            else:
                parts["draft"] = k * sum(map(draft_ms, lengths)) / b
        # The Stage 1B glue/barrier prior includes issue and drain. Native
        # tapes replace those charges using actual direct_m4 plan counts (833/832).
        if self._native is None:
            parts["glue"] = 1.45 * fraction + .04 * width
            if self.coeffs is not None:
                for family in ("proj6", "o_proj", "moe_nvfp4", "moe_mxfp8", "lm_head", "attn", "glue"):
                    if family in parts:
                        parts[family] *= self._beta.get(family, 1.)
            parts.update(overhead=0., serial_drain=0.)
            hw = agx = sum(parts.values())
            wall = agx + self._host.get(spec.domain, self._host.get("full", 0.)) * .001
        else:
            parts["glue"] = .14 * fraction + .04 * width
            if self.coeffs is not None:
                for family in ("proj6", "o_proj", "moe_nvfp4", "moe_mxfp8", "lm_head", "attn", "glue"):
                    if family in parts:
                        parts[family] *= self._beta.get(family, 1.)
            counts = dict(dispatches=ceil(833 * fraction), barriers=ceil(832 * fraction),
                          segments=self._native["icb_segments"])
            if tape_counts is not None:
                if not isinstance(tape_counts, dict) or tape_counts.keys() - counts.keys():
                    raise ValueError("expected dispatches, barriers and segments")
                counts.update(tape_counts)
            clock = self.simulate_tape_round(sum(parts.values()), **counts, M=m,
                                             domain=spec.domain, E_L=spec.E_L)
            parts.update(overhead=clock["overhead_ms"], serial_drain=clock["serial_drain_ms"])
            hw, agx = clock["hw_gpu_ms_per_round"], clock["agx_gpu_ms_per_round"]
            wall = clock["wall_ms_per_round"]
        tokens = b * spec.E_L / (3 if lock else 1)
        itl = wall * b / tokens
        return MultiStreamReport(spec, b, rows, *occupancy, hw, agx, wall, 1000 * tokens / wall,
                                 itl, 1000 / itl, state, traffic / tokens, tile, sweeps, parts,
                                 allocated_state_bytes=allocated)

    def compare_sync_vs_lockstep(self, k: int, *, ctx: int = 2048, kv_mode: str = "private",
                                 prefix_len: int = 0) -> dict:
        """Compare schedules at equal concurrency (3k streams)."""
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        spec = MultiStreamSpec(3 * k, ctx=ctx, kv_mode=kv_mode, prefix_len=prefix_len)
        sync = self.simulate_multistream(spec)
        lock = self.simulate_multistream(replace(spec, topology="lockstep"))
        # Over three macro-steps each stream finishes once. Count invocations
        # separately from the physical row tiles within one invocation.
        return dict(sync_report=sync, lockstep_report=lock,
                    sync_over_lockstep_thru=sync.agg_tok_s / lock.agg_tok_s,
                    lockstep_over_sync_itl=lock.itl_ms / sync.itl_ms,
                    lockstep_over_sync_bytes_per_tok=lock.bytes_per_tok / sync.bytes_per_tok,
                    sweeps_ratio=3 * 24 / 48, lm_head_ratio=3.,
                    winner=sync.spec.topology if sync.agg_tok_s >= lock.agg_tok_s else lock.spec.topology)

    def check_guardrails(self, **kwargs):
        return GuardrailReport(tuple(self.guardrails(**kwargs).items()))

    def sensitivity(self, M, ctx, domain, E_L):
        """One-sided finite differences. Integer levers use attainable increments."""
        p = self.profile
        args = dict(M=M, ctx=ctx, domain=domain, E_L=E_L)
        baseline = self.simulate_round(**args)
        result = {}

        def record(name, value, delta, changed):
            ms = changed["gpu_ms_per_round"] - baseline["gpu_ms_per_round"]
            tps = changed["gpu_tok_s"] - baseline["gpu_tok_s"]
            result[name] = dict(baseline=value, delta=delta, delta_ms=ms, delta_tok_s=tps,
                                d_ms_dp=ms/delta, d_tok_s_dp=tps/delta,
                                elasticity_ms=ms*value/(delta*baseline["gpu_ms_per_round"]),
                                elasticity_tok_s=tps*value/(delta*baseline["gpu_tok_s"]))

        flags = dict(w27_lm_mlp_2stage=self.w27_lm_mlp_2stage,
                     w27_lm_head_m4_sg4=self.w27_lm_head_m4_sg4,
                     split_ogate_parallel_attn=self.split_ogate_parallel_attn,
                     sliding_tilem_s16=self.sliding_tilem_s16, global_kpref=self.global_kpref,
                     runtime=self.runtime, metal4_overlay=self._metal4_overlay,
                     moe_prune=self.moe_prune)

        def measure(name, value, step, **changes):
            new_profile = replace_profile_consistent(p, **changes)
            coeffs = replace(self.coeffs, key=new_profile.key) if self.coeffs else None
            options = flags
            if self._native is not None and name in ("issue_us", "serial_drain_us", "graph_us"):
                field = "drain_us" if name == "serial_drain_us" else name
                rt = self._native | {field: value+step}
                runtimes = self._metal4_overlay["runtimes"] | {self.runtime: rt}
                options = dict(flags, metal4_overlay=self._metal4_overlay | {"runtimes": runtimes})
            sim = SelkieSim(new_profile, coeffs, moe_bytes=self.moe_bytes, **options)
            record(name, value, step, sim.simulate_round(**args))

        for name in ("dram_read_gbs", "dram_write_gbs", "dram_rw_gbs", "cache_bytes", "cache_gbs",
                     "alu_f32_tops", "bw_coh_1tg_gbs", "issue_us", "serial_drain_us", "scope_us",
                     "enc_switch_us", "graph_us", "event_us"):
            value = getattr(p, name)
            if value is None:
                continue
            step = max(1, round(value*.1)) if name == "cache_bytes" else .1*(value or 1.)
            measure(name, value, step, **{name: value+step})
        for name in ("cores", "dies"):
            value, step = getattr(p.key, name), 1
            measure(name, value, step, key=replace(p.key, **{name: value+step}))
        for name in ("matrix_tops", "residency"):
            items = getattr(p, name)
            for key, value in items:
                step = 1 if name == "residency" else .1*value
                varied = tuple((k, v+step if key == k else v) for k, v in items)
                measure(name+"."+key, value, step, **{name: varied})
        # Vary one measured J-Q contrast at a time, preserving its five-arm
        # identity. This also exposes the interpolation weights on nearby shapes.
        for i, j in enumerate(p.joins):
            shifted = replace(j, collapse_us=j.collapse_us+.1, delta_us=j.delta_us+.1)
            name = f"joins.{j.family}.{j.fanin}x{j.domains}x{j.partial_bytes}"
            measure(name, j.delta_us, .1, joins=p.joins[:i]+(shifted,)+p.joins[i+1:])
        coeffs = self.coeffs or CalibrationCoeffs(p.key)
        step = .05 if self._fraction < .8 else -.05
        varied = replace(coeffs, cache_fraction=self._fraction+step)
        record("cache_fraction", self._fraction, step,
               SelkieSim(p, varied, moe_bytes=self.moe_bytes, **flags).simulate_round(**args))
        rho = self._rho.get("head_child", 0.)
        step = .1 if rho <= .9 else -.1
        varied = replace(coeffs, overlap_rho=tuple((self._rho | {"head_child": rho+step}).items()))
        record("overlap_rho.head_child", rho, step,
               SelkieSim(p, varied, moe_bytes=self.moe_bytes, **flags).simulate_round(**args))
        splits = global_flash_splits(ctx) or 2
        changed_ms = sum(self.breakdown("full", M, ctx, domain, E_L, flash_splits=splits+1).values())
        if self._native is not None:
            changed_ms += self._native["agx_minus_hw_us"]/1000
        record("flash_splits", splits, 1, dict(gpu_ms_per_round=changed_ms, gpu_tok_s=1000*E_L/changed_ms))
        for name, step in (("M", -1 if M >= 8 else 1), ("ctx", max(1, round(.1*ctx))), ("E_L", .25)):
            record(name, args[name], step, self.simulate_round(**(args | {name: args[name]+step})))
        other = "coupled" if domain == "greedy" else "greedy"
        record("domain", 0, 1, self.simulate_round(M, ctx, other, E_L))
        result["domain"].update(source=domain, target=other)
        changed = SelkieSim(p, self.coeffs, moe_bytes=.9*self.moe_bytes, **flags)
        record("moe_bytes", self.moe_bytes, -.1*self.moe_bytes, changed.simulate_round(**args))
        for key in ("moe_ms", "attn_ms", "dense_ms", "draft_ms", "lm_head_ms",
                    "router_ms", "loopmix_ms"):
            if baseline.get(key):
                ms = baseline["gpu_ms_per_round"] - .1*baseline[key]
                record(key, baseline[key], -.1*baseline[key],
                       dict(gpu_ms_per_round=ms, gpu_tok_s=1000*E_L/ms))
        return result


def fit_metal4_runtime_mape(observations, *, runtime, profile=None, overlay=None):
    """Score held-out rounds against a fixed overlay without fitting to the holdout.

    Each row supplies M and either ctx or payload_ms plus dispatches, barriers
    and segments. Missing clocks are excluded from their own means only.
    """
    if runtime == "auto":
        raise ValueError("three-clock evaluation requires a native runtime")
    sim = SelkieSim(profile or SYNTHETIC_M5U_PROFILE, runtime=runtime, metal4_overlay=overlay)
    clocks = {"hw": "hw_gpu_ms", "agx": "agx_gpu_ms", "wall": "wall_ms"}
    errors = {clock: [] for clock in clocks}
    for row in observations:
        args = dict(M=row["M"], domain=row.get("domain", "greedy"), E_L=row.get("E_L", 1.))
        if "payload_ms" in row:
            pred = sim.simulate_tape_round(row["payload_ms"], dispatches=row["dispatches"],
                                           barriers=row["barriers"], segments=row["segments"], **args)
        else:
            pred = sim.simulate_round(ctx=row["ctx"], **args)
        for clock, key in clocks.items():
            actual = row.get(key)
            if actual is None:
                continue
            if not isfinite(actual) or actual <= 0:
                raise ValueError(f"expected positive finite {key}")
            errors[clock].append(100*abs(pred[key+"_per_round"]/actual - 1))
    if not any(errors.values()):
        raise ValueError("no native timing observations")
    return {clock+"_mape_pct": sum(values)/len(values) if values else None
            for clock, values in errors.items()}


@dataclass(frozen=True, slots=True)
class GuardrailReport:
    checks: tuple[tuple[str, bool], ...]

    @property
    def passed(self):
        return all(passed for _, passed in self.checks)

    @property
    def failures(self):
        return tuple(key for key, passed in self.checks if not passed)


def check_guardrails(profile, **kwargs) -> GuardrailReport:
    return SelkieSim(profile).check_guardrails(**kwargs)
