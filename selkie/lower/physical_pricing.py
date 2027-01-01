"""Physical work and materialization costs. Times are microseconds, rates decimal GB/s."""
from dataclasses import dataclass, replace
from math import ceil, fsum, isfinite, prod

from ..hw_knowledge import _ints, _numbers, _rates, harmonic_cache_hit_rate
from ..ir import DTYPE_BYTES
from ..ops import OpKind
from ..target import directional_memory_us
from .io_floor import (IOAccess, IOAccounting, _counts, account_io, compute_io_floor,
                       dram_cut_fast_memory_bytes, expected_active_experts)


@dataclass(frozen=True, slots=True)
class SplitCostOverlay:
    """Calibrated boundary costs, memory service and per-threadgroup K-loop latency."""
    barrier_drain_us: float
    sku_fingerprint: str = ""
    issue_us: float | None = None
    coherent_1tg_gbs: float | None = None
    cache_hit_override: float | None = None
    wave_eff_override: float | None = None
    two_stage: bool = True
    cache_regime: str = "auto"
    serial_k_us_per_4k: float = 0.0

    def __post_init__(self):
        for name in ("barrier_drain_us", "issue_us", "coherent_1tg_gbs",
                     "cache_hit_override", "wave_eff_override", "serial_k_us_per_4k"):
            value = getattr(self, name)
            if value is None and name not in ("barrier_drain_us", "serial_k_us_per_4k"):
                continue
            if (type(value) not in (int, float) or not isfinite(value) or value < 0
                    or (name in ("coherent_1tg_gbs", "wave_eff_override") and not value)
                    or (name.endswith("_override") and value > 1)):
                raise ValueError(f"invalid {name}")
        if (type(self.two_stage) is not bool or not isinstance(self.sku_fingerprint, str)
                or not isinstance(self.cache_regime, str) or not self.cache_regime):
            raise ValueError("invalid split overlay metadata")

    def validate_sku(self, expected_sku: str) -> None:
        if self.sku_fingerprint and expected_sku and self.sku_fingerprint != expected_sku:
            raise ValueError("split overlay SKU mismatch")


@dataclass(frozen=True, slots=True)
class SplitKCost:
    total_us: float
    body_us: float
    memory_us: float
    compute_us: float
    join_us: float
    barrier_us: float
    workspace_us: float
    reduction_us: float
    workspace_bytes: int
    eta_wave: float
    eta_mem: float
    memory_gbs: float
    waves: int
    serial_k_us: float = 0.0


def evaluate_split_k_cost(*, grid: int, cores: int, split_k: int, m: int, n: int,
                          weight_bytes: float, t_tile_us: float, dram_read_gbs: float,
                          replicated_input_bytes: float = 0., output_bytes: float = 0.,
                          working_set_bytes: int = 0, l2_bytes: int = 0, l2_gbs: float | None = None,
                          coherent_1tg_gbs: float | None = None, acc_bytes: int = 4,
                          alu_tops: float = 1., clock: float = 1., rho: float = 1.,
                          serial_drain_us: float = 0., issue_us: float = 0., join: str | None = None,
                          split_overlay: SplitCostOverlay | None = None, expected_sku: str = "",
                          k: int = 0, serial_k_us_per_4k: float = 0.0,
                          dram_write_gbs: float | None = None, l2_write_gbs: float | None = None,
                          rw_turnaround_us_per_gb: float | None = None
                          ) -> SplitKCost:
    """Price a split on an unsplit grid. t_tile_us is *per partition*, including padding.

    Working-set pressure applies to the body. Partial buffers have their own
    reuse distance. A coherent join only transfers the non-local partials.
    The serial loop bounds one threadgroup's latency over its share of the full K.
    """
    _ints(grid, cores, split_k, m, n, acc_bytes)
    _ints(k, minimum=0)
    _numbers(working_set_bytes, l2_bytes, weight_bytes, replicated_input_bytes, output_bytes,
             t_tile_us, issue_us, serial_k_us_per_4k)
    _numbers(rho, maximum=1.)
    # Some measured drains are signed residuals after subtracting issue time.
    _numbers(serial_drain_us, minimum=None)
    overlay = split_overlay
    hit_override = wave_override = None
    if overlay:
        overlay.validate_sku(expected_sku)
        hit_override, wave_override = overlay.cache_hit_override, overlay.wave_eff_override
        coherent_1tg_gbs = overlay.coherent_1tg_gbs or coherent_1tg_gbs
        serial_drain_us = overlay.barrier_drain_us
        if overlay.serial_k_us_per_4k > 0:
            serial_k_us_per_4k = overlay.serial_k_us_per_4k
        if overlay.issue_us is not None:
            issue_us = overlay.issue_us
    if join is None:
        join = "ltw_slab" if overlay and not overlay.two_stage else "two_stage"
    if join not in ("two_stage", "ltw_slab") and not (split_k == 1 and join == "none"):
        raise ValueError("invalid split join")
    if dram_write_gbs is None:
        dram_write_gbs = dram_read_gbs
    if l2_write_gbs is None:
        l2_write_gbs = l2_gbs if l2_gbs is not None else dram_write_gbs
    if l2_gbs is None:
        l2_gbs = dram_read_gbs
    _rates(dram_read_gbs, l2_gbs, dram_write_gbs, l2_write_gbs, alu_tops, clock)

    def bandwidth(size, *, write=False):
        cache = l2_write_gbs if write else l2_gbs
        dram = min(dram_write_gbs if write else dram_read_gbs, cache)
        hit = min(1., l2_bytes / size) if size else 0.
        if hit_override is not None:
            hit = hit_override
        return 1 / (hit / cache + (1 - hit) / dram)

    bw = bandwidth(working_set_bytes)
    groups = grid * split_k
    full, tail = divmod(groups, cores)
    waves = full + bool(tail)
    eta_wave = wave_override or groups / (cores * waves)
    if coherent_1tg_gbs is None:
        coherent_1tg_gbs = bw / cores
    _rates(coherent_1tg_gbs)
    saturation = min(cores, bw / coherent_1tg_gbs)
    eta_mem = wave_override or groups / (cores * full + (max(tail, saturation) if tail else 0.))
    if rw_turnaround_us_per_gb is not None:
        _numbers(rw_turnaround_us_per_gb)
    memory = directional_memory_us(weight_bytes + split_k * replicated_input_bytes, output_bytes,
                                   bw, bandwidth(working_set_bytes, write=True),
                                   rw_turnaround_us_per_gb, efficiency=eta_mem)
    compute = groups * t_tile_us / (cores * eta_wave)
    body = max(memory, compute) + (1 - rho) * min(memory, compute)
    serial_k_us = 0.0
    if k > 0 and serial_k_us_per_4k > 0:
        serial_k_us = (k / 4096.0) * (serial_k_us_per_4k / split_k)
        body = max(body, serial_k_us)
    partials = split_k * m * n * acc_bytes if split_k > 1 else 0
    barrier = serial_drain_us + issue_us if partials and join == "two_stage" else 0.
    if join == "two_stage":
        workspace = (partials / bandwidth(partials, write=True) + partials / bandwidth(partials)) / 1000
    else:
        workspace = (split_k - 1) / split_k * partials / (bandwidth(partials) * 1000)
    reduction = m * n * (split_k - 1) / (1e6 * alu_tops * clock)
    join_us = barrier + workspace + reduction
    return SplitKCost(body + join_us, body, memory, compute, join_us, barrier, workspace,
                      reduction, partials, eta_wave, eta_mem, bw, waves, serial_k_us)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ExpertRouting:
    """Routing metadata is independent of the positional launch dimensions."""
    expert_mode: str = "upper_bound"
    expert_counts: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FusionWorkload(_ExpertRouting):
    batch: int = 1
    active_m: int = 1
    capacity_m: int = 1
    context: int = 0
    streams: int = 1
    phase: str = "decode"
    external_pressure_bytes: int = 0

    def __post_init__(self):
        _counts(self.batch, self.active_m, self.capacity_m, self.streams, minimum=1)
        _counts(self.context, self.external_pressure_bytes)
        if self.expert_mode not in ("upper_bound", "static_balanced", "exact_routed"):
            raise ValueError("invalid expert_mode")
        if type(self.expert_counts) is not tuple:
            raise ValueError("expected an immutable routing histogram")
        _counts(*self.expert_counts)
        if not isinstance(self.phase, str) or not self.phase:
            raise ValueError("expected workload phase")

    @property
    def rows(self):
        return self.batch * self.active_m

    @property
    def capacity_rows(self):
        # An omitted capacity never under-reserves the actual launch.
        return self.batch * max(self.active_m, self.capacity_m)


@dataclass(frozen=True, slots=True)
class KernelFootprint:
    grid_tgs: int
    threads_per_tg: int
    tg_mem_bytes: int
    regs_per_thread: int
    dram_read_bytes: int
    dram_write_bytes: int
    l2_bytes: int
    flops: float
    use_matrix: bool
    serial_lanes: int = 0
    replicated_input_bytes: int = 0
    tmem_cols: int = 0
    name: str = ""
    math_dtype: str | None = None


@dataclass(frozen=True, slots=True)
class ScheduleFootprint:
    """Kernels exclude internal stores/reloads billed separately in intermediate_bytes."""
    op_ids: tuple[str, ...]
    tile_m: int
    tile_n: int
    tile_k: int
    split_k: int
    grid: tuple[int, int, int]
    issued_rows: int
    kernels: tuple[KernelFootprint, ...]
    intermediate_bytes: int
    peak_live_bytes: int
    kernel_class: str = "generic"
    io_accounting: IOAccounting | None = None

    def __post_init__(self):
        _counts(self.tile_m, self.tile_n, self.tile_k, self.split_k, *self.grid, minimum=1)
        _counts(self.issued_rows, self.intermediate_bytes, self.peak_live_bytes)
        if len(self.grid) != 3 or not self.kernels:
            raise ValueError("expected a 3D grid and physical kernels")
        for fp in self.kernels:
            _counts(fp.grid_tgs, fp.threads_per_tg, minimum=1)
            _counts(fp.tg_mem_bytes, fp.regs_per_thread, fp.dram_read_bytes, fp.dram_write_bytes,
                    fp.l2_bytes, fp.serial_lanes, fp.replicated_input_bytes, fp.tmem_cols)
            if not isfinite(fp.flops) or fp.flops < 0:
                raise ValueError("invalid issued work")


def pricing_cache_key(sig, profile, workload=None, schedule=None):
    """Bind already calibrated inputs. Overlay metadata is identity, never a multiplier."""
    if isinstance(schedule, dict):
        schedule = tuple(sorted(schedule.items()))
    return (sig, profile.sku, workload, schedule, getattr(profile, "overlay_v1", ()),
            getattr(profile, "physical_overlay_sha256", ""),
            getattr(profile, "physical_sku_fingerprint", ""), getattr(profile, "regime_params", ()))


def read_bandwidth_gbs(size, profile, *, pressure_bytes=0, rw=False):
    """Mix service times in log working-set size, including competing resident bytes."""
    _counts(size, pressure_bytes)
    full = profile.l2_bytes
    dram = profile.dram_rw_gbs if rw else profile.dram_read_gbs
    if not isfinite(dram) or dram <= 0:
        raise ValueError("expected positive DRAM bandwidth")
    if full <= 0:
        return dram
    fast = profile.l2_gbs
    if not isfinite(fast) or fast <= 0:
        raise ValueError("expected positive cache bandwidth")
    tail = getattr(profile, "l2_tail_bytes", 0) or 0
    if 0 < tail < full:
        raise ValueError("partial hit tail precedes full hit capacity")
    hit = harmonic_cache_hit_rate(size + pressure_bytes, full, tail if tail > full else 2 * full)
    if hit == 1:
        return fast
    # A slower cache cannot yield a speedup as the working set spills.
    dram = min(dram, fast)
    if hit == 0:
        return dram
    miss = 1 - hit
    mid = getattr(profile, "l2_tail_gbs", 0)
    if tail > full and mid and mid > 0:
        # Quadratic interpolation with ordered reciprocal rates is monotone,
        # and reaches DRAM continuously at the calibrated end of the tail.
        mid = min(fast, max(dram, mid))
        return 1 / (hit * hit / fast + 2 * hit * miss / mid + miss * miss / dram)
    return 1 / (hit / fast + miss / dram)


def roundtrip_us(size, profile, *, pressure_bytes=0):
    bw = read_bandwidth_gbs(size, profile, pressure_bytes=pressure_bytes, rw=True)
    return 2 * size / (1000 * bw)


def physical_footprint(region, workload, schedule, profile, *, input_row_bytes=0):
    """Use an emitted footprint as-is, or derive one from region and tile geometry.

    Input names alone have no sizes. Graph-aware callers supply external input
    bytes per row. The generic projection grid tiles M and N independently.
    """
    if isinstance(schedule, ScheduleFootprint):
        return schedule
    if isinstance(schedule, KernelFootprint):
        schedule = {"footprint": schedule}
    return kernel_schedule(region.ops, region.outputs, region.weight_cost, workload, profile,
                           input_row_bytes, pattern=region.pattern, schedule=schedule,
                           expert_banks=region.expert_banks,
                           explicit=dict(region.attrs).get("footprint"))


def kernel_schedule(ops, outputs, weight_cost, workload, profile, input_row_bytes, *,
                    pattern="", schedule=None, explicit=None, expert_banks=()):
    """Construct either a standalone operation or the fused schedule on its external ports."""
    rows = workload.rows if workload else 1
    linear = [o for o in ops if o.op is OpKind.Linear]
    columns = sum(sum(dict(o.attrs)["segments"]) for o in linear)
    # Gate and up columns must meet in the same tile to issue the SwiGLU.
    if workload and pattern == "dense_swiglu" and linear:
        columns = sum(dict(linear[0].attrs)["segments"])

    def option(name, default):
        if isinstance(schedule, dict):
            return schedule.get(name, default)
        return getattr(schedule, name, default)

    tn = option("tile_n", 128)
    tk = option("tile_k", 1)
    split = option("split_k", 1)
    _counts(tn, tk, split, minimum=1)
    threads = option("threads_per_tg", min(4 * profile.wave_size, profile.max_threads_per_group))
    _counts(threads, minimum=1)
    tiles_n = max(1, ceil(columns / tn))
    # Keep enough independent tiles to hide latency at quarter occupancy,
    # then increase projection reuse in powers of two up to a 64-row tile.
    groups = profile.n_cores * ceil(profile.max_threads_per_core / (4 * threads))
    reuse_rows = max(1, rows * tiles_n * split // groups) if linear else 1
    tm = option("tile_m", min(64, 1 << (reuse_rows.bit_length() - 1)))
    _counts(tm, minimum=1)
    grid = (tiles_n, ceil(rows / tm), split)
    issued = grid[1] * tm
    scratch = reuse = 0
    for i, op in enumerate(ops):
        if op.op is OpKind.RMSNorm:
            width = op.outputs[0].shape[-1]
            scratch = max(scratch, 4 * (ceil(threads / profile.wave_size) + (width if i else 0)))
            if linear:
                reuse = rows * (grid[0] - 1) * width * DTYPE_BYTES[op.outputs[0].dtype]
    output = sum(prod(t.shape[2:]) * DTYPE_BYTES[t.dtype] for t in outputs)
    weights, weight_flops = weight_cost
    # Replace only the routed reads. Shared projections remain a single read.
    for size, experts, top_k in expert_banks:
        active = min(experts, rows * top_k)
        if workload and workload.expert_mode == "static_balanced":
            active = expected_active_experts(rows, experts, top_k)
        elif workload and workload.expert_mode == "exact_routed":
            counts = workload.expert_counts
            if len(counts) != experts or sum(counts) != rows * top_k or any(c > rows for c in counts):
                raise ValueError("invalid expert routing histogram")
            active = sum(c > 0 for c in counts)
        weights += ceil(size * active / experts) - ceil(size * top_k / experts)
    vector = 4 * sum(prod(t.shape[2:]) for o in ops for t in o.outputs)
    fp = option("footprint", explicit)
    if fp is None:
        registers = (32 if linear else 16) if profile.wave_size > 1 else 0
        fp = KernelFootprint(
            prod(grid), threads, option("tg_mem_bytes", scratch), option("regs_per_thread", registers),
            weights + rows * input_row_bytes, rows * output, reuse, issued * (weight_flops + vector),
            bool(linear), tmem_cols=option("tmem_cols", min(columns, tn) if profile.tmem_cols else 0),
            name=ops[0].op_id, math_dtype=linear[0].outputs[0].dtype if linear else "bf16")
    elif fp.grid_tgs != prod(grid):
        # The emitted group count is authoritative even if its 3D factorization is unknown.
        grid = (fp.grid_tgs, 1, 1)
    # FP32 partition results are produced and consumed once per split.
    partial_row = 4 * columns * split if split > 1 else 0
    partials = rows * partial_row
    kernels = (fp,)
    if partials:
        kernels = (replace(fp, dram_write_bytes=0),
                   KernelFootprint(grid[0] * grid[1], threads, 0, 0, 0, fp.dram_write_bytes, 0,
                                   rows * columns * (split - 1), False, name="split_k_reduce"))
    fast_mem = dram_cut_fast_memory_bytes(profile, tier="dram")
    ports = (IOAccess("external_read", 0, 0, fp.dram_read_bytes, "read"),
             IOAccess("external_write", 0, 0, fp.dram_write_bytes, "write"))
    floor = compute_io_floor(ports, fast_memory_bytes=fast_mem, tier="dram",
                             floor_model="compulsory:v1", certified=False)
    io = account_io(floor, fast_memory_bytes=fast_mem,
                    materialized_read_bytes=fp.dram_read_bytes + partials,
                    materialized_write_bytes=fp.dram_write_bytes + partials, comparable=True)
    peak = (workload.capacity_rows if workload else 1) * (partial_row + output)
    return ScheduleFootprint(tuple(o.op_id for o in ops), tm, tn, tk, split, grid, issued,
                             kernels, partials, peak, option("kernel_class", "generic"), io)


@dataclass(frozen=True, slots=True)
class FusionCostDelta:
    baseline_us: float
    fused_us: float
    delta_us: float
    saving_us: float
    threshold_us: float
    accepted: bool

    @classmethod
    def compare(cls, before, after, threshold):
        if not all(isfinite(t) and t >= 0 for t in (before, after, threshold)):
            raise ValueError("infeasible realization or invalid price")
        saving = before - after
        return cls(before, after, -saving, saving, threshold, saving > threshold)


def price_realizations(baseline, candidate, profile, *, noise_us=0., pressure_bytes=0,
                       candidate_extra_us=0., split_overlay: SplitCostOverlay | None = None):
    """Price normalized bodies plus each schedule's surviving materializations once."""
    if split_overlay:
        split_overlay.validate_sku(profile.sku)

    def price(s):
        bodies = fsum(profile.body_us(fp) for fp in s.kernels)
        issue = profile.issue_us
        if s.intermediate_bytes and split_overlay and split_overlay.issue_us is not None:
            issue = split_overlay.issue_us
        latency = (len(s.kernels) - 1) * issue
        if s.intermediate_bytes:
            latency += split_overlay.barrier_drain_us if split_overlay else profile.raw_barrier_us
        return bodies + latency + roundtrip_us(s.intermediate_bytes, profile, pressure_bytes=pressure_bytes)

    before, after = price(baseline), price(candidate) + candidate_extra_us
    return FusionCostDelta.compare(before, after, max(.5, noise_us))
