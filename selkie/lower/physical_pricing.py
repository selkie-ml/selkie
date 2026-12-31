"""Physical work and materialization costs. Times are microseconds, rates decimal GB/s."""
from dataclasses import dataclass, replace
from math import ceil, fsum, isfinite, prod

from ..hw_knowledge import harmonic_cache_hit_rate
from ..ir import DTYPE_BYTES
from ..ops import OpKind


def _counts(*values, minimum=0):
    if any(type(x) is not int or x < minimum for x in values):
        raise ValueError("invalid physical extent")


@dataclass(frozen=True, slots=True)
class FusionWorkload:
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
class IOAccounting:
    fast_memory_bytes: int
    compulsory_read_bytes: int
    compulsory_write_bytes: int
    materialized_read_bytes: int
    materialized_write_bytes: int
    io_floor_bytes: int | None = None
    floor_model: str | None = None

    def __post_init__(self):
        _counts(self.fast_memory_bytes, self.compulsory_read_bytes, self.compulsory_write_bytes,
                self.materialized_read_bytes, self.materialized_write_bytes)
        if self.io_floor_bytes is not None:
            _counts(self.io_floor_bytes)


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
    # Replace the single-token bank reads with the same distinct-expert
    # upper bound as TPU lowering. Shared projections remain a single read.
    for size, experts, top_k in expert_banks:
        active = min(experts, rows * top_k)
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
    io = IOAccounting(profile.tg_mem_bytes, fp.dram_read_bytes, fp.dram_write_bytes,
                      fp.dram_read_bytes + partials, fp.dram_write_bytes + partials)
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
                       candidate_extra_us=0.):
    """Price normalized bodies plus each schedule's surviving materializations once."""
    def price(s):
        bodies = fsum(profile.body_us(fp) for fp in s.kernels)
        latency = (len(s.kernels) - 1) * profile.issue_us
        if s.intermediate_bytes:
            latency += profile.raw_barrier_us
        return bodies + latency + roundtrip_us(s.intermediate_bytes, profile, pressure_bytes=pressure_bytes)

    before, after = price(baseline), price(candidate) + candidate_extra_us
    return FusionCostDelta.compare(before, after, max(.5, noise_us))
