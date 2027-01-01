"""Offline counter attribution. Times are microseconds and rates are decimal GB/s."""
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import InitVar, asdict, dataclass, field, fields, replace
from functools import lru_cache
import json
from math import fsum, isclose, isfinite
from statistics import fmean, median, quantiles
from typing import Any, Literal

from .hw_knowledge import HardwareKnowledge
from .hw_catalog import exact_dram_ceiling
from .sim import MultiStreamSpec, SelkieSim
from .target import CalibrationCoeffs, CounterSample, CusumDriftState, SkuFingerprint, TargetProfile
from .train_sim import (RAW_COLLECTIVE_SCOPES, TRAINING_OP_FAMILIES, TrainingConfig,
                        _resolve_training_betas, canonical_training_family,
                        simulate_training, training_comm_components_ms)


GIB_TO_GB = 1.073741824
CAPTURE_MODES = ("in_situ_whole_graph", "cold_flushed_micro", "hot_isolated_invalid")
GRANULARITIES = ("dispatch", "family", "whole_graph")
CaptureMode = Literal["in_situ_whole_graph", "cold_flushed_micro", "hot_isolated_invalid"]
CounterGranularity = Literal["dispatch", "family", "whole_graph"]


def _number(name, value, lo=0., hi=None):
    if (type(value) not in (int, float) or not isfinite(value)
            or (lo is not None and value < lo) or (hi is not None and value > hi)):
        raise ValueError(f"invalid {name}")


def _name(value):
    if type(value) is not str or not value.strip():
        raise ValueError("expected a nonempty name")


def _json_dict(record):
    return json.loads(json.dumps(asdict(record), allow_nan=False))


def _tuples(value):
    return tuple(map(_tuples, value)) if isinstance(value, (list, tuple)) else value


@dataclass(frozen=True, slots=True)
class KernelCounterRecord:
    """One capture at one scope. Missing hardware measurements remain None."""
    op_name: str
    kernel_family: str
    capture_mode: CaptureMode
    gpu_us: float
    granularity: CounterGranularity = "family"
    vendor: str = "generic"
    op_ids: tuple[str, ...] = ()
    dispatch_count: int = 1
    grid: tuple[int, int, int] = (1, 1, 1)
    threads: tuple[int, int, int] = (1, 1, 1)
    perturbation_pct: float | None = None
    sample_count: int = 1
    flush_bytes: int = 0
    per_iter_flush: bool = False
    working_set_bytes: int = 0
    graph_working_set_bytes: int = 0
    compulsory_read_bytes: int = 0
    compulsory_write_bytes: int = 0
    expected_ops: int = 0
    partials_bytes: int | None = None
    empty_tg_fraction: float | None = None
    has_loop_carried_accum: bool = False
    dram_read_gbs: float | None = None
    dram_write_gbs: float | None = None
    dram_bw_gbs: float | None = None
    cache_bw_gbs: float | None = None
    cache_hit_pct: float | None = None
    cache_limiter_pct: float | None = None
    launch_limiter_pct: float | None = None
    occupancy_pct: float | None = None
    target_occupancy_pct: float | None = None
    stack_spill_gbs: float | None = None
    reg_spill_gbs: float | None = None
    combined_spill_gbs: float | None = None
    alu_f32_pct: float | None = None
    alu_f16_pct: float | None = None
    tensor_unit_pct: float | None = None
    mmu_limiter_pct: float | None = None
    mem_stall_pct: float | None = None
    l1_hit_pct: float | None = None
    scratchpad_bw_gbs: float | None = None
    extra_vendor_metrics: tuple[tuple[str, float | bool | str], ...] = ()
    # Both endpoints are relative to the start of the same graph capture.
    start_us: float | None = None
    end_us: float | None = None
    vmem_spill_gbs: float | None = None
    copy_overhead_pct: float | None = None
    bytes_accessed: int | None = None
    raw_bytes_accessed: int | None = None
    model_flops: int | None = None
    bound_by: str | None = None
    smem_bank_conflict_pct: float | None = None
    registers_per_thread: int | None = None
    stall_mio_throttle_pct: float | None = None
    stall_wait_pct: float | None = None
    stall_barrier_pct: float | None = None
    stall_short_scoreboard_pct: float | None = None
    ipc: float | None = None
    cycles: int | None = None
    instructions: int | None = None
    sme_streaming_pct: float | None = None
    l1d_miss_rate_pct: float | None = None
    delivery_bottleneck_pct: float | None = None
    processing_bottleneck_pct: float | None = None
    discarded_pct: float | None = None
    perf_core_spill_pct: float | None = None
    hw_exec_us: float | None = None
    host_enqueue_us: float | None = None
    ane_sram_spill: bool | None = None
    capture_source: str | None = None
    local_bytes: int | None = None
    scratch_bytes: int | None = None
    static_smem_bytes: int | None = None
    dispatch_mode: Literal["graphed", "direct", "device"] | None = None
    capture_backend: str | None = None
    executable_digest: str | None = None

    def __post_init__(self):
        if type(self.op_ids) is not tuple or type(self.extra_vendor_metrics) is not tuple:
            raise ValueError("expected immutable op IDs and vendor metrics")
        for value in (self.op_name, self.kernel_family, self.vendor, *self.op_ids):
            _name(value)
        if self.capture_source is not None:
            _name(self.capture_source)
        if self.capture_backend is not None:
            _canonical_backend(self.capture_backend)
        if self.executable_digest is not None:
            from .learn_math import check_digest
            check_digest(self.executable_digest)
        if self.dispatch_mode not in (None, "direct", "graphed", "device"):
            raise ValueError("unknown dispatch mode")
        if (type(self.capture_mode) is not str or self.capture_mode not in CAPTURE_MODES
                or type(self.granularity) is not str or self.granularity not in GRANULARITIES):
            raise ValueError("invalid capture_mode or granularity")
        _number("gpu_us", self.gpu_us)
        if self.gpu_us <= 0:
            raise ValueError("gpu_us must be positive")
        if self.start_us is not None or self.end_us is not None:
            _number("start_us", self.start_us)
            _number("end_us", self.end_us)
            if self.end_us <= self.start_us or not isclose(
                    self.end_us - self.start_us, self.gpu_us, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("expected a positive interval matching gpu_us")
        for shape in (self.grid, self.threads):
            if type(shape) is not tuple or len(shape) != 3:
                raise ValueError("expected grid and threads triples")
        if any(type(n) is not int or n < 1 for n in
               (*self.grid, *self.threads, self.dispatch_count, self.sample_count)):
            raise ValueError("expected positive counts and dimensions")
        if any(type(n) is not int or n < 0 for n in (
                self.flush_bytes, self.working_set_bytes, self.graph_working_set_bytes,
                self.compulsory_read_bytes, self.compulsory_write_bytes, self.expected_ops)):
            raise ValueError("expected nonnegative work and byte counts")
        if self.partials_bytes is not None and (type(self.partials_bytes) is not int or self.partials_bytes < 0):
            raise ValueError("expected a nonnegative partials_bytes count")
        if type(self.per_iter_flush) is not bool or type(self.has_loop_carried_accum) is not bool:
            raise ValueError("expected boolean flags")
        if self.empty_tg_fraction is not None:
            _number("empty_tg_fraction", self.empty_tg_fraction, hi=1)
        if self.perturbation_pct is not None:
            _number("perturbation_pct", self.perturbation_pct, lo=None)
        for name in _PMC_NAMES:
            value = getattr(self, name)
            if value is not None:
                _number(name, value, hi=100 if name.endswith("_pct") else None)
        for name in _COUNT_FIELDS:
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"expected nonnegative integer {name}")
        for name in ("ipc", "hw_exec_us", "host_enqueue_us"):
            if (value := getattr(self, name)) is not None:
                _number(name, value)
        if self.bound_by is not None:
            _validate_bound(self.bound_by)
        if self.ane_sram_spill is not None and type(self.ane_sram_spill) is not bool:
            raise ValueError("expected boolean ane_sram_spill")
        seen = set()
        for pair in self.extra_vendor_metrics:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("expected vendor metric pairs")
            key, value = pair
            _name(key)
            folded = key.casefold()
            if folded in seen:
                raise ValueError("duplicate vendor metric")
            seen.add(folded)
            name = _VENDOR_NAMES.get(folded, "")
            if not name and self.capture_source == "ncu" and type(value) in (str, bool):
                continue
            if name == "bound_by":
                _validate_bound(value)
            elif name == "ane_sram_spill":
                if type(value) is not bool:
                    raise ValueError("expected boolean ane_sram_spill")
            elif name in _COUNT_FIELDS:
                if type(value) is not int or value < 0:
                    raise ValueError(f"expected nonnegative integer {key}")
            elif name.endswith("_pct"):
                _number(key, value, hi=100.)
            elif name.endswith("_gbs") or name in ("ipc", "hw_exec_us", "host_enqueue_us",
                                                    "smem_bank_conflicts"):
                _number(key, value)
            else:
                _number(key, value, lo=None)

    @property
    def dram_rw_gbs(self) -> float | None:
        if self.dram_read_gbs is not None and self.dram_write_gbs is not None:
            return self.dram_read_gbs + self.dram_write_gbs
        if self.dram_bw_gbs is not None:
            return self.dram_bw_gbs
        if self.dram_read_gbs is None and self.dram_write_gbs is None:
            return None
        return (self.dram_read_gbs or 0.) + (self.dram_write_gbs or 0.)

    @property
    def total_spill_gbs(self) -> float | None:
        spills = (self.stack_spill_gbs, self.reg_spill_gbs, self.vmem_spill_gbs)
        if all(v is None for v in spills):
            return self.combined_spill_gbs
        return sum(v for v in spills if v is not None)

    def to_dict(self) -> dict:
        return _json_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "KernelCounterRecord":
        if not isinstance(data, dict):
            raise ValueError("expected a counter record")
        # Older NCU exports retained categorical metrics but omitted the source.
        if data.get("vendor") == "nvidia" and "capture_source" not in data and any(
                isinstance(pair, (list, tuple)) and len(pair) == 2 and type(pair[1]) in (str, bool)
                for pair in data.get("extra_vendor_metrics", ())):
            data = dict(data, capture_source="ncu")
        return cls(**{key: _tuples(v) for key, v in data.items()})


_PMC_NAMES = tuple(f.name for f in fields(KernelCounterRecord)
                   if f.name.endswith(("_pct", "_gbs")) and f.name != "perturbation_pct")


def _validate_bound(value):
    if type(value) is not str or value not in ("hbm", "compute", "vmem", "dma"):
        raise ValueError("bound_by must be hbm, compute, vmem or dma")


_COUNTER_FIELDS = frozenset(f.name for f in fields(KernelCounterRecord))
_STATIC_FIELDS = frozenset(("local_bytes", "scratch_bytes", "static_smem_bytes", "registers_per_thread"))
_COUNT_FIELDS = ("bytes_accessed", "raw_bytes_accessed", "model_flops", "cycles", "instructions", *_STATIC_FIELDS)


def resolve_counter_metric(record: KernelCounterRecord, name: str,
                           *aliases: str) -> float | int | bool | str | None:
    """Prefer normalized fields, including explicit zero, then vendor names in order."""
    if name in _COUNTER_FIELDS and (value := getattr(record, name)) is not None:
        return value
    if record.extra_vendor_metrics:
        raw = {key.casefold(): value for key, value in record.extra_vendor_metrics}
        candidates = (*aliases, *_ALIASES.get(name, ()), name)
        for key in dict.fromkeys(candidate.casefold() for candidate in candidates):
            if (value := raw.get(key)) is not None:
                return value
    return None


_ALIASES = {
    "hw_exec_us": ("ane.hw_exec_us",),
    "host_enqueue_us": ("ane.host_enqueue_us",),
    "occupancy_pct": ("sm__warps_active.avg.pct_of_peak_sustained_active",),
    "registers_per_thread": ("launch__registers_per_thread", "VGPR_Count"),
    "scratch_bytes": ("SCRATCH_SIZE",),
    "copy_overhead_pct": ("hlo_copy_overhead_pct", "copy_pct"),
    "mem_stall_pct": ("dma_stall_pct",),
    **{f"stall_{kind}_pct": (f"smsp__warp_issue_stalled_{kind}_per_warp_active.pct",)
       for kind in ("mio_throttle", "wait", "barrier", "short_scoreboard")},
}


_BANK_COUNTERS = {
    "total": ("smem_bank_conflicts", "smem_bank_conflict_count"),
    "ld": ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",),
    "st": ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",),
}
_VENDOR_NAMES = {
    **{name.casefold(): name for name in (*_COUNTER_FIELDS, "sme_streaming_deficit_pct")},
    **{alias.casefold(): name for name, aliases in _ALIASES.items() for alias in aliases},
    **{key.casefold(): "smem_bank_conflicts" for keys in _BANK_COUNTERS.values() for key in keys},
}


_BACKEND_VENDORS = {
    "metal4": "apple", "cuda_cute": "nvidia", "rocm_hip": "amd",
    "tpu_pallas": "google", "cpu_sme": "generic_cpu", "host_cpu": "generic_cpu", "apple_ane": "apple",
}
_BACKEND_ALIASES = {
    "metal": "metal4", "cuda": "cuda_cute", "rocm": "rocm_hip",
    "tpu": "tpu_pallas", "cpu": "cpu_sme", "ane": "apple_ane",
}
_NS_COUNTERS = {
    "ane.hw_exec_ns": "hw_exec_us", "ane.host_enqueue_ns": "host_enqueue_us",
    "hw_exec_ns": "hw_exec_us", "host_enqueue_ns": "host_enqueue_us",
}


def _canonical_backend(backend):
    _name(backend)
    key = backend.strip().casefold()
    key = _BACKEND_ALIASES.get(key, key)
    if key not in _BACKEND_VENDORS:
        raise ValueError(f"unknown counter backend {backend!r}")
    return key


def _cpu_vendor(arch, target, platform, *, default="generic_cpu"):
    if arch is None and target is None and platform is None:
        return default
    text = " ".join(str(v).casefold() for v in (arch, target, platform) if v is not None)
    for vendor, tokens in (("apple", ("apple", "darwin", "macos")), ("intel", ("intel", "xeon")),
                           ("amd", ("amd", "epyc", "ryzen")), ("arm", ("arm", "aarch64", "grace"))):
        if any(token in text for token in tokens):
            return vendor
    return "generic_cpu"


def normalize_record(backend: str, *, arch=None, target=None, platform=None, **fields) -> KernelCounterRecord:
    """Validate a capture at ingestion. Raw provenance never fills missing measurements."""
    backend = _canonical_backend(backend)
    if backend in ("cpu_sme", "host_cpu"):
        default = "apple" if backend == "cpu_sme" else "generic_cpu"
        fields.setdefault("vendor", _cpu_vendor(arch, target, platform, default=default))
        fields["capture_backend"] = backend
    for name in ("SCRATCH_SIZE", "Scratch_Size"):
        if name in fields:
            value = fields.pop(name)
            if fields.setdefault("scratch_bytes", value) != value:
                raise ValueError("conflicting scratch size")
    fields.setdefault("vendor", _BACKEND_VENDORS[backend])
    record = KernelCounterRecord(**fields)
    seen = {}
    for key, value in record.extra_vendor_metrics:
        folded = key.casefold()
        name = _VENDOR_NAMES.get(folded)
        if folded in _NS_COUNTERS:
            _number(key, value)
            name = _NS_COUNTERS[folded]
            value /= 1000.
        if name not in _COUNTER_FIELDS:
            continue
        typed = getattr(record, name)
        if (typed is not None and typed != value) or seen.setdefault(name, value) != value:
            raise ValueError(f"conflicting counter values for {name} and {key}")
    if "scratch_bytes" in seen:
        record = replace(record, scratch_bytes=seen["scratch_bytes"])
    return record


_MEMORY_METRICS = frozenset((
    "dram_read_gbs", "dram_write_gbs", "cache_hit_pct", "tensor_unit_pct",
))
_PIPE_METRICS = _MEMORY_METRICS | {
    "occupancy_pct", "target_occupancy_pct", "cache_limiter_pct", "alu_f32_pct",
    "mem_stall_pct", "scratchpad_bw_gbs", "l1_hit_pct",
}
_SUPPORTED_METRICS = {
    "metal4": _PIPE_METRICS | {
        "dram_bw_gbs", "cache_bw_gbs", "launch_limiter_pct", "stack_spill_gbs",
        "reg_spill_gbs", "alu_f16_pct", "mmu_limiter_pct",
    },
    "cuda_cute": _PIPE_METRICS | {
        "cache_bw_gbs", "combined_spill_gbs", "alu_f16_pct", "registers_per_thread",
        "smem_bank_conflict_pct", "stall_mio_throttle_pct", "stall_wait_pct",
        "stall_barrier_pct", "stall_short_scoreboard_pct",
    },
    "rocm_hip": _PIPE_METRICS | {
        "reg_spill_gbs", "stack_spill_gbs", "combined_spill_gbs",
        "cycles", "registers_per_thread", "bytes_accessed", "smem_bank_conflict_pct",
    },
    "tpu_pallas": _PIPE_METRICS | {
        "dram_bw_gbs", "vmem_spill_gbs", "copy_overhead_pct", "bytes_accessed",
        "raw_bytes_accessed", "model_flops", "bound_by", "launch_limiter_pct", "mmu_limiter_pct",
    },
    "cpu_sme": frozenset((
        "ipc", "cycles", "instructions", "sme_streaming_pct", "l1d_miss_rate_pct",
        "delivery_bottleneck_pct", "processing_bottleneck_pct", "discarded_pct", "perf_core_spill_pct",
    )),
    "apple_ane": frozenset(("hw_exec_us", "host_enqueue_us", "ane_sram_spill")),
}
_SUPPORTED_METRICS["host_cpu"] = _SUPPORTED_METRICS["cpu_sme"]
_METRIC_NAMES = frozenset().union(*_SUPPORTED_METRICS.values())


def counter_availability(record: KernelCounterRecord, backend: str | None = None, *,
                         peak_bw_gbs: float | None = None) -> dict[str, Any]:
    """Report optional typed counters separately from backend capabilities.

    Supply the backend for ambiguous Apple captures. Without distinctive typed
    measurements Apple defaults to Metal. The required duration is metadata.
    """
    observed = frozenset(name for name in _METRIC_NAMES if getattr(record, name) is not None)
    if backend is not None or record.capture_backend is not None:
        backend = _canonical_backend(backend or record.capture_backend)
    elif observed & _SUPPORTED_METRICS["apple_ane"]:
        backend = "apple_ane"
    elif record.vendor.casefold() == "apple" and observed & _SUPPORTED_METRICS["cpu_sme"]:
        backend = "cpu_sme"
    else:
        backend = next((key for key, vendor in _BACKEND_VENDORS.items()
                        if vendor == record.vendor.casefold()), None)
    supported = _SUPPORTED_METRICS.get(backend, _METRIC_NAMES)
    if peak_bw_gbs is not None:
        _number("peak_bw_gbs", peak_bw_gbs)
        if peak_bw_gbs == 0:
            raise ValueError("peak_bw_gbs must be positive")

    host, device = record.host_enqueue_us, record.hw_exec_us
    pipes = (record.alu_f32_pct, record.alu_f16_pct, record.tensor_unit_pct)
    dram, spill = record.dram_rw_gbs, record.total_spill_gbs
    spill_pressure = None
    if spill is not None and peak_bw_gbs is not None:
        spill_pressure = min(1., spill / peak_bw_gbs)
    elif record.ane_sram_spill is not None:
        spill_pressure = float(record.ane_sram_spill)
    miss = record.l1d_miss_rate_pct
    if miss is None:
        hit = record.l1_hit_pct if record.l1_hit_pct is not None else record.cache_hit_pct
        if hit is not None:
            miss = 100. - hit
    occ, goal = record.occupancy_pct, record.target_occupancy_pct or 100.
    pressures = {
        "launch_tax_ratio": host / device if host is not None and device else None,
        "compute_pipe_util": max((v / 100. for v in pipes if v is not None), default=None),
        "bw_util": min(1., dram / peak_bw_gbs) if dram is not None and peak_bw_gbs else None,
        "spill_pressure": spill_pressure,
        "locality_miss_pressure": miss / 100. if miss is not None else None,
        "occupancy_deficit": max(0., (goal - occ) / goal) if occ is not None else None,
    }
    static = frozenset(n for n in _STATIC_FIELDS if getattr(record, n) is not None)
    return dict(backend=backend, supported=supported, observed=observed,
                static_resources=static, pmu_observed=observed - _STATIC_FIELDS,
                missing=supported - observed, normalized_pressures=pressures)


def _bank_counts(r):
    total = resolve_counter_metric(r, *_BANK_COUNTERS["total"])
    if total is not None:
        return {"total": total}
    return {op: value for op in ("ld", "st")
            if (value := resolve_counter_metric(r, *_BANK_COUNTERS[op])) is not None}


def _smem_bank_conflict_components(r):
    """Identify the counters actually used for the conflict measurement."""
    return frozenset(_bank_counts(r))


def _platform_metric(r, name):
    """Derived targets decrease when a rewrite improves the underlying counter."""
    if name == "smem_bank_conflicts":
        counts = _bank_counts(r)
        return sum(counts.values()) if counts else None
    if name == "ane_enqueue_ratio":
        host = resolve_counter_metric(r, "host_enqueue_us")
        device = resolve_counter_metric(r, "hw_exec_us")
        if host is not None and device is not None and min(host, device) >= 0 and host + device:
            return 100 * host / (host + device)
        return None
    if name == "sme_streaming_deficit_pct":
        streaming = resolve_counter_metric(r, "sme_streaming_pct")
        return 100 - streaming if streaming is not None and 0 < streaming <= 100 else None
    return resolve_counter_metric(r, name)


def _platform_thresholds(hw):
    """Ordered alternatives for each rule, in counter units."""
    peak = hw.memory.main_level().rw_gbs
    return {
        "vmem_spill": (("vmem_spill_gbs", max(10., .05 * peak), max(2., .01 * peak)),),
        "copy_overhead": (("copy_overhead_pct", 15., 5.),),
        "dma_stall": (("mem_stall_pct", 25., 5.), ("bound_by", None, 0.)),
        "smem_bank_conflict": (("smem_bank_conflict_pct", 10., 5.),
                               ("smem_bank_conflicts", 10_000, 1000)),
        "cuda_reg_pressure": (("registers_per_thread", 128, 8),),
        "cuda_stall": (("stall_mio_throttle_pct", 15., 5.), ("stall_wait_pct", 25., 5.),
                       ("stall_barrier_pct", 20., 5.), ("stall_short_scoreboard_pct", 25., 5.)),
        "cpu_sme_streaming": (("sme_streaming_deficit_pct", 50., 5.),
                              ("delivery_bottleneck_pct", 25., 5.), ("discarded_pct", 15., 5.)),
        "cpu_l1d_miss": (("l1d_miss_rate_pct", 10., 5.),),
        "cpu_perf_core_spill": (("perf_core_spill_pct", 10., 5.),),
        "ane_dispatch_bound": (("ane_enqueue_ratio", 25., 5.),),
        "ane_sram_spill": (("ane_sram_spill", 1., 1.),),
    }


def _platform_triggers(r, hw):
    """Yield all measured causes so verification can distinguish alternate triggers."""
    for flag, alternatives in _platform_thresholds(hw).items():
        for target, floor, band in alternatives:
            value = _platform_metric(r, target)
            if value is None:
                continue
            if target == "bound_by":
                triggered = value == "dma"
            elif target == "ane_sram_spill":
                triggered = value is True
            elif target == "sme_streaming_deficit_pct":
                triggered = value > floor
            else:
                triggered = value >= floor
                if target == "vmem_spill_gbs":
                    dram = r.dram_rw_gbs
                    triggered |= value >= 5 and dram is not None and value > .10 * dram
                elif target == "mem_stall_pct":
                    # A trace from a different device cannot establish TPU DMA pressure.
                    triggered &= not ((hw.schedule_arch or "").startswith("v") and
                                      r.vendor.casefold() in ("amd", "nvidia", "apple"))
                elif target == "registers_per_thread" and triggered:
                    if (r.vendor.casefold() not in ("nvidia", "generic", "cuda", "cuda_cute")
                            or (hw.schedule_arch or "").startswith(("gfx", "cdna"))):
                        continue
                    occ = _platform_metric(r, "occupancy_pct")
                    triggered = occ is None or occ < 35 or is_occ_collapse(r, hw)
            if triggered:
                yield flag, target, floor, band


def _capture_coverage(records: tuple[KernelCounterRecord, ...]) -> tuple[float, bool]:
    """Return covered microseconds and whether timestamps demonstrate overlap."""
    intervals = sorted((r.start_us, r.end_us) for r in records if r.start_us is not None)
    if not intervals:
        return fsum(r.gpu_us for r in records), False
    if len(intervals) != len(records):
        raise ValueError("cannot mix timed and untimed records in a capture")
    spans = []
    overlap = False
    right = 0.
    for start, end in intervals:
        overlap |= start < right
        if end > right:
            spans.append(end - max(start, right))
            right = end
    return fsum(spans), overlap


def extract_hw_knowledge(hw_or_profile: TargetProfile | HardwareKnowledge) -> HardwareKnowledge:
    if isinstance(hw_or_profile, TargetProfile):
        return hw_or_profile.knowledge
    if isinstance(hw_or_profile, HardwareKnowledge):
        return hw_or_profile
    raise TypeError("expected TargetProfile or HardwareKnowledge")


@dataclass(frozen=True, slots=True)
class MirageCheckResult:
    is_mirage: bool
    reasons: tuple[str, ...]
    expected_cold_hit_pct: float | None
    observed_hit_pct: float | None


@lru_cache(128)
def counter_dram_ceiling(sku, partition):
    """Shared directional bandwidth limits for counter validation and calibration."""
    return exact_dram_ceiling(sku, partition)


def detect_hot_cache_mirage(
    record: KernelCounterRecord, hw_or_profile: TargetProfile | HardwareKnowledge, *,
    full_graph_working_set_bytes: int | None = None, max_perturbation_pct: float = 2.0,
    spec_ceiling: float | None = None, ceilings=None,
) -> MirageCheckResult:
    """Check provenance, timing disturbance and observable violations of cold traffic."""
    _number("max_perturbation_pct", max_perturbation_pct)
    if full_graph_working_set_bytes is not None and (
            type(full_graph_working_set_bytes) is not int or full_graph_working_set_bytes < 0):
        raise ValueError("invalid full_graph_working_set_bytes")
    memory = extract_hw_knowledge(hw_or_profile).memory
    cache = memory.outer_cache()
    capacity = cache.full_hit_bytes if cache else 0
    reasons = []
    if record.capture_mode == "hot_isolated_invalid":
        reasons.append("hot_isolated_invalid capture")
    if record.capture_mode == "cold_flushed_micro" and capacity:
        if not record.per_iter_flush:
            reasons.append("missing per_iter_flush")
        if record.flush_bytes < 2 * capacity:
            reasons.append("flush_bytes below twice the cache capacity")
    if record.perturbation_pct is not None and abs(record.perturbation_pct) > max_perturbation_pct:
        reasons.append("timing perturbation exceeds limit")
    if record.graph_working_set_bytes > 0 and record.working_set_bytes > record.graph_working_set_bytes:
        reasons.append("working_set_bytes exceeds graph_working_set_bytes")

    compulsory = record.compulsory_read_bytes + record.compulsory_write_bytes
    ws = max(full_graph_working_set_bytes or 0, record.graph_working_set_bytes, record.working_set_bytes)
    hit = record.cache_hit_pct
    expected = None
    isolated = record.capture_mode != "in_situ_whole_graph"
    if capacity and hit is not None and ws > 2 * capacity:
        expected = min(100., 100. * capacity / ws)
        # In-graph scratch can stay hot even when the enclosing graph streams.
        limit = 50. if record.capture_mode == "cold_flushed_micro" else max(50., expected + 25.)
        dram = record.dram_rw_gbs
        dram_bytes = dram * 1000. * record.gpu_us if dram is not None else 0.
        peak_bw = memory.main_level().rw_gbs
        # Whole-graph multi-row captures (e.g. ragged64) can legitimately hit >50% in SLC
        # across rows/experts while still streaming >=1x the full graph working set from DRAM.
        whole_graph_slc_reuse = (
            not isolated
            and record.granularity == "whole_graph"
            and dram is not None
            and dram >= 0.15 * peak_bw
            and dram_bytes >= max(ws, compulsory)
            and hit <= 75.0
        )
        if hit > limit and (isolated or (record.working_set_bytes > 2 * capacity and not whole_graph_slc_reuse)):
            reasons.append("cache_hit_pct exceeds cold working set limit")
    if spec_ceiling is not None:
        _number("spec_ceiling", spec_ceiling)
    if isolated and hit is None and compulsory > 2 * capacity:
        read = write = spec_ceiling
        if ceilings is not None:
            read, write = ceilings.dram_read_gbs, ceilings.dram_write_gbs
        elif spec_ceiling is None and isinstance(hw_or_profile, TargetProfile):
            key = hw_or_profile.key
            read, write, _ = counter_dram_ceiling(key.sku, key.partition)
        if read and write:
            service = record.compulsory_read_bytes / read + record.compulsory_write_bytes / write
            if service > 1.03 * 1000 * record.gpu_us * (1.0 + 1e-12):
                reasons.append("effective bandwidth exceeds 103% of verified DRAM ceiling")
    return MirageCheckResult(bool(reasons), tuple(reasons), expected, hit)


_MINT = object()


@dataclass(frozen=True, slots=True)
class ValidatedCounterRecord:
    record: KernelCounterRecord
    mirage_check: MirageCheckResult
    _validated_token: int = field(default=0, repr=False, compare=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token):
        if _token is not _MINT:
            raise PermissionError("use validate_counter_record to validate a capture")
        if (self.mirage_check.is_mirage or self.record.capture_mode == "hot_isolated_invalid"
                or (self.record.perturbation_pct is not None and abs(self.record.perturbation_pct) > 2.)):
            raise ValueError("invalid calibration capture")
        # Consume the constructor token so dataclasses.replace cannot replay it.
        object.__setattr__(self, "_validated_token", id(self))


def validate_counter_records(
    records: Iterable[KernelCounterRecord], hw_or_profile: TargetProfile | HardwareKnowledge, *,
    full_graph_working_set_bytes: int | None = None, max_perturbation_pct: float = 2.0,
) -> tuple[tuple[ValidatedCounterRecord, ...], tuple[tuple[KernelCounterRecord, MirageCheckResult], ...]]:
    _number("max_perturbation_pct", max_perturbation_pct)
    accepted, rejected = [], []
    for record in records:
        check = detect_hot_cache_mirage(
            record, hw_or_profile, full_graph_working_set_bytes=full_graph_working_set_bytes,
            max_perturbation_pct=min(2., max_perturbation_pct))
        if check.is_mirage:
            rejected.append((record, check))
        else:
            accepted.append(ValidatedCounterRecord(record, check, _token=_MINT))
    return tuple(accepted), tuple(rejected)


def validate_counter_record(
    record: KernelCounterRecord, hw_or_profile: TargetProfile | HardwareKnowledge, *,
    full_graph_working_set_bytes: int | None = None, max_perturbation_pct: float = 2.0,
) -> ValidatedCounterRecord:
    accepted, rejected = validate_counter_records(
        (record,), hw_or_profile, full_graph_working_set_bytes=full_graph_working_set_bytes,
        max_perturbation_pct=max_perturbation_pct)
    if rejected:
        raise ValueError(", ".join(rejected[0][1].reasons))
    return accepted[0]


def _effective_occupancy_target(record: KernelCounterRecord, hw: HardwareKnowledge) -> float | None:
    target = record.target_occupancy_pct
    if target is None or target <= 0:
        return None
    g0, g1, g2 = record.grid
    t0, t1, t2 = record.threads
    if (g0, g1, g2) != (1, 1, 1) or (t0, t1, t2) != (1, 1, 1):
        chip_threads = hw.execution.cores * hw.execution.max_threads_per_core
        if chip_threads > 0:
            grid_cap_pct = min(100., 100. * (g0 * g1 * g2 * t0 * t1 * t2) / chip_threads)
            target = min(target, grid_cap_pct)
    return target


def is_occ_collapse(record: KernelCounterRecord, hw_or_profile: TargetProfile | HardwareKnowledge) -> bool:
    """True when achieved occupancy collapses below achievable target due to register/resource pressure.

    Small decode grids that cannot fill chip threads and captures where hardware
    register-pressure sensors directly report negligible pressure (< 5%) are not
    misclassified as register-pressure occupancy collapse.
    """
    hw = extract_hw_knowledge(hw_or_profile)
    target = _effective_occupancy_target(record, hw)
    if target is None or target <= 0 or record.occupancy_pct is None:
        return False
    peak = hw.memory.main_level().rw_gbs
    dram = record.dram_rw_gbs
    if dram is not None and dram >= .65 * peak:
        return False
    for key, val in record.extra_vendor_metrics:
        if key == "Register Pressure Influence":
            if val < 5.0:
                return False
            break
    return record.occupancy_pct < .45 * target


def relative_dram_amplification(kernel_amp, probe_amp):
    _number("kernel_amp", kernel_amp)
    _number("probe_amp", probe_amp)
    if not probe_amp:
        raise ValueError("missing probe traffic")
    return kernel_amp / probe_amp


def tier1_duty_weight(rho_duty, *, kappa_1=1.0) -> float:
    _number("rho_duty", rho_duty, lo=None)
    _number("kappa_1", kappa_1)
    return min(1., kappa_1 * min(1., max(0., rho_duty))**4)


def traffic_diagnostics(record):
    """Use matched probe traffic and measured duty only when supplied."""
    metrics = {}
    probe = resolve_counter_metric(record, "probe_dram_amplification")
    kernel = resolve_counter_metric(record, "kernel_dram_amplification")
    compulsory = record.compulsory_read_bytes + record.compulsory_write_bytes
    if kernel is None and compulsory and record.dram_rw_gbs is not None:
        kernel = record.dram_rw_gbs * record.gpu_us * 1000 / compulsory
    if kernel is not None and probe:
        metrics["relative_dram_amplification"] = relative_dram_amplification(kernel, probe)
    duty = resolve_counter_metric(record, "rho_duty")
    if duty is not None:
        metrics["tier1_duty_weight"] = tier1_duty_weight(duty)
    return metrics


def dispatch_cost_us(record, hw):
    if record.dispatch_mode == "direct":
        return hw.sync.eager_dispatch_us
    if record.dispatch_mode == "graphed":
        return hw.sync.issue_us + hw.sync.graph_launch_us / record.dispatch_count
    return hw.sync.issue_us


def pathology_flags(
    record: KernelCounterRecord, hw_or_profile: TargetProfile | HardwareKnowledge,
) -> tuple[str, ...]:
    hw = extract_hw_knowledge(hw_or_profile)
    peak = hw.memory.main_level().rw_gbs
    threshold = max(10., .05 * peak)
    flags = []
    dram = record.dram_rw_gbs
    stack = record.stack_spill_gbs
    if stack is not None and (stack >= threshold or (
            stack >= 5. and dram is not None and stack > .10 * dram)):
        flags.append("stack_spill")
    if record.reg_spill_gbs is not None and record.reg_spill_gbs >= threshold:
        flags.append("reg_spill")
    if record.combined_spill_gbs is not None and record.combined_spill_gbs >= threshold:
        flags.append("combined_spill")
    dispatch_us = record.gpu_us / record.dispatch_count
    if ((record.launch_limiter_pct is not None and record.launch_limiter_pct >= 30.)
            or (record.empty_tg_fraction is not None and record.empty_tg_fraction >= .25)
            or (record.dispatch_count >= 16 and dispatch_us < 3. * dispatch_cost_us(record, hw))):
        flags.append("launch_frag")
    if record.mmu_limiter_pct is not None and record.mmu_limiter_pct >= 25.:
        flags.append("mmu_thrash")
    cache = hw.memory.outer_cache()
    if cache is not None and cache.full_hit_bytes > 0:
        capacity = cache.full_hit_bytes
        if ((record.partials_bytes is not None and record.partials_bytes > .5 * capacity)
                or (record.cache_limiter_pct is not None and record.cache_limiter_pct >= 40.
                    and record.cache_hit_pct is not None and record.cache_hit_pct < 25.
                    and 0 < record.working_set_bytes <= 2 * capacity)):
            flags.append("slc_eviction")
    if is_occ_collapse(record, hw):
        flags.append("occ_collapse")
    if (record.expected_ops > 0 and record.compulsory_read_bytes > 0
            and record.alu_f32_pct is not None and record.alu_f32_pct >= 40.
            and record.tensor_unit_pct is not None and record.tensor_unit_pct < 10.):
        matrix = max((a.sustained_tops for a in hw.atoms if not a.is_emulated
                      and (a.atom_m, a.atom_n, a.atom_k) != (1, 1, 1)), default=0.)
        fp32 = max((a.sustained_tops for a in hw.atoms if a.a_dtype == "fp32"
                    and (a.atom_m, a.atom_n, a.atom_k) == (1, 1, 1)), default=0.)
        ai = record.expected_ops / record.compulsory_read_bytes
        ridge = matrix * 1000. / peak
        if fp32 > 0 and matrix > 2. * fp32 and ai >= .5 * ridge:
            flags.append("pipe_mismatch")
    flags.extend(dict.fromkeys(flag for flag, *_ in _platform_triggers(record, hw)))
    return tuple(flags)


@dataclass(frozen=True, slots=True)
class PredictedPhysics:
    pred_us: float
    pred_dram_gbs: float | None = None
    pred_cache_hit_pct: float | None = None
    pred_occ_pct: float | None = None
    pred_stack_spill_gbs: float = 0.0
    pred_reg_spill_gbs: float = 0.0

    def __post_init__(self):
        _number("pred_us", self.pred_us)
        for name in ("pred_dram_gbs", "pred_cache_hit_pct", "pred_occ_pct"):
            value = getattr(self, name)
            if value is not None:
                _number(name, value, hi=100 if name.endswith("_pct") else None)
        _number("pred_stack_spill_gbs", self.pred_stack_spill_gbs)
        _number("pred_reg_spill_gbs", self.pred_reg_spill_gbs)


@dataclass(frozen=True, slots=True)
class PhysicsGapAlert:
    op_name: str
    kernel_family: str
    ratio: float
    obs_us: float
    pred_us: float
    message: str


@dataclass(frozen=True, slots=True)
class PhysicsResidual:
    op_name: str
    kernel_family: str
    obs_us: float
    pred_us: float
    rel_err: float
    excess_us: float
    abs_err_us: float
    time_share: float
    pred_dram_gbs: float | None
    obs_dram_gbs: float | None
    pred_cache_hit_pct: float | None
    obs_cache_hit_pct: float | None
    pred_occ_pct: float | None
    obs_occ_pct: float | None
    pred_stack_spill_gbs: float
    obs_stack_spill_gbs: float | None
    obs_reg_spill_gbs: float | None
    pathology_flags: tuple[str, ...]
    is_mirage: bool
    mirage_reasons: tuple[str, ...]
    classification: Literal["clean_fit", "calibratable_rate", "pathology_rewrite",
                            "model_spec_gap", "mirage_rejected", "unmatched"]
    severity_score: float


@dataclass(frozen=True, slots=True)
class CounterAttributionReport:
    target_sku: str
    total_obs_us: float
    total_pred_us: float
    unattributed_us: float
    perturbation_pct: float
    mape_pct: float
    per_family_mape_pct: float
    canceling_error_index: float
    records: tuple[KernelCounterRecord, ...]
    residuals: tuple[PhysicsResidual, ...]
    mirage_rejected_count: int
    pathology_count: int
    physics_gap_alerts: tuple[PhysicsGapAlert, ...]
    total_obs_is_measured: bool = False

    def ranked_mismodels(self, top_k: int | None = None) -> tuple[PhysicsResidual, ...]:
        if top_k is not None and (type(top_k) is not int or top_k < 0):
            raise ValueError("expected a nonnegative top_k")
        ranked = sorted(self.residuals, key=lambda row: row.severity_score, reverse=True)
        return tuple(ranked[:top_k])

    def to_dict(self) -> dict:
        return _json_dict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CounterAttributionReport":
        args = dict(data)
        args["records"] = tuple(map(KernelCounterRecord.from_dict, data["records"]))
        args["residuals"] = tuple(PhysicsResidual(**{k: _tuples(v) for k, v in row.items()})
                                  for row in data["residuals"])
        args["physics_gap_alerts"] = tuple(PhysicsGapAlert(**a) for a in data["physics_gap_alerts"])
        return cls(**args)


@dataclass(frozen=True, slots=True)
class CalibrationOverlayUpdate:
    base_coeffs: CalibrationCoeffs
    updated_coeffs: CalibrationCoeffs
    family_scales: dict[str, float]
    excluded_pathology_ops: tuple[str, ...]
    excluded_mirage_ops: tuple[str, ...]
    excluded_spec_gap_ops: tuple[str, ...]
    alerts: tuple[PhysicsGapAlert, ...]
    before_mape_pct: float
    after_mape_pct: float
    accepted: bool
    rejection_reason: str

    def to_dict(self) -> dict:
        return _json_dict(self)


def _residual(record, prediction, check, flags, total):
    obs = record.gpu_us
    matched = prediction is not None and prediction.pred_us > 0
    pred = prediction.pred_us if matched else 0.
    error = (obs - pred) if matched else 0.
    rel = (pred / obs - 1) if matched else 0.
    if check.is_mirage:
        classification = "mirage_rejected"
    elif flags:
        classification = "pathology_rewrite"
    elif not matched:
        classification = "unmatched"
    elif not .4 <= obs / pred <= 2.5:
        classification = "model_spec_gap"
    elif .95 * obs <= pred <= 1.05 * obs:
        classification = "clean_fit"
    else:
        classification = "calibratable_rate"
    p = prediction if prediction is not None else PredictedPhysics(0.)
    return PhysicsResidual(
        record.op_name, record.kernel_family, obs, pred, rel, error, abs(error),
        obs / total, p.pred_dram_gbs, record.dram_rw_gbs,
        p.pred_cache_hit_pct, record.cache_hit_pct, p.pred_occ_pct,
        record.occupancy_pct, p.pred_stack_spill_gbs, record.stack_spill_gbs,
        record.reg_spill_gbs, flags, check.is_mirage, check.reasons, classification,
        abs(error) / total if matched and not check.is_mirage else 0.)


def _family_mape(rows):
    errors = defaultdict(list)
    for row in rows:
        if row.pred_us > 0 and not row.is_mirage:
            errors[row.kernel_family].append(abs(row.rel_err))
    return 100. * fmean(map(fmean, errors.values())) if errors else 0.


def _direct_scopes(records, checks, predictions):
    """A key shared by an op and its family is direct only if no other row needs it."""
    if predictions is None or isinstance(predictions, MultiStreamSpec):
        return [False] * len(records)
    family_counts = defaultdict(int)
    for r, check in zip(records, checks, strict=True):
        if not check.is_mirage and (r.op_name == r.kernel_family or r.op_name not in predictions):
            family_counts[r.kernel_family] += 1
    return [r.op_name in predictions and (
        r.op_name != r.kernel_family or family_counts[r.kernel_family] <= 1
    ) for r in records]


def _check_single_rank_training_records(records):
    """Reject captures that mix multiple device/context ranks into per-rank training budgets."""
    scopes = set()
    rank_ids = defaultdict(set)
    for r in records:
        if r.vendor == "nvidia":
            for op_id in r.op_ids:
                parts = op_id.split("/")
                if len(parts) == 4 and all(p == "" or p.isdigit() for p in parts) and (parts[0] or parts[1]):
                    scopes.add((parts[0], parts[1]))
        for key, value in r.extra_vendor_metrics:
            low = key.strip().lower()
            if low in ("device_id", "rank", "chip_id", "tpu_core_id"):
                rank_ids[low].add(value)
    if len(scopes) > 1 or any(len(vals) > 1 for vals in rank_ids.values()):
        raise ValueError("multi-device counter trace requires a single-rank capture for training attribution")


def _prepare_training_records(records):
    """Validate single-rank provenance and return original records with matching families."""
    records = tuple(records)
    _check_single_rank_training_records(records)
    comm_scopes = set()
    match_families = []
    for r in records:
        if r.granularity == "whole_graph":
            match_families.append(None)
            continue
        raw_key = r.kernel_family.strip().lower()
        if raw_key in RAW_COLLECTIVE_SCOPES:
            comm_scopes.add(RAW_COLLECTIVE_SCOPES[raw_key])
        elif raw_key == "comm_exposed":
            comm_scopes.add("exposed")
        match_families.append(canonical_training_family(r.kernel_family))
    if len(comm_scopes) > 1:
        raise ValueError("cannot mix incompatible collective measurement scopes in one training calibration")
    comm_scope = next(iter(comm_scopes), "exposed")
    return records, tuple(match_families), comm_scope


def _training_predictions_from_report(report, *, comm_components=None,
                                      comm_scope: str = "exposed") -> dict[str, PredictedPhysics]:
    preds = {family: PredictedPhysics(1000. * float(ms)) for family, ms in report.breakdown_ms if ms > 0}
    if comm_scope != "exposed" and comm_components is not None:
        comp_ms = comm_components.get(comm_scope, 0.)
        if comp_ms > 0:
            preds["comm_exposed"] = PredictedPhysics(1000. * float(comp_ms))
        else:
            preds.pop("comm_exposed", None)
    return preds


def _validated_records(validated_records):
    records = []
    for item in validated_records:
        if not isinstance(item, ValidatedCounterRecord):
            raise TypeError("fit_overlay requires ValidatedCounterRecord for every capture")
        if item._validated_token != id(item):
            raise PermissionError("revalidate copied counter records")
        records.append(item.record)
    return records


class ResidualCalibrator:
    """Compare measurements against a fixed baseline, then fit a separate overlay."""

    def __init__(self, profile: TargetProfile, base_coeffs: CalibrationCoeffs | None = None, *,
                 runtime: str = "auto", reg_lambda: float = .05, huber_delta: float = .15,
                 min_scale: float = .70, max_scale: float = 1.30):
        self.profile = profile
        self.base_coeffs = base_coeffs or CalibrationCoeffs(profile.key)
        if self.base_coeffs.key != profile.key:
            raise ValueError("calibration and target device keys differ")
        _number("reg_lambda", reg_lambda)
        _number("huber_delta", huber_delta)
        _number("min_scale", min_scale, hi=1)
        _number("max_scale", max_scale, lo=1)
        if not huber_delta or not min_scale:
            raise ValueError("expected positive Huber delta and scale bounds")
        self.runtime = runtime
        self.reg_lambda = reg_lambda
        self.huber_delta = huber_delta
        self.min_scale = min_scale
        self.max_scale = max_scale

    def _multistream(self, spec, coeffs):
        sim = SelkieSim(self.profile, coeffs=coeffs, runtime=self.runtime)
        parts = sim.simulate_multistream(spec).breakdown_ms
        services = {"proj6", "o_proj", "moe_nvfp4", "moe_mxfp8", "lm_head", "attn", "glue"}
        return {family: PredictedPhysics(1000. * float(ms))
                for family, ms in parts.items() if family in services}

    def predict_multistream_physics(self, spec: MultiStreamSpec) -> dict[str, PredictedPhysics]:
        return self._multistream(spec, self.base_coeffs)

    def predict_training_physics(
        self, spec, cfg: TrainingConfig = TrainingConfig(), *, remat=None, sharding=None,
        interconnect=None, coeffs: CalibrationCoeffs | None = None,
    ) -> dict[str, PredictedPhysics]:
        """Predict the positive per-family budgets for one training update in microseconds."""
        report = simulate_training(spec, self.profile, cfg, remat=remat, sharding=sharding,
                                   interconnect=interconnect, coeffs=self.base_coeffs if coeffs is None else coeffs)
        return _training_predictions_from_report(report)

    def attribute_training(
        self, records: Iterable[KernelCounterRecord], spec, cfg: TrainingConfig = TrainingConfig(), *,
        remat=None, sharding=None, interconnect=None, total_obs_us: float | None = None,
        full_graph_working_set_bytes: int | None = None, max_perturbation_pct: float = 2.0,
    ) -> CounterAttributionReport:
        """Match training counter aliases to the simulator's family budgets."""
        orig_records, match_families, comm_scope = _prepare_training_records(records)
        sim_report = simulate_training(spec, self.profile, cfg, remat=remat, sharding=sharding,
                                       interconnect=interconnect, coeffs=self.base_coeffs)
        comps = (training_comm_components_ms(spec, self.profile, cfg, sharding=sim_report.sharding_plan,
                                             interconnect=interconnect, coeffs=self.base_coeffs)
                 if comm_scope != "exposed" else None)
        predictions = _training_predictions_from_report(sim_report, comm_components=comps, comm_scope=comm_scope)
        return self._attribute(orig_records, predictions, total_obs_us=total_obs_us,
                               full_graph_working_set_bytes=full_graph_working_set_bytes,
                               max_perturbation_pct=max_perturbation_pct,
                               family_only=True, match_families=match_families)

    def attribute(
        self, records: Iterable[KernelCounterRecord],
        predictions: Mapping[str, PredictedPhysics] | MultiStreamSpec | None = None, *,
        total_obs_us: float | None = None, full_graph_working_set_bytes: int | None = None,
        max_perturbation_pct: float = 2.0,
    ) -> CounterAttributionReport:
        """Match simulator services by family and explicit predictions by op then family."""
        return self._attribute(records, predictions, total_obs_us=total_obs_us,
                               full_graph_working_set_bytes=full_graph_working_set_bytes,
                               max_perturbation_pct=max_perturbation_pct, family_only=False)

    def _attribute(
        self, records: Iterable[KernelCounterRecord],
        predictions: Mapping[str, PredictedPhysics] | MultiStreamSpec | None = None, *,
        total_obs_us: float | None = None, full_graph_working_set_bytes: int | None = None,
        max_perturbation_pct: float = 2.0, family_only: bool = False,
        match_families: tuple[str | None, ...] | None = None,
    ) -> CounterAttributionReport:
        records = tuple(records)
        families = tuple(r.kernel_family for r in records) if match_families is None else match_families
        covered, _ = _capture_coverage(records)
        total = covered if total_obs_us is None else total_obs_us
        _number("total_obs_us", total)
        if total_obs_us is not None and total <= 0:
            raise ValueError("expected positive total_obs_us")
        hw = self.profile.knowledge
        checks = [
            detect_hot_cache_mirage(
                r, self.profile, full_graph_working_set_bytes=full_graph_working_set_bytes,
                max_perturbation_pct=max_perturbation_pct)
            for r in records
        ]
        direct = [False] * len(records) if family_only else _direct_scopes(records, checks, predictions)
        if isinstance(predictions, MultiStreamSpec):
            predictions = self.predict_multistream_physics(predictions)
        if predictions is None:
            predictions = {}
        # A prediction is a single budget, including when the same operation
        # produces several dispatches. Reject ambiguous op/family keys.
        scopes, observed = {}, defaultdict(float)
        for r, fam, check, op_direct in zip(records, families, checks, direct, strict=True):
            if fam is None or (family_only and r.granularity == "whole_graph"):
                continue
            key = r.op_name if op_direct else fam
            if key in predictions and not check.is_mirage:
                scope = (op_direct, fam)
                if scopes.setdefault(key, scope) != scope:
                    raise ValueError(f"ambiguous prediction key {key!r} across operation and family scopes")
                observed[key] += r.gpu_us

        rows, alerts = [], []
        for r, fam, check, op_direct in zip(records, families, checks, direct, strict=True):
            if fam is None or (family_only and r.granularity == "whole_graph"):
                pred = None
            else:
                key = r.op_name if op_direct else fam
                pred = predictions.get(key)
                if pred is not None and not check.is_mirage and observed[key] > r.gpu_us:
                    pred = replace(pred, pred_us=pred.pred_us * (r.gpu_us / observed[key]))
            row = _residual(r, pred, check, pathology_flags(r, hw), total)
            if fam is not None and fam != row.kernel_family:
                row = replace(row, kernel_family=fam)
            rows.append(row)
            if row.classification == "model_spec_gap":
                ratio = row.obs_us / row.pred_us
                alerts.append(PhysicsGapAlert(
                    r.op_name, r.kernel_family, ratio, row.obs_us, row.pred_us,
                    f"{r.op_name} took {ratio:.3g} times the predicted time. Check modeled work."))
        matched_rows = [row for row in rows if row.pred_us > 0 and not row.is_mirage]
        predicted = sum(row.pred_us for row in matched_rows)
        matched_obs = sum(row.obs_us for row in matched_rows)
        overall = 100. * abs(predicted - matched_obs) / matched_obs if matched_obs else 0.
        family = _family_mape(rows)
        is_measured = (total_obs_us is not None
                       or (len(records) == 1 and records[0].granularity == "whole_graph"))
        return CounterAttributionReport(
            self.profile.key.sku, total, predicted, max(0., total - covered),
            max((abs(r.perturbation_pct) for r in records if r.perturbation_pct is not None), default=0.),
            overall, family, family / max(overall, .1) if matched_rows else 0., records, tuple(rows),
            sum(row.is_mirage for row in rows),
            sum(row.classification == "pathology_rewrite" for row in rows), tuple(alerts),
            total_obs_is_measured=is_measured)

    def _scale(self, ratios):
        """Solve the monotone derivative of mean Huber loss plus a ridge at one."""
        lo, hi = self.min_scale, self.max_scale
        delta = self.huber_delta
        for _ in range(50):
            scale = (lo + hi) * .5
            gradient = fmean(max(-delta, min(delta, scale - r)) for r in ratios)
            gradient += self.reg_lambda * (scale - 1.)
            if abs(gradient) < 1e-14:
                break
            if gradient < 0:
                lo = scale
            else:
                hi = scale
        return scale

    def fit_overlay(
        self, validated_records: Iterable[ValidatedCounterRecord],
        predictions: Mapping[str, PredictedPhysics] | MultiStreamSpec, *,
        full_graph_working_set_bytes: int | None = None,
        excluded_families: Iterable[str] = (),
        sim_evaluator=None,
    ) -> CalibrationOverlayUpdate:
        """Recheck against this device and graph before fitting any service rates."""
        return self._fit_overlay_records(
            _validated_records(validated_records), predictions,
            full_graph_working_set_bytes=full_graph_working_set_bytes,
            excluded_families=excluded_families, sim_evaluator=sim_evaluator)

    def _solve_exposed_comm_beta(self, base_beta: float, obs_us: float, base_coeffs: CalibrationCoeffs,
                                 betas: dict[str, float], evaluate) -> float:
        """Fit comm_exposed through bounded monotone simulator replay under overlap."""
        lo = max(.50, base_beta * self.min_scale)
        hi = min(1.35, base_beta * self.max_scale)
        delta = self.huber_delta
        for _ in range(40):
            mid = .5 * (lo + hi)
            trial_betas = dict(betas)
            trial_betas["comm_exposed"] = mid
            pred_p = evaluate(replace(base_coeffs, family_beta=tuple(sorted(trial_betas.items())))).get("comm_exposed")
            pred_us = pred_p.pred_us if pred_p is not None else 0.
            rel = (pred_us / obs_us - 1.) if obs_us > 0 else 0.
            grad = max(-delta, min(delta, rel)) + self.reg_lambda * (mid / base_beta - 1.)
            if abs(grad) < 1e-12:
                return mid
            if grad < 0:
                lo = mid
            else:
                hi = mid
        return .5 * (lo + hi)

    def fit_training_overlay(
        self, validated_records: Iterable[ValidatedCounterRecord], spec,
        cfg: TrainingConfig = TrainingConfig(), *, remat=None, sharding=None, interconnect=None,
        full_graph_working_set_bytes: int | None = None, excluded_families: Iterable[str] = (),
    ) -> CalibrationOverlayUpdate:
        """Fit canonical training rates and verify improvement by replaying the simulator."""
        records, match_families, comm_scope = _prepare_training_records(_validated_records(validated_records))
        excluded = {canonical_training_family(family) for family in excluded_families}
        betas = _resolve_training_betas(self.base_coeffs, self.profile)
        # Freeze the measured baseline layout and remat plan during calibration replay.
        baseline = simulate_training(spec, self.profile, cfg, remat=remat, sharding=sharding,
                                     interconnect=interconnect, coeffs=self.base_coeffs)
        pinned_sharding, pinned_remat = baseline.sharding_plan, baseline.remat_plan

        def evaluate(coeffs):
            rep = simulate_training(spec, self.profile, cfg, remat=pinned_remat,
                                    sharding=pinned_sharding, interconnect=interconnect, coeffs=coeffs)
            comps = (training_comm_components_ms(spec, self.profile, cfg, sharding=pinned_sharding,
                                                 interconnect=interconnect, coeffs=coeffs)
                     if comm_scope != "exposed" else None)
            return _training_predictions_from_report(rep, comm_components=comps, comm_scope=comm_scope)

        base_comps = (training_comm_components_ms(spec, self.profile, cfg, sharding=pinned_sharding,
                                                  interconnect=interconnect, coeffs=self.base_coeffs)
                      if comm_scope != "exposed" else None)
        base_preds = _training_predictions_from_report(baseline, comm_components=base_comps, comm_scope=comm_scope)
        return self._fit_overlay_records(
            records, base_preds,
            full_graph_working_set_bytes=full_graph_working_set_bytes,
            excluded_families=excluded, sim_evaluator=evaluate, training_betas=betas,
            family_only=True, match_families=match_families,
            nonlinear_comm=(comm_scope == "exposed"))

    def _fit_overlay_records(self, records, predictions, *, full_graph_working_set_bytes,
                             excluded_families, sim_evaluator, training_betas=None,
                             family_only: bool = False, match_families=None,
                             nonlinear_comm: bool = False) -> CalibrationOverlayUpdate:
        report = self._attribute(records, predictions,
                                 full_graph_working_set_bytes=full_graph_working_set_bytes,
                                 family_only=family_only, match_families=match_families)
        external_excluded = set(excluded_families)
        contaminated_families = set(external_excluded)
        contaminated_families.update(
            row.kernel_family for row in report.residuals
            if row.classification in ("pathology_rewrite", "mirage_rejected")
        )
        clean = []
        excluded = defaultdict(list)
        scope_obs = defaultdict(float)
        scope_pred = defaultdict(float)
        ratios = defaultdict(list)
        direct = [False] * len(report.records) if family_only else _direct_scopes(
            report.records, report.residuals, predictions)
        clean_keys = []
        for row, op_direct in zip(report.residuals, direct, strict=True):
            if row.classification in ("clean_fit", "calibratable_rate") and row.pred_us > 0:
                if training_betas is not None and row.kernel_family not in TRAINING_OP_FAMILIES:
                    continue
                if row.kernel_family in contaminated_families:
                    bucket = "mirage_rejected" if row.kernel_family in external_excluded else "pathology_rewrite"
                    excluded[bucket].append(row.op_name)
                    continue
                clean.append(row)
                key = row.op_name if op_direct else row.kernel_family
                clean_keys.append(key)
                scope_obs[key] += row.obs_us
                scope_pred[row.kernel_family, key] += row.pred_us
            else:
                excluded[row.classification].append(row.op_name)
        for (family, key), pred_us in scope_pred.items():
            if pred_us > 0:
                ratios[family].append(scope_obs[key] / pred_us)
        base = self.base_coeffs
        betas = dict(base.family_beta)
        if training_betas is not None:
            # Drop previous spellings only for families replaced by this fit.
            betas = {k: v for k, v in betas.items() if canonical_training_family(k) not in ratios}
        scales = {}
        for family, samples in ratios.items():
            if nonlinear_comm and family == "comm_exposed" and sim_evaluator is not None:
                continue
            beta = base.beta(family) if training_betas is None else training_betas[family]
            # CalibrationCoeffs imposes independent bounds on the absolute beta.
            factor = min(1.35 / beta, max(.50 / beta, self._scale(samples)))
            betas[family] = max(.50, min(1.35, beta * factor))
            scales[family] = factor
        if nonlinear_comm and "comm_exposed" in ratios and sim_evaluator is not None:
            base_beta = base.beta("comm_exposed") if training_betas is None else training_betas["comm_exposed"]
            solved = self._solve_exposed_comm_beta(base_beta, scope_obs["comm_exposed"], base, betas, sim_evaluator)
            betas["comm_exposed"] = max(.50, min(1.35, solved))
            scales["comm_exposed"] = betas["comm_exposed"] / base_beta
        updated = replace(base, family_beta=tuple(sorted(betas.items())))
        before = _family_mape(clean)
        reason = ""
        if sim_evaluator is not None or isinstance(predictions, MultiStreamSpec):
            refreshed = (sim_evaluator(updated) if sim_evaluator is not None
                         else self._multistream(predictions, updated))
            new_times = []
            for row, key in zip(clean, clean_keys, strict=True):
                ref_p = refreshed.get(key)
                if ref_p is None or ref_p.pred_us <= 0:
                    reason = f"Incomplete simulator replay for {key!r}"
                    break
                new_times.append(ref_p.pred_us * (row.obs_us / scope_obs[key]))
        else:
            # Supplied predictions already reflect the base coefficients.
            new_times = [row.pred_us * updated.beta(row.kernel_family) / base.beta(row.kernel_family)
                         for row in clean]
        after = before if reason else _family_mape(
            replace(row, rel_err=t / row.obs_us - 1) for row, t in zip(clean, new_times, strict=True))
        if not clean:
            reason = "No clean families with matched predictions"
        elif not reason and after >= before:
            reason = "No improvement in clean family MAPE"
        return CalibrationOverlayUpdate(
            base, base if reason else updated, {} if reason else scales,
            tuple(excluded["pathology_rewrite"]), tuple(excluded["mirage_rejected"]),
            tuple(excluded["model_spec_gap"]), report.physics_gap_alerts,
            before, before if not clean else after, not reason, reason)


def timing_quality(raw_us):
    """Compute the same inclusive repeat statistics for every device timer."""
    if not raw_us:
        return {}
    if any(type(t) not in (int, float) or t <= 0 or not isfinite(t) for t in raw_us):
        raise ValueError("expected positive finite device timings")
    mid = median(raw_us)
    cuts = quantiles(raw_us, n=20, method="inclusive") if len(raw_us) > 1 else [mid] * 19
    return dict(iqr_over_median=(cuts[14] - cuts[4]) / mid, p95_over_median=cuts[18] / mid)


def _record_failures(sample):
    if sample.static_attrs.get("rescaled") or sample.static_attrs.get("use_raw") is False:
        yield "RESCALED_TIMING"
    if sample.record is None:
        return
    if not isinstance(sample.record, Mapping):
        yield "INVALID_RECORD"
        return
    try:
        record = KernelCounterRecord.from_dict(dict(sample.record))
    except (ValueError, TypeError):
        yield "INVALID_RECORD"
        return
    if record.capture_source in ("ncu", "profile13", "xprof"):
        yield "DIAGNOSTIC_ONLY"
    if (record.vendor != sample.sku.vendor or record.gpu_us != sample.duration_us
            or record.perturbation_pct != sample.perturbation_pct):
        yield "RECORD_MISMATCH"
    if record.capture_mode == "hot_isolated_invalid" or (
            record.capture_mode == "cold_flushed_micro" and
            (not record.per_iter_flush or record.flush_bytes < 2 * sample.sku.l2_bytes)):
        yield "INVALID_CACHE_EVIDENCE"


@dataclass(frozen=True, slots=True)
class CounterBatchValidation:
    accepted: bool
    rejection_reasons: tuple[str, ...]
    accepted_samples: tuple[CounterSample, ...]
    rejected_samples: tuple[tuple[CounterSample, tuple[str, ...]], ...]
    median_abs_z: float | None = None


def validate_counter_batch(samples: Iterable[CounterSample], *, expected_sku: SkuFingerprint | None = None,
                           require_measured_perturbation: bool = True) -> CounterBatchValidation:
    """Report row failures, including SKU_MISMATCH. Any failure vetoes the batch."""
    clean, rejected = [], []
    for sample in samples:
        reasons = []
        if sample.tier != "tier0_calibration":
            reasons.append("TIER1_NOT_ALLOWED")
        if sample.diagnostic_only:
            reasons.append("DIAGNOSTIC_ONLY")
        if expected_sku is None:
            expected_sku = sample.sku
        if not sample.sku.matches(expected_sku):
            reasons.append("SKU_MISMATCH")
        if sample.tier == "tier0_calibration":
            reasons.extend(_record_failures(sample))
        if require_measured_perturbation and sample.perturbation_pct is None:
            reasons.append("PERTURBATION_MISSING")
        for value, limit, reason in (
            (sample.perturbation_pct, 2., "PERTURBATION_EXCEEDED"),
            (sample.anchor_drift_pct, 2., "ANCHOR_DRIFT"),
            (sample.iqr_over_median, .03, "HIGH_IQR"),
            (sample.p95_over_median, 1.06, "HIGH_P95_TAIL"),
        ):
            if value is not None and (not isfinite(value) or abs(value) > limit):
                reasons.append(reason)
        if sample.parity_ok is False:
            reasons.append("PARITY_FAILED")
        if sample.duration_us is None or not isfinite(sample.duration_us) or sample.duration_us <= 0:
            reasons.append("INVALID_DURATION")
        if reasons:
            rejected.append((sample, tuple(reasons)))
        else:
            clean.append(sample)
    failures = tuple(dict.fromkeys(code for _, codes in rejected for code in codes))
    if not clean and not rejected:
        failures = ("EMPTY_BATCH",)
    return CounterBatchValidation(not failures, failures, tuple(clean), tuple(rejected))


@dataclass(frozen=True, slots=True)
class CusumDriftResult:
    state: CusumDriftState
    reason: str
    median_abs_z: float | None

    @property
    def status(self) -> str:
        return self.state.status


def update_cusum_drift(state: CusumDriftState, z_scores: Iterable[float], *,
                       driver_major: int | None = None, k: float = 1.5, h: float = 5.,
                       contention_threshold: float = 4.) -> CusumDriftResult:
    """Accumulate signed batch medians, quarantining isolated contention spikes."""
    for name, value in (("k", k), ("h", h), ("contention_threshold", contention_threshold)):
        _number(name, value)
    if driver_major is not None:
        if type(driver_major) is not int or driver_major < 0:
            raise ValueError("invalid driver_major")
        if state.driver_major is not None and driver_major != state.driver_major:
            reset = CusumDriftState(driver_major=driver_major, status="REGIME_RECALIBRATE")
            return CusumDriftResult(reset, "DRIVER_MAJOR_BUMP", None)
    else:
        driver_major = state.driver_major
    scores = tuple(z_scores)
    if not scores or not all(isfinite(x) for x in scores):
        raise ValueError("expected finite nonempty drift evidence")
    magnitude = float(median(map(abs, scores)))
    if state.status == "REGIME_RECALIBRATE":
        # Only a fresh calibration can clear an invalidated baseline.
        return CusumDriftResult(state, "REGIME_RECALIBRATE", magnitude)
    z = float(median(scores))
    repeated = state.suspect_batches > 0 and state.suspect_z * z > 0 and abs(z) > k
    if magnitude > contention_threshold and not repeated:
        suspect = replace(state, driver_major=driver_major, status="SUSPECT_CONTENTION",
                          suspect_batches=state.suspect_batches + 1, suspect_z=z)
        return CusumDriftResult(suspect, "SUSPECT_CONTENTION", magnitude)

    pos, neg = state.s_pos, state.s_neg
    if repeated:
        pos = max(0., pos + state.suspect_z - k)
        neg = max(0., neg - state.suspect_z - k)
    pos, neg = max(0., pos + z - k), max(0., neg - z - k)
    count = state.n_clean_batches + 1
    crossed = (count >= 2 or repeated) and max(pos, neg) > h
    status = "REGIME_RECALIBRATE" if crossed else "OK"
    updated = CusumDriftState(pos, neg, count, 0, driver_major, status)
    return CusumDriftResult(updated, "CUSUM_THRESHOLD" if crossed else "", magnitude)
