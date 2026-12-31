"""Convert completed ANE request statistics into portable counter records."""
from collections import defaultdict
from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real
from statistics import median
from typing import Any

from ...counters import CaptureMode, CounterGranularity, KernelCounterRecord, normalize_record

__all__ = ("normalize_ane_record", "summarize_ane_stats")


def _finite(value: object) -> float | None:
    if isinstance(value, Real):
        try:
            number = float(value)
        except OverflowError:
            return None
        if isfinite(number):
            return number
    return None


def _numbers(values: object) -> dict[str, float]:
    if not isinstance(values, Mapping):
        return {}
    return {name: number for name, value in values.items()
            if isinstance(name, str) and name.strip() and (number := _finite(value)) is not None}


def _counters(values: object) -> dict[str, float]:
    # Some framework versions append a colon to kANE_FP16_CYCLES.
    return {key: value for name, value in _numbers(values).items()
            if (key := name.strip().rstrip(":").rstrip())}


def _timings(stats: Mapping[str, Any]) -> dict[str, float | None]:
    def duration(name):
        value = _finite(stats.get(name + "_us"))
        if value is None and (ns := _finite(stats.get(name + "_ns"))) is not None:
            value = ns / 1000.
        return value if value is not None and value >= 0 else None

    hw = duration("hw_exec")
    total = duration("host_total")
    overhead = max(0., total - hw) if total is not None and hw is not None else None
    return {
        "hw_exec_us": hw,
        "host_enqueue_us": duration("host_enqueue"),
        "host_total_us": total,
        "dispatch_overhead_us": overhead,
        "dispatch_overhead_frac": overhead / total if total and overhead is not None else None,
        "hw_exec_frac": hw / total if total and hw is not None else None,
    }


def normalize_ane_record(
    op_name: str, perf_stats: Mapping[str, Any] | None, *,
    kernel_family: str | None = None, capture_mode: CaptureMode = "in_situ_whole_graph",
    granularity: CounterGranularity = "dispatch", expected_ops: int = 0,
    working_set_bytes: int = 0, dispatch_count: int = 1,
    extra_metrics: Mapping[str, float] | None = None,
) -> KernelCounterRecord:
    """Prefer hardware time for attribution and preserve host time separately."""
    stats = perf_stats or {}
    times = _timings(stats)
    counters = _counters(stats.get("perf_counters"))
    deltas = _counters(stats.get("perf_counters_delta"))
    available = stats.get("perf_stats_available", times["hw_exec_us"] is not None or counters or deltas)
    reserved = {*times, "synthetic_duration"}
    metrics = {f"ane.{name}": value for key, value in _numbers(extra_metrics).items()
               if (name := key.removeprefix("ane.")) not in reserved}
    metrics.update({f"ane.hw.{key}": value for key, value in counters.items()})
    metrics.update({f"ane.hw_delta.{key}": value for key, value in deltas.items()})
    metrics.update({f"ane.{key}": value for key, value in times.items()
                    if value is not None and isfinite(value)})
    duration = times["hw_exec_us"] or times["host_total_us"]
    if not duration:
        metrics["ane.synthetic_duration"] = 1.
        available = False
    metrics["ane.perf_stats_available"] = float(bool(available))
    metrics["ane.perf_stats_mask"] = _finite(stats.get("perf_stats_mask")) or 0.
    return normalize_record(
        "apple_ane", op_name=op_name, kernel_family=kernel_family or op_name,
        gpu_us=duration or 1e-6, hw_exec_us=times["hw_exec_us"], host_enqueue_us=times["host_enqueue_us"],
        capture_mode=capture_mode, granularity=granularity, expected_ops=expected_ops,
        working_set_bytes=working_set_bytes, dispatch_count=dispatch_count,
        extra_vendor_metrics=tuple(sorted(metrics.items())),
    )


def summarize_ane_stats(samples: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize per-request timings and ratios. Missing counters contribute no samples."""
    timings: dict[str, list[float]] = defaultdict(list)
    counters: dict[str, list[float]] = defaultdict(list)
    deltas: dict[str, list[float]] = defaultdict(list)
    count = 0
    for stats in samples:
        count += 1
        for name, value in _timings(stats).items():
            if value is not None and isfinite(value):
                timings[name].append(value)
        for name, value in _counters(stats.get("perf_counters")).items():
            counters[name].append(value)
        for name, value in _counters(stats.get("perf_counters_delta")).items():
            deltas[name].append(value)
    return {
        "count": count,
        **{name: {"median": median(values), "min": min(values), "max": max(values)}
           for name, values in timings.items()},
        "perf_counters": {name: median(values) for name, values in sorted(counters.items())},
        "delta_medians": {name: median(values) for name, values in sorted(deltas.items())},
    }
