"""Offline XSpace ingestion and ephemeral live TPU profile capture."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
import json
from math import fsum, isfinite
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
from typing import Any

from ...counters import CaptureMode, CounterGranularity, KernelCounterRecord, normalize_record, timing_quality
from ...target import CounterSample, SkuFingerprint, SkuFingerprintMismatch

from . import _require_platform

__all__ = ("normalize_xprof_op", "parse_xprof_trace", "decode_xspace_pb",
           "capture_live_xprof_trace", "extract_host_stall_summary", "deduplicate_xprof_events",
           "xprof_non_overlapping_us", "xprof_to_counter_samples", "tpu_compiled_sample",
           "MIN_RATE_DEVICE_DURATION_PS", "summarize_sustained_xprof_metrics", "sku_calibration_summary",
           "extract_xprof_anchors")

MIN_RATE_DEVICE_DURATION_PS = 1_000.


def _async_marker(name):
    # XSpace often prints the complete HLO, including names of operands.
    # Match the instruction itself. copy-start can be longer than 1 ns.
    op = name.split("=", 1)[0].strip().lstrip("%")
    return re.search(r"(?:^|[./_-])(?:copy|async|all-reduce|all-gather|reduce-scatter|"
                     r"collective-permute|all-to-all)[-_](?:start|done)(?:[.\d]*)$", op, re.I) is not None


def _number(entry, *keys):
    for key in keys:
        raw = entry.get(key)
        if raw is None or str(raw).strip().lower() in ("", "n/a", "na", "--", "none"):
            continue
        value = float(str(raw).strip().removesuffix("%").replace(",", ""))
        if isfinite(value):
            return value
    return None


def _percent(entry, *keys):
    value = _number(entry, *keys)
    if value is None:
        return None
    if not -0.001 <= value <= 100.001:
        raise ValueError(f"out-of-range percentage for {keys[0]}")
    return max(0.0, min(100.0, value))


def _count(entry, *keys):
    for key in keys:
        raw = entry.get(key)
        if raw is None:
            continue
        # Preserve large integer counts from protobuf JSON without a float round trip.
        digits = str(raw).strip().replace(",", "")
        if digits.isdecimal():
            return int(digits)
        value = _number(entry, key)
        if value is not None:
            if value < 0 or not value.is_integer():
                raise ValueError(f"expected nonnegative integer {key}")
            return int(value)
    return None


def _bound(entry):
    for key in ("bound_by", "roofline_bound_by", "bottleneck"):
        value = str(entry.get(key, "")).strip().lower().removesuffix("_bound")
        value = {"memory": "hbm", "mxu": "compute", "vpu": "compute",
                 "dma_stall": "dma"}.get(value, value)
        if value in ("hbm", "compute", "vmem", "dma"):
            return value
    return None


def _duration_us(entry):
    for keys, divisor in (
        (("self_time_us", "selfTimeUs"), 1),
        (("total_time_us", "totalTimeUs", "duration_us", "gpu_us"), 1),
        (("duration_ps", "durationPs"), 1e6),
        (("duration_ns", "durationNs"), 1e3),
        (("device_duration_ps",), 1e6),
    ):
        duration = _number(entry, *keys)
        if duration is not None and duration > 0:
            return duration / divisor
    raise ValueError(f"missing positive XProf time for {entry.get('name') or entry.get('hlo_op')}")


def _flush_flag(value):
    if isinstance(value, str):
        value = value.strip().lower()
    if value in (False, "false", "0"):
        return False
    if value in (True, "true", "1"):
        return True
    raise ValueError("invalid XProf per_iter_flush flag")


def _capture_evidence(parent, row):
    """Propagate the least favorable explicit evidence through nested exports."""
    merged = dict(row)
    modes = ("in_situ_whole_graph", "cold_flushed_micro", "hot_isolated_invalid")
    values = [item["capture_mode"] for item in (parent, row) if "capture_mode" in item]
    if values:
        merged["capture_mode"] = max(values, key=modes.index)
    for field, combine in (("perturbation_pct", lambda xs: max(xs, key=abs)),
                           ("flush_bytes", min), ("graph_working_set_bytes", min)):
        values = [_number(item, field) for item in (parent, row) if field in item
                  and not (field == "perturbation_pct" and item[field] is None)]
        if values:
            if None in values:
                raise ValueError(f"invalid XProf {field}")
            merged[field] = combine(values)
    flags = [_flush_flag(item["per_iter_flush"]) for item in (parent, row) if "per_iter_flush" in item]
    if flags:
        merged["per_iter_flush"] = all(flags)
    return merged


def normalize_xprof_op(
    entry: Mapping[str, Any], *, capture_mode: CaptureMode = "in_situ_whole_graph",
    granularity: CounterGranularity = "family", perturbation_pct: float | None = None,
    graph_working_set_bytes: int = 0, family_fn=None,
) -> KernelCounterRecord:
    """Normalize one op. Times and byte counts cover all occurrences in the entry."""
    if not isinstance(entry, Mapping):
        raise ValueError("expected XProf operation mapping")
    op_ids = entry.get("op_ids", ())
    if not isinstance(op_ids, (tuple, list)):
        raise ValueError("expected XProf op_ids sequence")
    entry = _capture_evidence(dict(capture_mode=capture_mode, perturbation_pct=perturbation_pct), entry)
    name = entry.get("name") or entry.get("hlo_op")
    if not name:
        raise ValueError("missing XProf operation name")
    family = family_fn(name) if family_fn else entry.get("kernel_family") or entry.get("category") or name
    gpu_us = _duration_us(entry)
    offset = _count(entry, "offset_ps", "offsetPs")
    start_us = _number(entry, "start_us")
    if offset is not None:
        start_us = offset / 1e6
    elif start_us is None and (ns := _number(entry, "start_ns")) is not None:
        start_us = ns / 1e3

    read_bytes = _number(entry, "hbm_bytes_read", "read_bytes")
    write_bytes = _number(entry, "hbm_bytes_written", "write_bytes")
    read = _number(entry, "hbm_read_gbs")
    write = _number(entry, "hbm_write_gbs")
    total = _number(entry, "memory_bandwidth_gbs", "dram_bw_gbs")
    # Trillium exports device work and time separately. Event duration
    # can include other activity, so prefer the device interval for rates.
    ps = _number(entry, "device_duration_ps")
    if not ps or ps <= 0:
        ps = gpu_us * 1e6
    model = _count(entry, "model_flops", "modelFlops")
    work = _count(entry, "flops") if (_number(entry, "flops") or 0) > 0 else model or 0
    accessed = _count(entry, "bytes_accessed", "total_bytes_accessed")
    if accessed is None and read_bytes is not None and write_bytes is not None:
        accessed = _count(entry, "hbm_bytes_read", "read_bytes") + _count(entry, "hbm_bytes_written", "write_bytes")
    mxu = _percent(entry, "weighted_tensor_unit_pct", "mxu_pct", "mxu_utilization_pct",
                   "flop_utilization_pct", "tensor_unit_pct")
    peak = _number(entry, "peak_teraflops_per_second")
    derive = ps >= MIN_RATE_DEVICE_DURATION_PS and not _async_marker(name)
    if derive and mxu is None and peak and peak > 0 and work:
        mxu = min(100., 100. * (work / ps) / peak)
    if derive and total is None and accessed is not None:
        rate = (accessed / ps) * 1e3
        total = rate if isfinite(rate) else None
    if read is None and write is None and total is not None:
        if read_bytes is not None and write_bytes is not None and read_bytes + write_bytes > 0:
            read = total * (read_bytes / (read_bytes + write_bytes))
            write = total - read

    eff_ws = int(_number(entry, "working_set_bytes") or 0)
    eff_gws = graph_working_set_bytes or int(_number(entry, "graph_working_set_bytes") or 0)
    eff_flush = int(_number(entry, "flush_bytes") or 0)
    eff_pif = entry.get("per_iter_flush", False)
    extra_metrics = []
    if ps != gpu_us * 1e6:
        extra_metrics.append(("device_duration_ps", ps))
    hbm_peak = _number(entry, "peak_hbm_bw_gigabytes_per_second")
    if hbm_peak and hbm_peak > 0:
        extra_metrics.append(("peak_hbm_bw_gbs", hbm_peak))
        if total is not None:
            extra_metrics.append(("dram_bw_pct", min(100., 100. * total / hbm_peak)))
    for key in ("device_id", "tpu_core_id"):
        val = _number(entry, key)
        if val is not None:
            extra_metrics.append((key, float(val)))

    return normalize_record(
        "tpu_pallas", op_name=name, kernel_family=family, capture_mode=entry["capture_mode"],
        capture_source="xprof",
        granularity=granularity, gpu_us=gpu_us, perturbation_pct=entry.get("perturbation_pct"),
        start_us=start_us, end_us=None if start_us is None else start_us + gpu_us,
        op_ids=tuple(op_ids),
        working_set_bytes=eff_ws, graph_working_set_bytes=eff_gws,
        flush_bytes=eff_flush, per_iter_flush=eff_pif,
        dispatch_count=int(entry.get("occurrences", entry.get("dispatch_count", 1))),
        expected_ops=work, model_flops=model, bytes_accessed=accessed,
        raw_bytes_accessed=_count(entry, "raw_bytes_accessed"),
        bound_by=_bound(entry),
        copy_overhead_pct=_percent(entry, "copy_overhead_pct", "hlo_copy_overhead_pct", "copy_pct"),
        compulsory_read_bytes=int(read_bytes or 0), compulsory_write_bytes=int(write_bytes or 0),
        dram_read_gbs=read, dram_write_gbs=write, dram_bw_gbs=total,
        tensor_unit_pct=mxu,
        alu_f32_pct=_percent(entry, "vpu_utilization_pct"),
        scratchpad_bw_gbs=_number(entry, "vmem_bw_gbs"),
        vmem_spill_gbs=_number(entry, "vmem_spill_gbs"),
        mem_stall_pct=_percent(entry, "dma_stall_pct", "mem_stall_pct"),
        cache_hit_pct=_percent(entry, "cache_hit_pct"),
        cache_limiter_pct=_percent(entry, "cache_limiter_pct"),
        occupancy_pct=_percent(entry, "occupancy_pct"),
        target_occupancy_pct=_percent(entry, "target_occupancy_pct"),
        launch_limiter_pct=_percent(entry, "launch_limiter_pct"),
        mmu_limiter_pct=_percent(entry, "mmu_limiter_pct"),
        l1_hit_pct=_percent(entry, "l1_hit_pct"),
        extra_vendor_metrics=tuple(extra_metrics),
    )


def summarize_sustained_xprof_metrics(records, *, min_duration_us=1., peak_hbm_gbs=None, top_n=10):
    """Duration-weighted leaf-op samples, not wall time of overlapping streams.

    Byte totals and time use the same set of ops with byte counters. MXU
    weighting uses ops with utilization counters. Omit async markers and
    flag and exclude physically impossible bandwidth samples when calibrated.
    """
    if (not isfinite(min_duration_us) or min_duration_us < 0 or top_n < 0
            or peak_hbm_gbs is not None and (not isfinite(peak_hbm_gbs) or peak_hbm_gbs <= 0)):
        raise ValueError("invalid sustained counter window")
    floor = max(min_duration_us, MIN_RATE_DEVICE_DURATION_PS / 1e6)
    count = short = markers = above = total_bytes = 0
    durations, active, bandwidth, mxu = [], [], [], []
    intervals = []
    coverage = {}
    for op in records:
        count += 1
        us = dict(op.extra_vendor_metrics).get("device_duration_ps", op.gpu_us * 1e6) / 1e6
        family = re.search(r"custom[-_]call|pallas|fusion|copy|gather", op.op_name.split("=")[0], re.I)
        family = family.group().lower() if family else "other"

        def account(reason):
            row = coverage.setdefault(reason, {}).setdefault(
                family, dict(count=0, duration_us=0., bytes_accessed=0, raw_bytes_accessed=0))
            row["count"] += 1
            row["duration_us"] += us
            row["bytes_accessed"] += op.bytes_accessed or 0
            row["raw_bytes_accessed"] += op.raw_bytes_accessed or 0

        if us < floor:
            account("sub_floor")
            short += 1
            continue
        if _async_marker(op.op_name):
            account("async")
            markers += 1
            continue
        info = dict(op_name=op.op_name, duration_us=us)
        if op.tensor_unit_pct is not None:
            mxu.append(dict(info, tensor_unit_pct=op.tensor_unit_pct))
        rate = op.dram_bw_gbs
        byte_rate = op.bytes_accessed / (us * 1000) if op.bytes_accessed is not None else None
        if rate is None:
            rate = byte_rate
        if peak_hbm_gbs and max(rate or 0, byte_rate or 0) > peak_hbm_gbs:
            account("above_peak")
            above += 1
            continue
        account("missing" if byte_rate is None else "zero" if not op.bytes_accessed else "active")
        if rate is not None:
            bandwidth.append(dict(info, dram_bw_gbs=rate, bytes_accessed=op.bytes_accessed))
        if byte_rate is not None:
            total_bytes += op.bytes_accessed
            durations.append(us)
            if op.bytes_accessed > 0:
                active.append(us)
                if op.start_us is not None:
                    intervals.append((op.start_us, op.start_us + us))
    duration = fsum(durations)
    active_us = fsum(active)
    # Leaf duration sums can double-count simultaneous cores. For duty, use
    # the interval union and only a lower bound for leaves without timestamps.
    covered = 0.
    end = -float("inf")
    for start, stop in sorted(intervals):
        covered += max(0., stop-max(start, end))
        end = max(end, stop)
    leaf_active_us = max(covered, max(active)) if active else None
    mxu_us = fsum(x["duration_us"] for x in mxu)
    bandwidth.sort(key=lambda x: -x["dram_bw_gbs"])
    mxu.sort(key=lambda x: -x["tensor_unit_pct"])
    return dict(op_count=count, filtered_sub_floor_count=short, filtered_async_count=markers,
                above_peak_count=above, byte_coverage=coverage, min_duration_us=floor, total_duration_us=duration,
                total_bytes_accessed=total_bytes, leaf_active_us=leaf_active_us,
                sustained_dram_bw_gbs=total_bytes / (duration * 1000) if duration else None,
                leaf_active_dram_bw_gbs=total_bytes / (active_us * 1000) if active_us else None,
                duration_filtered_peak_dram_bw_gbs=bandwidth[0]["dram_bw_gbs"] if bandwidth else None,
                weighted_tensor_unit_pct=fsum(x["duration_us"] * x["tensor_unit_pct"]
                                              for x in mxu) / mxu_us if mxu else None,
                max_tensor_unit_pct=mxu[0]["tensor_unit_pct"] if mxu else None,
                top_bw_ops=bandwidth[:top_n], top_mxu_ops=mxu[:top_n])


def extract_xprof_anchors(records=(), *, group_id=None):
    """Collapse trace summaries to at most one weak observation per group and metric."""
    if isinstance(records, Mapping):
        records = (records,)
    groups = defaultdict(list)
    for row in records:
        group = row.get("group_id", group_id or row.get("workload"))
        if not group:
            continue
        duty = _number(row, "duty_cycle")
        if duty is None:
            active, wall = _number(row, "leaf_active_us"), _number(row, "wall_us")
            if wall is None:
                wall = 1000 * (_number(row, "wall_dev_ms") or 0) * row.get("profile_iters", 1)
            overhead = _number(row, "copy_overhead")
            if overhead is None:
                overhead = (_number(row, "copy_overhead_pct") or 0)/100
            if active is None or wall <= 0 or overhead < 0:
                continue
            duty = active / (wall * (1 + overhead))
        if duty <= 0:
            continue
        duty = min(1., max(0., duty))
        for metric, value in (
                ("sustained_dram_bw_gbs", _number(row, "sustained_dram_bw_gbs")),
                ("weighted_tensor_unit_pct", _percent(row, "weighted_tensor_unit_pct", "mxu_pct"))):
            if value and value > 0:
                groups[group, metric].append((value, duty))
    result = []
    for (group, metric), values in sorted(groups.items()):
        duty = fsum(d for _, d in values) / len(values)
        value = fsum(v for v, _ in values) / len(values)
        result.append(dict(group_id=group, metric=metric, value=value, duty_cycle=duty,
                           weight=.03 * min(1., duty**4), tier="tier1_diagnostic",
                           diagnostic_only=True, **{metric: value}))
    return tuple(result)


def sku_calibration_summary(capture, *, workload, device, wall_dev_ms, logical_bytes_per_step,
                            peak_hbm_gbs=None, min_duration_us=1., profile_iters=1):
    """Keep fenced per-step logical traffic separate from XSpace leaf estimates.

    Host overhead is the profiler's wait share, which can include explicit
    benchmark fences. Raw/filtered byte counts may include overlapping ops.
    """
    if (not isfinite(wall_dev_ms) or wall_dev_ms <= 0 or logical_bytes_per_step < 0
            or not isfinite(logical_bytes_per_step) or profile_iters < 1):
        raise ValueError("invalid calibration interval or traffic")
    metrics = summarize_sustained_xprof_metrics(capture["records"], peak_hbm_gbs=peak_hbm_gbs,
                                                min_duration_us=min_duration_us)
    # Both *_us fields span the entire capture. wall_dev_ms is per step.
    return dict(workload=workload, device=device, wall_dev_ms=wall_dev_ms,
                wall_us=1000*wall_dev_ms*profile_iters,
                logical_bytes_per_step=logical_bytes_per_step,
                logical_bw_gbs=logical_bytes_per_step / (wall_dev_ms * 1e6),
                profile_iters=profile_iters, leaf_bytes_per_step=metrics["total_bytes_accessed"]/profile_iters,
                host_dispatch_overhead_pct=capture.get("host_stall_summary", {}).get("host_dispatch_overhead_pct"),
                trace_dir_wiped=capture["trace_dir_wiped"], **metrics)


def _metadata(table, item):
    key = item.get("metadata_id", item.get("metadataId"))
    return table.get(str(key), table.get(key, {}))


def _stat_values(fields, stats):
    if isinstance(fields, Mapping):
        return fields
    values = {}
    for stat in fields:
        key = stat.get("name") or _metadata(stats, stat).get("name")
        for field, value in stat.items():
            if key and (field == "value" or field.endswith(("_value", "Value"))):
                if field in ("refValue", "ref_value"):
                    value = stats.get(str(value), stats.get(value, {})).get("name")
                values[key] = value
                break
    return values


def _events(plane):
    """Resolve per-plane metadata IDs in decoded XSpace protobuf JSON."""
    names = plane.get("event_metadata", plane.get("eventMetadata", {}))
    stats = plane.get("stat_metadata", plane.get("statMetadata", {}))
    # Device limits may be shared by all events on a plane.
    limits = _stat_values(plane.get("stats", ()), stats)
    peaks = {k: limits[k] for k in ("peak_teraflops_per_second", "peak_hbm_bw_gigabytes_per_second")
             if k in limits}
    plane_name = str(plane.get("name", ""))
    plane_core = None
    if plane_name.lower().startswith("/device:tpu:"):
        suffix = plane_name.rsplit(":", 1)[-1]
        if suffix.isdigit():
            plane_core = int(suffix)
    for line in plane.get("lines", [plane]):
        for event in line.get("events", ()):
            row = {**peaks, **event}
            # XLine offsets are relative to the line's timestamp. Keep integer
            # picoseconds until the common plane origin has been subtracted.
            offset = _count(event, "offset_ps", "offsetPs")
            if offset is not None:
                stamp = _count(line, "timestamp_ns", "timestampNs") or 0
                row["offset_ps"] = stamp * 1000 + offset
            row.setdefault("name", _metadata(names, event).get("name"))
            if plane_core is not None:
                row.setdefault("tpu_core_id", plane_core)
            row.update(_stat_values(row.pop("stats", ()), stats))
            # Skip instantaneous markers, accepting device-only timed ops.
            dur = _number(row, "duration_ps", "durationPs", "duration_ns", "durationNs",
                          "self_time_us", "selfTimeUs", "total_time_us", "totalTimeUs",
                          "duration_us", "gpu_us")
            if (dur or 0) <= 0 and (_number(row, "device_duration_ps") or 0) <= 0:
                continue
            if row.get("name") or row.get("hlo_op"):
                yield _capture_evidence(line, row)


def _ops(node):
    if isinstance(node, list):
        for item in node:
            yield from _ops(item)
    elif isinstance(node, Mapping):
        if str(node.get("name", "")).lower().startswith(("/host:", "/device:cpu")):
            return
        for key in ("ops", "hlo_ops", "by_program", "xspace", "planes", "op_profile"):
            if key in node:
                nested = node[key]
                if key == "by_program" and isinstance(nested, Mapping):
                    nested = list(nested.values())
                for row in _ops(nested):
                    yield _capture_evidence(node, row)
                return
        if "lines" in node or "events" in node:
            for row in _events(node):
                yield _capture_evidence(node, row)
        elif node.get("name") or node.get("hlo_op"):
            yield node
        else:
            # Some exports key each op by its HLO name.
            for name, op in node.items():
                if isinstance(op, Mapping):
                    yield _capture_evidence(node, {"name": name, **op})
    else:
        raise ValueError("expected XProf operation mapping or list")


def extract_host_stall_summary(planes):
    """Sum host event durations, including overlaps. Waits are identified by name."""
    names = []
    count = 0
    total = stalled = 0.
    for plane in planes:
        if not plane.get("name", "").lower().startswith("/host:"):
            continue
        names.append(plane["name"])
        for event in _events(plane):
            duration = _duration_us(event)
            count += 1
            total += duration
            name = event.get("name") or event["hlo_op"]
            if re.search(r"wait|stall|block|synchroniz|(?:^|\W)sync\b", name, re.I):
                stalled += duration
    return dict(host_total_us=total, host_event_count=count, host_stall_us=stalled,
                host_dispatch_overhead_pct=100 * stalled / total if total else None,
                planes=names)


def _with_copy_overhead(records):
    """Estimate layout copy share of leaf time, excluding overlapping DMA markers."""
    leaves = []
    copies = []
    for i, record in enumerate(records):
        name = record.op_name.strip().lower()
        if name.startswith(("jit_", "selkie_profile")) or re.search(
                r"(?:^%?|=\s*.*\s)(?:copy|slice|async)-(?:start|done)\b", name):
            continue
        leaves.append(i)
        if "=" in name:
            # Layouts may contain their own parentheses, e.g. {1,0:T(8,128)}.
            rhs = re.sub(r"\{[^{}]*\}", " ", name.partition("=")[2])
            opcode = re.search(r"(?:^|[\s\]\)])([\w-]+)\s*\(", rhs)
            is_copy = opcode is not None and opcode.group(1) == "copy"
        else:
            is_copy = re.fullmatch(r"%?copy(?:\.\d+)?", name) is not None
        if is_copy:
            copies.append(record.gpu_us)
    if copies and len(leaves) > 1:
        pct = 100 * (fsum(copies) / fsum(records[i].gpu_us for i in leaves))
        for i in leaves:
            if records[i].copy_overhead_pct is None:
                records[i] = replace(records[i], copy_overhead_pct=pct)
    return records


def deduplicate_xprof_events(entries: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Keep distinct timed leaves per core and all rows lacking offset evidence."""
    by_core = defaultdict(list)
    dropped, seen = set(), set()
    for i, row in enumerate(entries):
        start = _count(row, "offset_ps", "offsetPs")
        if start is None:
            continue
        duration = _count(row, "duration_ps", "durationPs") or round(_duration_us(row) * 1e6)
        name = row.get("name") or row.get("hlo_op")
        core = _count(row, "tpu_core_id")
        key = core, name, start, duration
        if key in seen:
            dropped.add(i)
            continue
        seen.add(key)
        wrapper = str(name).strip().lower().startswith(("jit_", "selkie_profile"))
        by_core[core].append((start, start + duration, i, wrapper))

    for intervals in by_core.values():
        # Prefix maxima answer whether any non-wrapper intersects a named wrapper.
        starts, ends = [], []
        for start, end, _, wrapper in sorted(intervals):
            if not wrapper:
                starts.append(start)
                ends.append(max(ends[-1], end) if ends else end)
        # Scan from latest start, shortest first on ties. A smaller enclosed
        # interval proves the enclosing row represents another level of the trace.
        min_end = None
        for start, end, i, wrapper in sorted(intervals, key=lambda r: (-r[0], r[1])):
            if wrapper:
                j = bisect_left(starts, end)
                if j and ends[j - 1] > start:
                    dropped.add(i)
                    continue
            if min_end is not None and min_end <= end and (min_end < end or min_start > start):
                dropped.add(i)
            elif min_end is None or end < min_end:
                min_end, min_start = end, start
    return [row for i, row in enumerate(entries) if i not in dropped]


def xprof_non_overlapping_us(records: Sequence[KernelCounterRecord]) -> float:
    """Sum interval unions independently per core. Untimed summaries contribute once each."""
    by_core = defaultdict(list)
    durations = []
    for record in records:
        if record.start_us is None:
            durations.append(record.gpu_us)
        else:
            core = dict(record.extra_vendor_metrics).get("tpu_core_id")
            by_core[core].append((record.start_us, record.end_us))
    for intervals in by_core.values():
        previous = 0.
        for start, end in sorted(intervals):
            if end > previous:
                durations.append(end - max(previous, start))
                previous = end
    return fsum(durations)


def parse_xprof_trace(
    payload: str | Mapping[str, Any], *, capture_mode: CaptureMode = "in_situ_whole_graph",
    granularity: CounterGranularity = "family", perturbation_pct: float | None = None,
    graph_working_set_bytes: int = 0, family_fn=None, deduplicate_overlaps: bool = True,
) -> list[KernelCounterRecord]:
    """Read a JSON document or an already decoded profile, without initializing JAX."""
    root = json.loads(payload) if isinstance(payload, str) else payload
    entries = list(_ops(root))
    # Keep inter-core skew in a shared capture. Subtract integer timestamps
    # before converting to microseconds to preserve sub-microsecond events.
    origin = min((offset for entry in entries
                  if (offset := _count(entry, "offset_ps", "offsetPs")) is not None), default=0)
    if deduplicate_overlaps:
        entries = deduplicate_xprof_events(entries)
    for i, entry in enumerate(entries):
        offset = _count(entry, "offset_ps", "offsetPs")
        if offset is not None:
            entries[i] = dict(entry, offset_ps=offset - origin)
    return _with_copy_overhead([
        normalize_xprof_op(
            entry, capture_mode=capture_mode, granularity=granularity, family_fn=family_fn,
            perturbation_pct=perturbation_pct, graph_working_set_bytes=graph_working_set_bytes,
        )
        for entry in entries
    ])


def xprof_to_counter_samples(
    records, *, sku: SkuFingerprint, kernel_class: str = "xprof", group_id: str = "xprof",
    candidate_id: str | None = None, memory_analysis=None, cost_analysis=None,
    diagnostic_only: bool = True,
) -> list[CounterSample]:
    samples = []
    for record in records:
        attrs = dict(tpu_core_id=dict(record.extra_vendor_metrics).get("tpu_core_id"),
                     start_us=record.start_us, end_us=record.end_us,
                     memory_analysis=memory_analysis, cost_analysis=cost_analysis)
        samples.append(CounterSample(
            "tier1_diagnostic",
            sku, kernel_class, group_id, candidate_id or record.op_name,
            duration_us=record.gpu_us, perturbation_pct=record.perturbation_pct,
            diagnostic_only=True, static_attrs=attrs, record=record,
        ))
    return samples


def tpu_compiled_sample(
    *, sku: SkuFingerprint, kernel_class: str, group_id: str, candidate_id: str, duration_us: float,
    memory_analysis: Mapping[str, Any] | None = None, cost_analysis: Mapping[str, Any] | None = None,
    raw_us: Sequence[float] = (), perturbation_pct: float | None = 0.0,
    anchor_drift_pct: float | None = None, parity_ok: bool | None = None,
    static_attrs: Mapping[str, Any] | None = None,
) -> CounterSample:
    """Attach compiler analyses to unprofiled, buffer-rotated device timing."""
    if sku.vendor != "google":
        raise SkuFingerprintMismatch("TPU timings require a Google SKU")
    raw_us = tuple(raw_us)
    return CounterSample(
        "tier0_calibration", sku, kernel_class, group_id, candidate_id,
        duration_us=duration_us, raw_us=raw_us, perturbation_pct=perturbation_pct,
        anchor_drift_pct=anchor_drift_pct, parity_ok=parity_ok,
        static_attrs=dict(static_attrs or {}, memory_analysis=memory_analysis, cost_analysis=cost_analysis),
        **timing_quality(raw_us),
    )


def _varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        if pos >= len(data):
            raise ValueError("truncated XSpace varint")
        byte = data[pos]
        pos += 1
        if shift == 63 and byte > 1:
            raise ValueError("oversize XSpace varint")
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("invalid XSpace varint")


def _fields(data):
    """Read proto3 field numbers, wire types and bounded values (no groups)."""
    pos = 0
    while pos < len(data):
        tag, pos = _varint(data, pos)
        number, wire = divmod(tag, 8)
        if not 0 < number < 1 << 29 or wire not in (0, 1, 2, 5):
            raise ValueError("invalid XSpace protobuf tag")
        if wire == 0:
            value, pos = _varint(data, pos)
        else:
            if wire == 2:
                size, pos = _varint(data, pos)
            else:
                size = 8 if wire == 1 else 4
            if size > len(data) - pos:
                raise ValueError("truncated XSpace field")
            value = data[pos:pos + size]
            pos += size
        yield number, wire, value


def _signed(value):
    return value if value < 1 << 63 else value - (1 << 64)


def _text(value):
    return bytes(value).decode("utf-8", errors="replace")


def _stat(data):
    stat = {"metadata_id": 0}
    for field, wire, value in _fields(data):
        if wire == 0 and field == 1:
            stat["metadata_id"] = _signed(value)
        elif wire == 1 and field == 2:
            stat["double_value"], = struct.unpack("<d", value)
        elif wire == 0 and field == 3:
            stat["uint64_value"] = value
        elif wire == 0 and field == 4:
            stat["int64_value"] = _signed(value)
        elif wire == 2 and field == 5:
            stat["str_value"] = _text(value)
        elif wire == 2 and field == 6:
            stat["bytes_value"] = bytes(value)
        elif wire == 0 and field == 7:
            stat["ref_value"] = value
    return stat


def _event(data):
    event = {"metadata_id": 0, "stats": []}
    for field, wire, value in _fields(data):
        if wire == 0 and field in (1, 2, 3, 5):
            key = {1: "metadata_id", 2: "offset_ps", 3: "duration_ps", 5: "occurrences"}[field]
            event[key] = _signed(value)
        elif field == 4 and wire == 2:
            event["stats"].append(_stat(value))
    return event


def _line(data):
    line = {"events": []}
    for field, wire, value in _fields(data):
        if wire == 0 and field in (1, 3, 9):
            line[{1: "id", 3: "timestamp_ns", 9: "duration_ps"}[field]] = _signed(value)
        elif field == 2 and wire == 2:
            line["name"] = _text(value)
        elif field == 4 and wire == 2:
            line["events"].append(_event(value))
    return line


def _metadata_entry(data, event):
    key, meta = 0, {}
    for field, wire, value in _fields(data):
        if field == 1 and wire == 0:
            key = _signed(value)
        elif field == 2 and wire == 2:
            for num, kind, item in _fields(value):
                if num == 1 and kind == 0:
                    meta["id"] = _signed(item)
                elif num == 2 and kind == 2:
                    meta["name"] = _text(item)
                elif event and num == 5 and kind == 2:
                    meta.setdefault("stats", []).append(_stat(item))
    return str(key), meta


def _plane(data):
    plane = dict(name="", lines=[], event_metadata={}, stat_metadata={})
    for field, wire, value in _fields(data):
        if field == 1 and wire == 0:
            plane["id"] = _signed(value)
        elif field == 2 and wire == 2:
            plane["name"] = _text(value)
        elif field == 3 and wire == 2:
            plane["lines"].append(_line(value))
        elif field in (4, 5) and wire == 2:
            table = plane["event_metadata" if field == 4 else "stat_metadata"]
            key, meta = _metadata_entry(value, field == 4)
            table[key] = meta
        elif field == 6 and wire == 2:
            plane.setdefault("stats", []).append(_stat(value))
    # XLA can share static op stats across many occurrences of the same event.
    for line in plane["lines"]:
        for event in line["events"]:
            shared = _metadata(plane["event_metadata"], event).get("stats")
            if shared:
                event["stats"][:0] = shared
    return plane


def decode_xspace_pb(data: bytes) -> dict:
    """Decode profiler/xplane.proto fields used by parse_xprof_trace, without protobuf."""
    planes, errors = [], []
    for field, wire, value in _fields(memoryview(data)):
        if field == 1 and wire == 2:
            planes.append(_plane(value))
        elif field == 2 and wire == 2:
            errors.append(_text(value))
    return {"planes": planes, "errors": errors}


def capture_live_xprof_trace(
    fn, *args, trace_root="/dev/shm", op_name=None, capture_mode="in_situ_whole_graph",
    warmup_iters=1, profile_iters=3, perturbation_pct: float | None = None, buffer_rotation_fn=None, include_metadata=False,
) -> dict:
    """Fence each call, retain only TPU counter records, and remove all raw traces."""
    _require_platform()
    root = Path(trace_root)
    ram = Path("/dev/shm")
    if (not root.is_relative_to(ram) or ".." in root.parts or root.resolve() != root
            or not root.is_dir() or root.stat().st_dev != ram.stat().st_dev):
        raise ValueError("trace_root must be a directory under /dev/shm")
    if warmup_iters < 0 or profile_iters < 1:
        raise ValueError("expected nonnegative warmup_iters and positive profile_iters")
    import jax

    directory = Path(tempfile.mkdtemp(dir=root, prefix="selkie_xprof_"))
    planes, records, errors = [], [], []
    metadata = []
    host_planes = []
    non_overlapping_us = {}
    total_bytes = 0
    tpu_found = False
    try:
        directory.chmod(0o700)
        for _ in range(warmup_iters):
            jax.block_until_ready(fn(*args))
        jax.profiler.start_trace(str(directory))
        try:
            for _ in range(profile_iters):
                if buffer_rotation_fn is not None:
                    buffer_rotation_fn()
                with jax.profiler.TraceAnnotation(op_name or "selkie_profile"):
                    jax.block_until_ready(fn(*args))
        finally:
            jax.profiler.stop_trace()
        files = sorted(directory.rglob("*.xplane.pb"))
        for path in files:
            if path.resolve() != path or not path.is_file():
                raise ValueError("unexpected XSpace trace path")
            data = path.read_bytes()
            total_bytes += len(data)
            space = decode_xspace_pb(data)
            errors.extend(space["errors"])
            if errors:
                raise RuntimeError(f"XSpace profiler errors: {errors}")
            for plane in space["planes"]:
                name = plane["name"]
                planes.append(name)
                if include_metadata:
                    metadata.append(dict(plane=name, **{
                        key: sorted({item["name"] for item in plane[key].values() if "name" in item})
                        for key in ("event_metadata", "stat_metadata")
                    }))
                if name.lower().startswith("/host:"):
                    host_planes.append(plane)
                if name.lower().startswith("/device:tpu:"):
                    tpu_found = True
                    rows = parse_xprof_trace(plane, capture_mode=capture_mode,
                                             perturbation_pct=perturbation_pct, deduplicate_overlaps=True)
                    non_overlapping_us[name] = non_overlapping_us.get(name, 0.) + xprof_non_overlapping_us(rows)
                    records.extend(rows)
    finally:
        shutil.rmtree(directory)
        if os.path.lexists(directory):
            raise RuntimeError("failed to remove profiler traces")
    return dict(trace_dir_wiped=True, xplane_files=len(files), xplane_bytes=total_bytes,
                planes=planes, records=records, errors=errors, tpu_plane_found=tpu_found,
                tier="tier1_diagnostic", diagnostic_only=True, capture_mode=capture_mode,
                buffer_rotated=buffer_rotation_fn is not None, perturbation_pct=perturbation_pct,
                non_overlapping_us=non_overlapping_us,
                host_stall_summary=extract_host_stall_summary(host_planes),
                **({"metadata": metadata} if include_metadata else {}))
