"""Offline Nsight Compute and CUPTI counter ingestion. No CUDA installation required."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
import io
import json
import math
import re
from typing import Any

from ...counters import (CAPTURE_MODES, CaptureMode, GIB_TO_GB, KernelCounterRecord,
                         extract_hw_knowledge, normalize_record, timing_quality)
from ...target import CounterSample, SkuFingerprint

__all__ = ("parse_ncu_csv", "parse_ncu_json", "parse_cupti_records", "cuda_record_to_counter_sample")

_TIME_US = {"ns": .001, "us": 1., "ms": 1e3, "s": 1e6}
_BW_GBS = {
    "b/s": 1e-9, "kb/s": 1e-6, "mb/s": 1e-3, "gb/s": 1., "tb/s": 1e3,
    "kib/s": 1024e-9, "mib/s": 1048576e-9, "gib/s": GIB_TO_GB, "tib/s": 1024 * GIB_TO_GB,
}
_ACTIVE = ".avg.pct_of_peak_sustained_active"
_LOCAL = "l1tex__t_bytes_pipe_lsu_mem_local_op_"
_SHARED = "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_"


def _unit(raw):
    unit = str(raw or "").strip().lower().replace("µ", "u").replace("μ", "u")
    unit = unit.replace(" ", "").replace("bytes", "b").replace("byte", "b")
    return unit.replace("seconds", "s").replace("second", "s").replace("sec", "s")


def _metric(raw, unit=""):
    if isinstance(raw, Mapping):
        unit = raw.get("unit") or raw.get("Metric Unit") or raw.get("metric_unit") or unit
        raw = raw.get("value", raw.get("Metric Value", raw.get("metric_value", raw.get("mean"))))
    if raw is None:
        return None, ""
    token = str(raw).strip().replace(",", "")
    if token.lower() in ("", "-", "--", "n/a", "na", "nan", "none", "not available"):
        return None, ""
    match = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?)\s*(.*)", token)
    if not match:
        raise ValueError(f"invalid counter value {raw!r}")
    value = float(match[1])
    return (value if math.isfinite(value) else None), _unit(unit or match[2])


def _dims(value):
    if isinstance(value, Mapping):
        value = [value.get(axis, 1) for axis in "xyz"]
    if isinstance(value, (tuple, list)):
        parts = tuple(map(int, value))
    else:
        parts = tuple(map(int, re.findall(r"-?\d+", str(value or ""))))
    if len(parts) > 3 or any(n <= 0 for n in parts):
        raise ValueError(f"invalid launch dimensions {value!r}")
    return parts + (1,) * (3 - len(parts))


def _boolean(value):
    if type(value) is bool:
        return value
    token = str(value).strip().lower()
    if token not in ("true", "false", "1", "0"):
        raise ValueError("expected boolean flush evidence")
    return token in ("true", "1")


def _op_ids(row):
    if "op_ids" in row:
        ids = row["op_ids"]
        if not isinstance(ids, (list, tuple)):
            raise ValueError("expected an array of operation IDs")
        if ids:
            return tuple(ids)
    if "op_id" in row:
        return (row["op_id"],)
    for key in ("ID", "id", "launch_id", "correlation_id", "correlationId"):
        if row.get(key) not in (None, ""):
            scope = (row.get("Process ID", row.get("process_id", "")),
                     row.get("Context", row.get("context_id", "")),
                     row.get("Stream", row.get("stream_id", "")))
            if not any(str(part) for part in scope):
                return (str(row[key]),)
            return ("/".join(map(str, (*scope, row[key]))),)
    return ()


_PROVENANCE = ("capture_mode", "per_iter_flush", "flush_bytes", "cache_control", "cache_control_all",
               "working_set_bytes", "graph_working_set_bytes", "perturbation_pct")


def _capture_rows(payload):
    if isinstance(payload, Mapping):
        containers = [k for k in ("kernels", "records", "results", "rows", "activities") if k in payload]
        if not containers:
            return [payload]
        if len(containers) > 1:
            raise ValueError("ambiguous CUDA capture container")
        rows = payload[containers[0]]
        evidence = {key: payload[key] for key in _PROVENANCE if key in payload}
    else:
        rows, evidence = payload, {}
    if not isinstance(rows, (list, tuple)) or any(not isinstance(row, Mapping) for row in rows):
        raise ValueError("expected an array of CUDA capture records")
    if not evidence:
        return rows
    return [_merge_evidence(row, evidence) for row in rows]


def _worst_perturbation(*values):
    return max((float(v) for v in values if v is not None), key=abs, default=None)


def _merge_evidence(row, evidence):
    merged = {**row}
    for key, value in evidence.items():
        if key in ("per_iter_flush", "cache_control_all"):
            value = _boolean(value)
            if key in row:
                merged[key] = _boolean(row[key])
        if key == "perturbation_pct":
            value = _worst_perturbation(value, row.get(key))
        elif key in merged and merged[key] != value:
            raise ValueError(f"conflicting CUDA capture evidence for {key}")
        merged[key] = value
    return merged


def _rows(rows):
    """Combine vertical metrics only within a process, context, stream and launch."""
    groups = {}
    for row in rows:
        metric = row.get("Metric Name") or row.get("metric_name")
        if not metric:
            yield row
            continue
        key = (_op_ids(row), *(row.get(k) for k in (
            "Device", "Device ID", "device_id", "deviceId",
            "Process ID", "Context", "Stream", "ID", "id", "Kernel Name", "kernel_name", "name",
        )))
        if key not in groups:
            groups[key] = {**row, "metrics": {}}
        else:
            groups[key] = _merge_evidence(groups[key], {k: row[k] for k in _PROVENANCE if k in row})
        groups[key]["metrics"][metric] = {
            "value": row.get("Metric Value", row.get("metric_value")),
            "unit": row.get("Metric Unit", row.get("metric_unit")),
        }
    yield from groups.values()


def _csv_rows(csv_text):
    header = units = None
    for cells in csv.reader(io.StringIO(csv_text.lstrip("\ufeff")), skipinitialspace=True):
        if not cells or cells[0].startswith("=="):
            continue
        if any(key in cells for key in ("Kernel Name", "kernel_name", "Metric Name", "Kernel")):
            header = []
            units = {}
            for cell in cells:
                key, bracket, unit = cell.strip().partition(" [")
                if bracket and unit.endswith("]"):
                    units[key] = unit[:-1]
                header.append(key)
            continue
        if not header or len(cells) != len(header):
            continue
        row = dict(zip(header, cells))
        # Raw pages put metric units on the line immediately below the header.
        if not any(row.get(k) for k in ("Kernel Name", "kernel_name", "Kernel", "Metric Name")):
            units.update({key: value for key, value in row.items() if value})
            continue
        row["units"] = units
        yield row


def _sum_known(a, b):
    return None if a is None or b is None else a + b


_LAUNCH_FIELDS = frozenset({
    "name", "kernel", "kernel_name", "Kernel", "Kernel Name", "op_name", "kernel_family",
    "Device", "Device ID", "deviceId", "device_id", "ID", "id", "Process ID", "Context", "Stream",
    "op_id", "op_ids", "process_id", "context_id", "stream_id", "launch_id", "correlationId",
    "correlation_id", "Metric Name", "Metric Unit", "Metric Value", "metric_name", "metric_unit",
    "metric_value", "Grid Size", "Block Size", "block", "grid_size", "block_size", "grid", "threads",
    "start", "end", "start_ns", "end_ns", "gpu__time_duration.sum", "duration_us", "duration_ns",
    "duration_ms", "duration", "Duration", "gpu_us", "extra_vendor_metrics", *_PROVENANCE,
})


def _raw_metrics(values, metadata):
    for key, raw in values.items():
        if key in _LAUNCH_FIELDS or key in metadata or key in ("metrics", "units", "metric_units", "counters"):
            continue
        if isinstance(raw, Mapping):
            raw = raw.get("value", raw.get("Metric Value", raw.get("metric_value", raw.get("mean"))))
        if isinstance(raw, str):
            # Keep text labels intact, including labels that start with a digit.
            token = raw.strip().replace(",", "")
            if re.fullmatch(r"[+-]?\d+", token):
                raw = int(token)
            elif re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?\s*%?", token):
                raw = float(token.removesuffix("%"))
        if type(raw) in (int, float, bool, str):
            yield key, raw


def _record(row, *, capture_mode, per_iter_flush, flush_bytes, working_set_bytes,
            graph_working_set_bytes, perturbation_pct: float | None = None, family_fn,
            manifest=None, passive_cupti=False, raw_json=False):
    name = (row.get("Kernel Name") or row.get("kernel_name") or row.get("Kernel")
            or row.get("name") or row.get("op_name") or row.get("kernel"))
    if not name:
        raise ValueError("missing kernel name")
    if "counters" in row and not isinstance(row["counters"], Mapping):
        raise ValueError("expected a CUDA counter mapping")
    metrics = row.get("metrics", row.get("counters", {}))
    if isinstance(metrics, list):
        if not all(isinstance(m, Mapping) for m in metrics):
            raise ValueError("expected CUDA metric objects")
        metrics = {m.get("name") or m.get("Metric Name") or m.get("metric_name"): m for m in metrics}
    if not isinstance(metrics, Mapping):
        raise ValueError("expected a CUDA metrics mapping or array")
    extras = row.get("extra_vendor_metrics", ())
    if not isinstance(extras, (Mapping, tuple, list)):
        raise ValueError("expected CUDA vendor metric pairs")
    values = {**dict(extras), **row, **metrics}
    entry = manifest.get(name, {}) if manifest is not None else {}
    if not isinstance(entry, Mapping):
        raise ValueError(f"expected a metadata mapping for {name}")

    # Only fill missing fields from the manifest. KernelCounterRecord checks types and bounds.
    metadata = {}
    counts = ("compulsory_read_bytes", "compulsory_write_bytes", "expected_ops",
              "partials_bytes", "dispatch_count")
    for key in (*counts, "launch_limiter_pct", "mmu_limiter_pct", "empty_tg_fraction",
                "has_loop_carried_accum"):
        if passive_cupti and key in ("launch_limiter_pct", "mmu_limiter_pct"):
            continue
        if key not in values:
            if key in entry:
                metadata[key] = entry[key]
            continue
        raw = values[key]
        if isinstance(raw, Mapping):
            raw = raw.get("value", raw.get("Metric Value", raw.get("metric_value", raw.get("mean"))))
        if raw is None or not isinstance(raw, (int, float, str)):
            raise ValueError(f"invalid {key} for {name}")
        if isinstance(raw, str):
            token = raw.strip()
            try:
                if key == "has_loop_carried_accum":
                    raw = _boolean(token)
                elif key in counts:
                    if re.fullmatch(r"\d{1,3}(,\d{3})+", token):
                        token = token.replace(",", "")
                    raw = int(token)
                else:
                    raw = float(token.removesuffix("%") if key.endswith("_pct") else token)
            except ValueError as exc:
                raise ValueError(f"invalid {key} for {name}") from exc
        metadata[key] = raw

    units = row.get("units", row.get("metric_units", {}))
    if not isinstance(units, Mapping):
        raise ValueError("expected a CUDA units mapping")

    def get(*keys):
        for key in keys:
            value, unit = _metric(values.get(key), units.get(key))
            if value is not None:
                return value, unit
        return None, ""

    def pct(*keys):
        value, unit = get(*keys)
        if value is None or unit in ("block", "blocks", "warps", "warp"):
            return None
        if not -.001 <= value <= 100.001:
            raise ValueError(f"out-of-range percentage for {keys[0]}")
        return max(0., min(100., value))

    def bandwidth(*keys):
        for key in keys:
            value, unit = get(key)
            if value is None:
                continue
            if not unit:
                unit = "gb/s" if key.endswith("_gbs") else "b/s"
            if unit not in _BW_GBS:
                raise ValueError(f"unsupported bandwidth unit {unit!r} for {key}")
            return value * _BW_GBS[unit]
        return None

    for key, default in (("gpu__time_duration.sum", "ns"), ("gpu_us", "us"),
                         ("duration_us", "us"), ("duration_ns", "ns"), ("duration_ms", "ms"),
                         ("duration", "ns"), ("Duration", "ns")):
        duration, unit = get(key)
        if duration is not None:
            if unit and unit not in _TIME_US:
                raise ValueError(f"unsupported time unit {unit!r}")
            gpu_us = duration * _TIME_US[unit or default]
            break
    else:
        start = row.get("start_ns", row.get("start"))
        end = row.get("end_ns", row.get("end"))
        if start is None or end is None:
            raise ValueError(f"missing GPU duration for {name}")
        gpu_us = (int(end) - int(start)) / 1000.
    if gpu_us <= 0 or not math.isfinite(gpu_us):
        raise ValueError(f"invalid GPU duration for {name}")

    def shared(op):
        key = _SHARED + op + ".sum"
        rate, unit = get(key + ".per_second")
        if rate is not None:
            if unit in _BW_GBS:
                return bandwidth(key + ".per_second")
            if unit not in ("", "wavefront/s", "wavefronts/s"):
                raise ValueError(f"unsupported shared wavefront rate {unit!r}")
        else:
            count, _ = get(key)
            if count is None:
                return None
            rate = count * 1e6 / gpu_us
        # A wavefront occupies 32 four-byte banks. This is serviced capacity,
        # not useful payload when lanes are masked or accesses conflict.
        return rate * 128e-9

    spill = bandwidth("local_memory_spill_gbs", "combined_spill_gbs")
    if spill is None:
        spill = _sum_known(bandwidth(_LOCAL + "ld.sum.per_second"),
                           bandwidth(_LOCAL + "st.sum.per_second"))
    scratch = bandwidth("scratchpad_bw_gbs")
    if scratch is None:
        scratch = _sum_known(shared("ld"), shared("st"))

    def pipe(kind, alias):
        key = f"sm__pipe_{kind}_cycles_active"
        return pct(key + _ACTIVE, key + ".avg.pct_of_peak_sustained_elapsed", alias)

    def dram(direction):
        key = f"dram__bytes_{direction}.sum"
        rate = bandwidth(key + ".per_second", f"dram_{direction}_gbs")
        count, unit = get(key)
        if count is None:
            return rate
        if unit and unit != "b":
            if unit + "/s" not in _BW_GBS:
                raise ValueError(f"unsupported byte count unit {unit!r} for {key}")
            count *= _BW_GBS[unit + "/s"] * 1e9
        if count < 0:
            raise ValueError(f"negative byte count for {key}")
        # Preserve the legacy raw JSON mapping when it already contains unscaled
        # integer byte counts. CSV always carries the normalized aliases.
        if not raw_json or unit or manifest is not None or type(extra_vendor.get(key)) is not int:
            extra_vendor[f"dram_{direction}_bytes"] = round(count)
        return rate if rate is not None else count / (gpu_us * 1e3)

    def count(*keys):
        value, _ = get(*keys)
        if value is None:
            return None
        if value < 0:
            raise ValueError(f"negative count for {keys[0]}")
        return int(value)

    row_mode = row.get("capture_mode")
    if row_mode is not None and row_mode not in CAPTURE_MODES:
        raise ValueError("invalid CUDA capture mode")
    eff_mode = capture_mode
    if row_mode == "hot_isolated_invalid" or capture_mode == "hot_isolated_invalid":
        eff_mode = "hot_isolated_invalid"
    elif row_mode in ("in_situ_whole_graph", "cold_flushed_micro"):
        eff_mode = row_mode
    row_pert, _ = _metric(row.get("perturbation_pct"))
    eff_pert = _worst_perturbation(perturbation_pct, row_pert)
    row_flush = int(row.get("flush_bytes") or 0)
    eff_flush = row_flush if "flush_bytes" in row else flush_bytes
    row_pif = row.get("per_iter_flush")
    if "per_iter_flush" in row:
        row_pif = _boolean(row_pif)
    eff_pif = per_iter_flush if row_pif is None else row_pif
    row_cc = row.get("cache_control")
    if row_cc is not None and str(row_cc).strip().lower() != "all":
        eff_pif = bool(row_flush > 0 and row_pif)
        eff_flush = row_flush
        if eff_mode == "cold_flushed_micro" and eff_flush <= 0:
            eff_mode = "hot_isolated_invalid"
    eff_ws = working_set_bytes or int(row.get("working_set_bytes") or 0)
    eff_gws = graph_working_set_bytes or int(row.get("graph_working_set_bytes") or 0)
    if eff_mode == "cold_flushed_micro" and (eff_flush <= 0 or not eff_pif):
        eff_mode = "hot_isolated_invalid"
        if passive_cupti:
            eff_flush = 0
    if eff_mode != "cold_flushed_micro":
        eff_pif = False

    extra_vendor = dict(_raw_metrics(values, metadata)) if not passive_cupti else {}
    for dev_key in ("deviceId", "device_id", "Device ID", "Device"):
        raw_dev = values.get(dev_key)
        if raw_dev in (None, ""):
            continue
        if type(raw_dev) is int and raw_dev >= 0:
            extra_vendor["device_id"] = float(raw_dev)
            break
        if isinstance(raw_dev, str) and re.fullmatch(r"\d+", raw_dev.strip()):
            extra_vendor["device_id"] = float(int(raw_dev.strip()))
            break
        if dev_key != "Device":
            raise ValueError(f"invalid {dev_key} for {name}: {raw_dev!r}")

    registers = count("launch__registers_per_thread", "registers_per_thread")
    for key in ("launch__registers_per_thread", "registers_per_thread", "cycles"):
        if key in extra_vendor and (value := count(key)) is not None:
            extra_vendor[key] = value
    stalls = {f"stall_{kind}_pct": pct(f"smsp__warp_issue_stalled_{kind}_per_warp_active.pct",
                                      f"stall_{kind}_pct")
              for kind in ("mio_throttle", "wait", "barrier", "short_scoreboard")}
    return normalize_record(
        "cuda_cute", capture_source="cupti" if passive_cupti else "ncu",
        op_name=name, kernel_family=family_fn(name) if family_fn else row.get("kernel_family") or name,
        granularity="dispatch", capture_mode=eff_mode, gpu_us=gpu_us,
        op_ids=_op_ids(row),
        grid=_dims(row.get("Grid Size") or row.get("grid") or row.get("grid_size")),
        threads=_dims(row.get("Block Size") or row.get("threads") or row.get("block") or row.get("block_size")),
        perturbation_pct=eff_pert, per_iter_flush=eff_pif, flush_bytes=eff_flush,
        working_set_bytes=eff_ws, graph_working_set_bytes=eff_gws,
        dram_read_gbs=dram("read"), dram_write_gbs=dram("write"),
        cache_bw_gbs=bandwidth("lts__t_bytes.sum.per_second", "cache_bw_gbs"),
        cache_hit_pct=pct("lts__t_sector_hit_rate.pct", "cache_hit_pct"),
        cache_limiter_pct=pct("lts__throughput.avg.pct_of_peak_sustained_elapsed", "cache_limiter_pct"),
        occupancy_pct=pct("sm__warps_active" + _ACTIVE, "occupancy_pct"),
        target_occupancy_pct=pct("sm__maximum_warps_per_active_cycle_pct", "target_occupancy_pct"),
        registers_per_thread=registers, smem_bank_conflict_pct=pct("smem_bank_conflict_pct"),
        cycles=count("cycles", "sm__cycles_elapsed.avg"), **stalls,
        combined_spill_gbs=spill, scratchpad_bw_gbs=scratch,
        alu_f32_pct=pipe("fma", "alu_f32_pct"), alu_f16_pct=pipe("fma_fp16", "alu_f16_pct"),
        tensor_unit_pct=pipe("tensor", "tensor_unit_pct"),
        mem_stall_pct=pct("smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct", "mem_stall_pct"),
        l1_hit_pct=pct("l1tex__t_sector_hit_rate.pct", "l1_hit_pct"),
        extra_vendor_metrics=tuple(extra_vendor.items()),
        **metadata,
    )


def _parse(rows, *, capture_mode, cache_control_all, flush_bytes, working_set_bytes,
           graph_working_set_bytes, perturbation_pct, family_fn, hw_or_profile, manifest=None,
           passive_cupti=False, per_iter_flush=False, raw_json=False):
    if manifest is not None and not isinstance(manifest, Mapping):
        raise ValueError("expected a CUDA manifest mapping")
    cache_control_all = _boolean(cache_control_all)
    records = []
    for row in _rows(rows):
        # Decide after merging container, launch and metric evidence. An explicit
        # zero byte count must survive even when the profiler requested a flush.
        control = cache_control_all
        if not passive_cupti:
            if "cache_control" in row:
                control = str(row["cache_control"]).strip().lower() == "all"
            if "cache_control_all" in row:
                control = _boolean(row["cache_control_all"])
        size = flush_bytes
        if (control and not size and "flush_bytes" not in row and hw_or_profile is not None
                and row.get("capture_mode", capture_mode) == "cold_flushed_micro"):
            cache = extract_hw_knowledge(hw_or_profile).memory.outer_cache()
            if cache is not None:
                size = 2 * cache.full_hit_bytes
        records.append(_record(
            row, capture_mode=capture_mode, flush_bytes=size,
            per_iter_flush=control or per_iter_flush or (not passive_cupti and bool(flush_bytes)),
            working_set_bytes=working_set_bytes, graph_working_set_bytes=graph_working_set_bytes,
            perturbation_pct=perturbation_pct, family_fn=family_fn, manifest=manifest,
            passive_cupti=passive_cupti, raw_json=raw_json))
    return records


def parse_ncu_csv(
    csv_text: str, *, capture_mode: CaptureMode = "cold_flushed_micro", cache_control_all: bool = True,
    flush_bytes: int = 0, working_set_bytes: int = 0, graph_working_set_bytes: int = 0,
    perturbation_pct: float | None = None, family_fn=None, hw_or_profile=None,
    manifest: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[KernelCounterRecord]:
    """Parse a vertical details table or a wide raw page with an optional units row.

    Legacy direct CSV callers assume cache-control all and infer twice the profile
    cache size. Pass cache_control_all=False for captures without that evidence.
    NCU samples are diagnostic regardless of the cache control setting.
    """
    return _parse(_csv_rows(csv_text), capture_mode=capture_mode, cache_control_all=cache_control_all,
                  flush_bytes=flush_bytes, working_set_bytes=working_set_bytes,
                  graph_working_set_bytes=graph_working_set_bytes, perturbation_pct=perturbation_pct,
                  family_fn=family_fn, hw_or_profile=hw_or_profile, manifest=manifest)


def parse_ncu_json(
    payload: str | Mapping[str, Any], *, capture_mode: CaptureMode = "cold_flushed_micro",
    cache_control_all: bool = False, flush_bytes: int = 0, working_set_bytes: int = 0,
    graph_working_set_bytes: int = 0, perturbation_pct: float | None = None, family_fn=None, hw_or_profile=None,
    manifest: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[KernelCounterRecord]:
    """Read raw NCU counters or metric name/value/unit objects for each launch."""
    rows = json.loads(payload) if isinstance(payload, str) else payload
    if isinstance(rows, Mapping):
        if "cache_control" in rows and str(rows["cache_control"]).strip().lower() != "all":
            cache_control_all = False
        if "activities" in rows and not any(k in rows for k in ("kernels", "records", "results", "rows")):
            return parse_cupti_records(
                rows, capture_mode=capture_mode, flush_bytes=flush_bytes, cache_control_all=cache_control_all,
                working_set_bytes=working_set_bytes, graph_working_set_bytes=graph_working_set_bytes,
                perturbation_pct=perturbation_pct, family_fn=family_fn, hw_or_profile=hw_or_profile,
                manifest=manifest,
            )
    return _parse(_capture_rows(rows), capture_mode=capture_mode, cache_control_all=cache_control_all, raw_json=True,
                  flush_bytes=flush_bytes, working_set_bytes=working_set_bytes,
                  graph_working_set_bytes=graph_working_set_bytes, perturbation_pct=perturbation_pct,
                  family_fn=family_fn, hw_or_profile=hw_or_profile, manifest=manifest)


def parse_cupti_records(
    payload: str | Mapping[str, Any] | Sequence[Mapping[str, Any]], *,
    capture_mode: CaptureMode = "in_situ_whole_graph", cache_control_all: bool = False,
    flush_bytes: int = 0, working_set_bytes: int = 0, graph_working_set_bytes: int = 0,
    perturbation_pct: float | None = None, per_iter_flush: bool = False, family_fn=None, hw_or_profile=None,
    manifest: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[KernelCounterRecord]:
    """Passive activities require explicit flush evidence and have no limiter measurements."""
    rows = json.loads(payload) if isinstance(payload, str) else payload
    return _parse(_capture_rows(rows), capture_mode=capture_mode, cache_control_all=cache_control_all,
                  per_iter_flush=_boolean(per_iter_flush),
                  flush_bytes=flush_bytes, working_set_bytes=working_set_bytes,
                  graph_working_set_bytes=graph_working_set_bytes, perturbation_pct=perturbation_pct,
                  family_fn=family_fn, hw_or_profile=hw_or_profile, manifest=manifest, passive_cupti=True)


def cuda_record_to_counter_sample(
    record: KernelCounterRecord, *, sku: SkuFingerprint, kernel_class: str, group_id: str,
    candidate_id: str, tier="tier1_diagnostic", diagnostic_only: bool | None = None,
    static_attrs=None, raw_us=(), anchor_drift_pct=None, iqr_over_median=None,
    p95_over_median=None, parity_ok=None, probe_dram_amplification: float | None = None,
) -> CounterSample:
    """Adapt CUDA evidence while keeping profiler replay out of calibration."""
    if (record.vendor != "nvidia"
            or (record.capture_backend is not None and record.capture_backend != "cuda_cute")):
        raise ValueError("expected NVIDIA CUDA counter record")
    if (record.capture_source not in (None, "cupti", "cuda_event", "cuda_driver")
            or record.capture_mode == "hot_isolated_invalid"):
        tier, diagnostic_only = "tier1_diagnostic", True
    if diagnostic_only is None:
        diagnostic_only = tier != "tier0_calibration"
    raw_us = tuple(raw_us)
    quality = timing_quality(raw_us)
    attrs = dict(static_attrs or {})
    metrics = dict(record.extra_vendor_metrics)
    for direction in ("read", "write"):
        field = f"dram_{direction}_bytes"
        original = metrics.get(f"dram__bytes_{direction}.sum")
        if type(original) is int:
            metrics.setdefault(field, original)
        if field in metrics:
            attrs[field] = metrics[field]
    if "dram_read_bytes" in metrics and record.compulsory_read_bytes:
        ratio = metrics["dram_read_bytes"] / record.compulsory_read_bytes
        attrs["read_amplification"] = ratio
        if probe_dram_amplification is not None:
            if not math.isfinite(probe_dram_amplification) or probe_dram_amplification <= 0:
                raise ValueError("expected a positive probe amplification")
            attrs["relative_dram_amplification"] = ratio / probe_dram_amplification
    if record.compulsory_read_bytes and not attrs.keys() & {"shape_bytes", "read_bytes", "bytes", "stream_bytes"}:
        attrs["read_bytes"] = record.compulsory_read_bytes
    if record.compulsory_write_bytes:
        attrs.setdefault("write_bytes", record.compulsory_write_bytes)
    if record.expected_ops:
        attrs.setdefault("expected_ops", record.expected_ops)
    return CounterSample(
        tier, sku, kernel_class, group_id, candidate_id, duration_us=record.gpu_us,
        perturbation_pct=record.perturbation_pct, diagnostic_only=diagnostic_only,
        static_attrs=attrs, record=record, raw_us=raw_us, anchor_drift_pct=anchor_drift_pct,
        iqr_over_median=iqr_over_median if iqr_over_median is not None else quality.get("iqr_over_median"),
        p95_over_median=p95_over_median if p95_over_median is not None else quality.get("p95_over_median"),
        parity_ok=parity_ok,
    )
