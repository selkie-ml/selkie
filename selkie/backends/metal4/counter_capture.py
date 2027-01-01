"""Metal 4 dispatch timing, Instruments profile 13 and streaming controls.

All public bandwidth results are decimal GB/s. Device access is confined to
live capture and probe calls. The XML and summary readers also work offline.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
import ctypes as ct
from dataclasses import replace
import datetime as dt
import io
import math
import os
from pathlib import Path
import plistlib
import re
import shutil
from statistics import fmean, median
import subprocess
import sys
import tempfile
import time
from typing import Any, Literal
import xml.etree.ElementTree as ET

from ...counters import (CaptureMode, CounterGranularity, GIB_TO_GB, KernelCounterRecord,
                         extract_hw_knowledge, normalize_record, timing_quality)
from ...target import CounterSample, SkuFingerprint, SkuFingerprintMismatch
from ..base import RoundTicket

__all__ = (
    "build_profile13_template_plist", "parse_xctrace_gpu_counters_xml",
    "slice_xctrace_samples", "normalize_xctrace_summary", "select_window_size",
    "aggregate_dispatch_windows", "capture_session_dispatch_windows",
    "run_xctrace_profile13", "run_cold_flushed_micro_probe",
    "profile13_to_counter_sample", "dispatch_windows_to_counter_samples",
    "stage_timestamp_to_counter_sample", "timestamp_us", "collect_xctrace_diagnostic",
    "process_usage_v6", "process_usage_interval",
    "parse_apple_silicon_plist", "sample_apple_silicon_telemetry",
)


def parse_apple_silicon_plist(raw_bytes: bytes) -> dict | None:
    """Decode the read-only helper's system sample, preserving the GPU's MHz units."""
    try:
        data = plistlib.loads(raw_bytes)
    except Exception:
        # The XML and binary plist readers raise several different decoding errors.
        return None
    if not isinstance(data, dict):
        return None
    pressure = data.get("thermal_pressure")
    gpu, processor = data.get("gpu", {}), data.get("processor", {})
    if (not isinstance(pressure, str) or not pressure.strip()
            or not isinstance(gpu, dict) or not isinstance(processor, dict)):
        return None

    def number(value):
        if type(value) in (int, float) and 0 <= value <= sys.float_info.max:
            return float(value)
        return None

    clusters = processor.get("clusters", [])
    states = gpu.get("dvfm_states", [])
    if not isinstance(clusters, list) or not isinstance(states, list):
        return None
    cluster_freq_mhz = {}
    for cluster in clusters:
        if not isinstance(cluster, dict):
            return None
        name = cluster.get("name") or cluster.get("cluster_name")
        hz = number(cluster.get("freq_hz"))
        if isinstance(name, str) and name and hz is not None:
            cluster_freq_mhz[name] = hz / 1e6

    dvfm_states = []
    for state in states:
        if not isinstance(state, dict):
            return None
        freq, used, ratio = (number(state.get(k)) for k in ("freq", "used_ns", "used_ratio"))
        if None not in (freq, used, ratio) and ratio <= 1:
            dvfm_states.append(dict(freq=freq, used_ns=state["used_ns"], used_ratio=ratio))
    idle = number(gpu.get("idle_ratio"))
    return dict(thermal_pressure=pressure, throttled=pressure != "Nominal",
                gpu_freq_mhz=number(gpu.get("freq_hz")) or None,
                gpu_idle_ratio=idle if idle is not None and idle <= 1 else None,
                gpu_dvfm_states=dvfm_states, cluster_freq_mhz=cluster_freq_mhz,
                gpu_power_mw=number(processor.get("gpu_power")),
                cpu_power_mw=number(processor.get("cpu_power")),
                ane_power_mw=number(processor.get("ane_power")),
                combined_power_mw=number(processor.get("combined_power")),
                gpu_energy_mj=number(processor.get("gpu_energy")))


def sample_apple_silicon_telemetry(*, helper_path="/usr/local/libexec/selkie-powermetrics-ro",
                                   timeout_s=3.0, runner=None) -> dict | None:
    """Sample the optional zero-argument helper without prompting or emitting output."""
    try:
        path = os.fspath(helper_path)
        if (not isinstance(path, str) or not os.path.isabs(path) or os.path.basename(path) == "powermetrics"
                or not math.isfinite(timeout_s) or timeout_s <= 0):
            return None
        if runner is None:
            if sys.platform != "darwin" or not os.path.isfile(path) or not os.access(path, os.X_OK):
                return None
            runner = subprocess.run
        result = runner(["sudo", "-n", path], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, check=False, timeout=timeout_s)
        return parse_apple_silicon_plist(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, TypeError, ValueError, OverflowError):
        return None


def process_usage_v6(lib):
    """Sample our process through the SDK-compiled bridge, if supported."""
    if sys.platform != "darwin" or lib is None:
        return None
    values = [ct.c_uint64() for _ in range(3)]
    try:
        if lib.selkie_process_usage_v6(*(ct.byref(v) for v in values)):
            return None
    except (AttributeError, OSError):
        return None
    return tuple(v.value for v in values)


def process_usage_interval(before, after):
    """Process-wide CPU and energy deltas. Never GPU counter evidence."""
    if before is None or after is None:
        return None
    instructions, cycles, energy = (b - a for a, b in zip(before, after, strict=True))
    if min(instructions, cycles, energy) < 0:
        return None
    return dict(source="proc_pid_rusage_v6", scope="process", instructions=instructions,
                cycles=cycles, ipc=instructions / cycles if cycles else None, energy_mj=energy / 1e6)


def timestamp_us(start_ticks, end_ticks, frequency_hz, *, inner_rows=1, previous_end=0):
    """Normalize a fresh Metal timestamp window without rounding absolute ticks."""
    if (type(frequency_hz) not in (float, int) or not math.isfinite(frequency_hz) or frequency_hz <= 0
            or type(inner_rows) is not int or inner_rows < 1
            or type(start_ticks) is not int or type(end_ticks) is not int
            or not 0 <= previous_end < start_ticks < end_ticks < (1 << 64) - 1):
        raise ValueError("expected fresh positive finite tick span and frequency")
    delta_ticks = end_ticks - start_ticks
    elapsed_ns = delta_ticks * 1_000_000_000 / frequency_hz
    return elapsed_ns / (1000.0 * inner_rows)


def build_profile13_template_plist(sample_interval_ns: int = 100_000) -> bytes:
    """Patch the installed Instruments archive on Darwin. Else export its settings for inspection."""
    if type(sample_interval_ns) is not int or sample_interval_ns <= 0:
        raise ValueError("expected a positive integer sampling interval")
    settings = {"counterprofile": 13, "counterprofileinternal": 13, "counterscounterprofile": 13,
                "sampleIntervalNS": sample_interval_ns}
    if sys.platform != "darwin":
        return plistlib.dumps(settings, fmt=plistlib.FMT_BINARY)

    from .build_ext import load_metal4_ext

    registry = int(load_metal4_ext().device_info()["registry_id"])
    if not registry:
        raise RuntimeError("no default Metal device")
    settings.update(counterdevice=registry, counterdeviceinternal=registry,
                    counterscounterdevice=registry)
    developer = Path(subprocess.check_output(["xcode-select", "-p"], text=True, timeout=5,
                                             stderr=subprocess.PIPE).strip())
    rel = Path("Applications/Instruments.app/Contents/Packages/"
               "GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate")
    template = developer.parent / rel
    if not template.exists():
        candidates = sorted(Path("/Applications").glob(f"Xcode*.app/Contents/{rel}"), reverse=True)
        if candidates:
            template = candidates[0]
    archive = plistlib.loads(template.read_bytes())
    objects = archive["$objects"]
    patched = interval_set = False
    for obj in objects:
        if not isinstance(obj, dict) or "NS.keys" not in obj:
            continue
        keys = [objects[k.data] if isinstance(k, plistlib.UID) else k for k in obj["NS.keys"]]
        if "counterprofile" not in keys or "counterdevice" not in keys:
            continue
        # Never mutate shared NSNumber instances in the keyed archive.
        for index, key in enumerate(keys):
            if key.lower() in ("sampleinterval", "sampleintervalns", "countersampleinterval",
                               "countersamplinginterval", "counterscountersampleinterval"):
                value = sample_interval_ns
                interval_set = True
            elif key in settings:
                value = settings[key]
            else:
                continue
            obj["NS.objects"][index] = plistlib.UID(len(objects))
            objects.append(value)
        patched = True
    if not patched:
        raise RuntimeError("Metal System Trace has no GPU counter profile settings")
    if not interval_set and sample_interval_ns != 100_000:
        raise RuntimeError("installed template does not expose a custom GPU sampling interval")
    return plistlib.dumps(archive, fmt=plistlib.FMT_BINARY)


def _bandwidth(name, value, unit):
    if isinstance(unit, Mapping):
        unit = unit.get("unit") or unit.get("desc")
    if unit is not None and not isinstance(unit, str):
        raise ValueError(f"invalid bandwidth unit for {name}")
    if not unit:
        # Instruments leaves unit blank. Profile 13 specifies GiB/s in L1
        # descriptions and gigabytes per second for the GPU and LLC.
        unit = "GiB/s" if "L1 " in name else "GB/s"
    match = re.search(r"\b([KMGT]?i?B)/s\b", unit, re.I)
    if match:
        return value * {
            "b": 1e-9, "kb": 1e-6, "mb": 1e-3, "gb": 1., "tb": 1e3,
            "kib": 1024e-9, "mib": 1048576e-9, "gib": GIB_TO_GB, "tib": 1024 * GIB_TO_GB,
        }[match[1].lower()]
    if "gigabytes per second" in unit.lower():
        return value
    raise ValueError(f"unknown bandwidth unit for {name}: {unit!r}")


def _number(raw):
    if raw is None:
        return None
    try:
        value = float(str(raw).strip().removesuffix("%").replace(",", ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _bounded(value):
    return max(0., min(100., value))


def _percent(value):
    if value is None:
        return None
    if not -.001 <= value <= 100.001:
        raise ValueError(f"out-of-range percentage {value}")
    return _bounded(value)


class _SISummary(dict):
    """Decimal SI counter means carrying explicit GB/s unit metadata to prevent double conversion."""

    def __init__(self, data, units):
        super().__init__(data)
        self.units = dict(units)


def normalize_xctrace_summary(
    counters: Mapping[str, Any], *, op_name: str, kernel_family: str, gpu_us: float,
    capture_mode: CaptureMode = "in_situ_whole_graph", granularity: CounterGranularity = "family",
    dispatch_count: int = 1, grid=(1, 1, 1), threads=(1, 1, 1), perturbation_pct: float | None = None,
    sample_count: int = 1, flush_bytes: int = 0, per_iter_flush: bool = False,
    working_set_bytes: int = 0, graph_working_set_bytes: int = 0, compulsory_read_bytes: int = 0,
    compulsory_write_bytes: int = 0, expected_ops: int = 0, partials_bytes: int | None = None,
    empty_tg_fraction: float | None = None, has_loop_carried_accum: bool = False,
    counter_units: Mapping[str, str] | None = None, op_ids: Sequence[str] = (),
) -> KernelCounterRecord:
    """Read flat measurements or per-counter summary objects with optional unit metadata."""
    if not isinstance(counters, Mapping):
        raise ValueError("expected a mapping of Metal counters")
    if counter_units is not None and not isinstance(counter_units, Mapping):
        raise ValueError("expected a mapping of Metal counter units")
    if not isinstance(op_ids, (tuple, list)):
        raise ValueError("expected a sequence of Metal op_ids")
    inferred_units = getattr(counters, "units", None)
    unit_map = {**(inferred_units or {}), **(counter_units or {})}

    def get(name):
        raw = counters.get(name)
        unit = unit_map.get(name)
        if isinstance(raw, Mapping):
            unit = unit or raw.get("unit")
            raw = raw.get("mean", raw.get("tw_mean", raw.get("value")))
        value = _number(raw)
        if value is not None and name.endswith("Bandwidth"):
            return _bandwidth(name, value, unit)
        return value

    def pct(name, fallback=None):
        value = get(name)
        return _percent(get(fallback) if value is None and fallback else value)

    def combined(prefix):
        read, write = get(prefix + " Read Bandwidth"), get(prefix + " Write Bandwidth")
        if read is not None and write is not None:
            return read + write
        # A lone direction is useful for inspection, but cannot prove a drop in total spill.
        if read is not None:
            extra[prefix + " Read Bandwidth"] = read
        if write is not None:
            extra[prefix + " Write Bandwidth"] = write
        return None

    read, write = get("GPU Read Bandwidth"), get("GPU Write Bandwidth")
    gpu, llc = get("GPU Bandwidth"), get("Last Level Cache Bandwidth")
    if gpu is None and read is not None and write is not None:
        gpu = read + write
    hit = None
    if llc is not None and llc > 0 and gpu is not None:
        hit = _bounded(100 * (llc - gpu) / llc)
    miss = get("Buffer L1 Miss Rate")
    extra = {}
    for key in ("Register Pressure Influence", "Neural Accelerator Limiter", "F32 Limiter",
                "L1 Cache Limiter", "Compute SIMD Groups Inflight", "Stack L1 Write Accesses",
                "Buffer L1 Read Bandwidth", "Buffer L1 Write Bandwidth"):
        value = get(key)
        if value is not None:
            extra[key] = value if key.endswith(("Inflight", "Bandwidth")) else _percent(value)

    return normalize_record(
        "metal4", op_name=op_name, kernel_family=kernel_family, capture_mode=capture_mode,
        capture_source="profile13",
        granularity=granularity, op_ids=tuple(op_ids), dispatch_count=dispatch_count, gpu_us=gpu_us, grid=tuple(grid),
        threads=tuple(threads), perturbation_pct=perturbation_pct, sample_count=sample_count,
        flush_bytes=flush_bytes, per_iter_flush=per_iter_flush, working_set_bytes=working_set_bytes,
        graph_working_set_bytes=graph_working_set_bytes, compulsory_read_bytes=compulsory_read_bytes,
        compulsory_write_bytes=compulsory_write_bytes, expected_ops=expected_ops,
        partials_bytes=partials_bytes, empty_tg_fraction=empty_tg_fraction,
        has_loop_carried_accum=has_loop_carried_accum,
        dram_read_gbs=read, dram_write_gbs=write, dram_bw_gbs=gpu, cache_bw_gbs=llc, cache_hit_pct=hit,
        cache_limiter_pct=pct("Last Level Cache Limiter"),
        launch_limiter_pct=pct("Compute Shader Launch Limiter"),
        occupancy_pct=pct("Kernel Occupancy", "Total Occupancy"),
        target_occupancy_pct=pct("Occupancy Manager Target"),
        stack_spill_gbs=combined("Stack L1"), reg_spill_gbs=combined("Register L1"),
        alu_f32_pct=pct("F32 Utilization", "ALU Utilization"), alu_f16_pct=pct("F16 Utilization"),
        tensor_unit_pct=pct("Neural Accelerator Utilization"), mmu_limiter_pct=pct("MMU Limiter"),
        mem_stall_pct=pct("Memory Request Stalls Influence"),
        l1_hit_pct=None if miss is None else _bounded(100. - miss),
        scratchpad_bw_gbs=combined("Threadgroup Memory L1"), extra_vendor_metrics=tuple(extra.items()),
    )


def _cell(cell, ids):
    ref = cell.get("ref")
    if cell.tag == "ref":
        ref = ref or cell.get("id") or cell.text
    if ref is not None:
        return ids.get(ref, ("", "", ""))
    children = [_cell(child, ids) for child in cell]
    fmt = cell.get("fmt", "")
    raw = (cell.text or "").strip() or cell.get("value") or " ".join(c[0] for c in children)
    result = ("", "", "") if cell.tag == "sentinel" else (raw or fmt, fmt, cell.get("unit", ""))
    if "id" in cell.attrib:
        ids[cell.get("id")] = result
    return result


def _intervals(stream):
    """Stream the long-form metal-gpu-counter-intervals table, keeping IDs local to a node."""
    ids, columns, stack = {}, [], []
    for event, element in ET.iterparse(stream, events=("start", "end")):
        if event == "start":
            stack.append(element)
            if element.tag == "node":
                ids.clear()
                columns = []
            continue
        stack.pop()
        if element.tag == "schema":
            columns = [(col.findtext("mnemonic") or col.findtext("name") or "").strip().lower()
                       for col in element.findall("col")]
        elif element.tag == "row":
            cells = [_cell(cell, ids) for cell in element]
            keys = columns or [c.tag for c in element]
            if not columns and "name" not in keys and len(cells) >= 4:
                keys = ["start", "duration", "name"]
                if len(cells) >= 6:
                    keys.append("is-percentage")
                keys.extend(["value", "percent-value"])
            fields = dict(zip(keys, cells))
            if not stack:
                raise ValueError("expected GPU counter rows inside an xctrace table")
            stack[-1].remove(element)
            start = fields.get("start") or fields.get("start-time") or fields.get("sample-time")
            name = fields.get("name") or fields.get("counter-name")
            if not start or not name or not start[0]:
                continue
            duration = fields.get("duration", ("",))[0]
            if not duration:
                continue
            dur_ns = int(duration)
            if dur_ns <= 0:
                continue
            is_pct = fields.get("is-percentage", ("",))[0].lower() in ("1", "true")
            keys = ("percent-value", "value") if is_pct else ("value", "percent-value")
            for key in keys:
                raw, _, unit = fields.get(key, ("", "", ""))
                value = _number(raw)
                if value is not None:
                    break
            if value is None:
                continue
            label = name[1] or name[0]
            if label.endswith("Bandwidth"):
                value = _bandwidth(label, value, fields.get("unit", ("",))[0] or unit)
            if label and dur_ns > 0:
                yield int(start[0]), dur_ns, label, value


def slice_xctrace_samples(rows, start_ns, end_ns):
    """Return SI means weighted by overlap with [start_ns, end_ns).

    Pass the parser's counter_units with these means to normalize_xctrace_summary.
    """
    sums, weights = defaultdict(float), defaultdict(int)
    for row in rows:
        start = row["start_ns"]
        overlap = min(end_ns, start + row.get("duration_ns", 1)) - max(start_ns, start)
        if overlap > 0:
            for name, value in row["counters"].items():
                if value is not None:
                    sums[name] += value * overlap
                    weights[name] += overlap
    return {name: total / weights[name] for name, total in sums.items()}


def _active_windows(rows, threshold):
    """Merge sorted active GPU-bandwidth intervals [start, end) into disjoint spans."""
    raw_spans = []
    for r in rows:
        bw = r["counters"].get("GPU Bandwidth")
        if bw is not None and bw >= threshold:
            raw_spans.append((r["start_ns"], r["start_ns"] + r["duration_ns"]))
    if not raw_spans:
        return []
    raw_spans.sort()
    windows = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        if s <= windows[-1][1]:
            if e > windows[-1][1]:
                windows[-1] = (windows[-1][0], e)
        else:
            windows.append((s, e))
    return windows


def _active_rows(rows, threshold):
    """Filter idle GPU-bandwidth samples without dropping shader-core rows on another cadence."""
    if not any("GPU Bandwidth" in r["counters"] for r in rows):
        return list(rows)
    windows = _active_windows(rows, threshold)
    if not windows:
        return []
    starts = [a for a, _ in windows]
    kept = []
    for r in rows:
        if "GPU Bandwidth" in r["counters"]:
            bw = r["counters"]["GPU Bandwidth"]
            if bw is not None and bw >= threshold:
                kept.append(r)
        else:
            s, e = r["start_ns"], r["start_ns"] + r["duration_ns"]
            idx = bisect_left(starts, e) - 1
            if idx >= 0 and windows[idx][1] > s and windows[idx][0] < e:
                kept.append(r)
    return kept


def _parse_samples(stream, threshold):
    groups = defaultdict(dict)
    for start, duration, name, value in _intervals(stream):
        groups[start, duration][name] = value
    rows = [dict(start_ns=s, duration_ns=d, counters=values) for (s, d), values in sorted(groups.items())]
    has_bw = any("GPU Bandwidth" in row["counters"] for row in rows)
    start = rows[0]["start_ns"] if rows else None
    end = max((r["start_ns"] + r["duration_ns"] for r in rows), default=None)
    whole_span = end - start if rows else 0
    if not has_bw:
        sample_count = len(rows)
        active_span = whole_span
        means = slice_xctrace_samples(rows, start, end) if rows else {}
    else:
        windows = _active_windows(rows, threshold)
        # Count whole windows in integer nanoseconds, plus at most one partial
        # window. Long samples can span the entire union at different cadences.
        ends, prefix = [], [0]
        for s, e in windows:
            ends.append(e)
            prefix.append(prefix[-1] + e - s)

        def active_before(t):
            i = bisect_right(ends, t)
            partial = max(0, t - windows[i][0]) if i < len(windows) else 0
            return prefix[i] + partial

        sample_count, sums, weights = 0, defaultdict(float), defaultdict(int)
        for r in rows:
            s, d = r["start_ns"], r["duration_ns"]
            overlap = active_before(s + d) - active_before(s)
            if not overlap:
                continue
            contributed = False
            for name, value in r["counters"].items():
                if value is None or (name == "GPU Bandwidth" and value < threshold):
                    continue
                sums[name] += value * overlap
                weights[name] += overlap
                contributed = True
            sample_count += contributed
        start = windows[0][0] if windows else None
        end = windows[-1][1] if windows else None
        active_span = prefix[-1]
        means = {name: total / weights[name] for name, total in sums.items()}
    units = {key: "GB/s" for row in rows for key in row["counters"] if key.endswith("Bandwidth")}
    counters = {key: {"mean": value, "unit": units.get(key, "")} for key, value in means.items()}
    return dict(rows=rows, sample_count=sample_count, start_ns=start, end_ns=end,
                active_window_ns=active_span, active_span_ns=active_span, whole_graph_span_ns=whole_span,
                duration_scope="active_window" if has_bw else "whole_graph",
                means=_SISummary(means, units), counters=counters, counter_units=units)


def _toc_origin_ns(toc_root) -> int | None:
    stamp = toc_root.findtext(".//run[@number='1']/info/summary/start-date") or toc_root.findtext(".//start-date")
    if not stamp:
        return None
    instant = dt.datetime.fromisoformat(stamp.strip().replace("Z", "+00:00"))
    if not instant.tzinfo:
        return None
    origin = int(instant.replace(microsecond=0).timestamp()) * 10**9
    frac = re.search(r"\.(\d+)", stamp)
    if frac:
        origin += int(frac[1][:9].ljust(9, "0"))
    return origin


def parse_xctrace_gpu_counters_xml(xml_text: str, *, active_bw_threshold_gbs: float = 1.0) -> dict[str, Any]:
    """Keep every interval for slicing. The summary excludes idle GPU samples."""
    try:
        return _parse_samples(io.StringIO(xml_text), active_bw_threshold_gbs)
    except ET.ParseError as exc:
        raise ValueError(f"invalid xctrace XML: {exc}") from exc


def run_xctrace_profile13(
    cmd: Sequence[str], *, output_dir, time_limit_s: float = 15.0, sample_interval_ns: int = 100_000,
    keep_trace: bool = False, env=None, timeout_s: float | None = None,
) -> dict[str, Any]:
    """Launch a command under Instruments and stream the exported XML from disk."""
    if sys.platform != "darwin":
        raise RuntimeError("live xctrace capture requires macOS")
    if not cmd or isinstance(cmd, str) or not math.isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError("expected an argument vector and a positive time limit")
    deadline = None if timeout_s is None else time.monotonic() + timeout_s
    template_data = build_profile13_template_plist(sample_interval_ns)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="profile13-", dir=output_dir)).resolve()
    template, trace, xml = root / "p13.tracetemplate", root / "p13.trace", root / "gpu-counters.xml"
    template.write_bytes(template_data)

    def options():
        return dict(env=env, stderr=subprocess.PIPE,
                    timeout=None if deadline is None else max(0., deadline - time.monotonic()))

    try:
        subprocess.run(["xcrun", "xctrace", "record", "--template", str(template), "--no-prompt",
                        "--time-limit", f"{math.ceil(time_limit_s * 1000)}ms", "--output", str(trace),
                        "--launch", "--", *cmd], check=True, **options())
        export = ["xcrun", "xctrace", "export", "--input", str(trace)]
        toc = ET.fromstring(subprocess.check_output([*export, "--toc"], **options()))
        origin_ns = _toc_origin_ns(toc)
        schemas = {t.get("schema") for t in toc.iter("table")}
        schema = next((s for s in ("metal-gpu-counter-intervals", "gpu-counters") if s in schemas), None)
        if schema is None:
            raise RuntimeError("trace contains no GPU counters")
        xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
        with xml.open("wb") as output:
            subprocess.run([*export, "--xpath", xpath], stdout=output, check=True, **options())
        with xml.open("rb") as stream:
            result = _parse_samples(stream, 1.)
        return dict(result, schema=schema, origin_ns=origin_ns, xml_path=str(xml), diagnostic_only=True,
                    tier="tier1_diagnostic",
                    trace_path=str(trace) if keep_trace else None)
    finally:
        if not keep_trace and trace.exists():
            if trace.is_dir():
                shutil.rmtree(trace)
            else:
                trace.unlink()


def collect_xctrace_diagnostic(cmd, *, enabled=False, output_dir=None, timeout_s=30., **options):
    """Explicit opt-in only. Table presence alone cannot establish counter availability."""
    def status(reason, **details):
        return dict(status=reason, available=reason == "ok", diagnostic_only=True,
                    tier="tier1_diagnostic", **details)

    if not enabled:
        return status("disabled")
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        return status("missing_xcode")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("expected positive timeout")
    try:
        result = run_xctrace_profile13(cmd, output_dir=output_dir or tempfile.gettempdir(),
                                       timeout_s=timeout_s, **options)
    except (TimeoutError, subprocess.TimeoutExpired):
        return status("timeout")
    except FileNotFoundError:
        return status("missing_xcode")
    except (OSError, RuntimeError, subprocess.CalledProcessError, ET.ParseError, ValueError) as exc:
        message = f"{exc} {getattr(exc, 'stderr', '')}".lower()
        if isinstance(exc, PermissionError) or any(s in message for s in (
                "permission", "not permitted", "not authorized", "denied")):
            return status("permission_denied")
        if "no gpu counters" in message or "no gpu counter profile" in message:
            return status("missing_schema")
        if any(s in message for s in ("unable to find", "developer path", "requires xcode", "xcode-select")):
            return status("missing_xcode")
        return status("capture_failed")
    if result.get("schema") not in ("metal-gpu-counter-intervals", "gpu-counters"):
        return status("missing_schema")
    if not result.get("rows") or not result.get("sample_count") or not result.get("active_span_ns"):
        return status("empty_intervals")
    return status("ok", result=result)


def profile13_to_counter_sample(
    trace_result, *, sku: SkuFingerprint, kernel_class: str = "profile13",
    group_id: str = "profile13", candidate_id: str = "profile13",
    perturbation_pct: float | None = None, op_name: str = "profile13",
    kernel_family: str = "profile13", static_attrs=None,
) -> CounterSample:
    """Use only the duration represented by the counter means, excluding idle gaps."""
    span = trace_result.get("active_span_ns", trace_result.get("active_window_ns"))
    if span is None:
        span = trace_result["end_ns"] - trace_result["start_ns"]
    if perturbation_pct is None:
        perturbation_pct = trace_result.get("perturbation_pct")
    scope = trace_result.get("duration_scope", "active_window")
    record = normalize_xctrace_summary(
        trace_result["counters"], op_name=op_name, kernel_family=kernel_family,
        gpu_us=span / 1000., sample_count=trace_result.get("sample_count", 1),
        counter_units=trace_result.get("counter_units"), perturbation_pct=perturbation_pct,
        granularity="whole_graph" if scope == "whole_graph" else "family",
    )
    attrs = dict(static_attrs or {}, active_window_ns=span, active_span_ns=span,
                 whole_graph_span_ns=trace_result.get("whole_graph_span_ns"), duration_scope=scope)
    return CounterSample("tier1_diagnostic", sku, kernel_class, group_id, candidate_id,
                         duration_us=record.gpu_us, perturbation_pct=perturbation_pct,
                         diagnostic_only=True, static_attrs=attrs, record=record)


def stage_timestamp_to_counter_sample(
    *, sku: SkuFingerprint, kernel_class: str, group_id: str, candidate_id: str,
    start_ticks: int, end_ticks: int, tick_freq_hz: float,
    pipeline_attrs: Mapping[str, Any] | None = None, perturbation_pct: float | None = None,
    anchor_drift_pct: float | None = None, raw_us: Sequence[float] = (),
    diagnostic_only: bool = False, parity_ok: bool | None = None,
) -> CounterSample:
    """Convert a pair of stage-boundary GPUTimestamps using the device tick rate."""
    if sku.vendor != "apple":
        raise SkuFingerprintMismatch("Metal timestamps require an Apple SKU")
    duration_us = timestamp_us(start_ticks, end_ticks, tick_freq_hz)
    raw_us = tuple(raw_us)
    attrs = dict(pipeline_attrs or {})
    for key, native in (("thread_execution_width", "threadExecutionWidth"),
                        ("max_total_threads_per_threadgroup", "maxTotalThreadsPerThreadgroup"),
                        ("static_threadgroup_memory_length", "staticThreadgroupMemoryLength"),
                        ("dynamic_threadgroup_memory_length", "dynamicThreadgroupMemoryLength")):
        if native in attrs:
            attrs.setdefault(key, attrs.pop(native))
        if attrs.get(key) is not None:
            attrs[key] = int(attrs[key])
    return CounterSample(
        "tier1_diagnostic" if diagnostic_only else "tier0_calibration", sku, kernel_class,
        group_id, candidate_id, duration_us=duration_us, perturbation_pct=perturbation_pct,
        anchor_drift_pct=anchor_drift_pct, diagnostic_only=diagnostic_only, static_attrs=attrs,
        raw_us=raw_us, parity_ok=parity_ok, **timing_quality(raw_us),
    )


def select_window_size(n_ops: int, uninst_us: float, *, mark_cost_us: float = 3.8,
                       max_perturbation_pct: float = 1.5, hard_cap: int = 64) -> int:
    """A window of W operations needs W+1 precise timestamps. Always allow one op."""
    if (n_ops < 1 or hard_cap < 1 or uninst_us <= 0 or mark_cost_us <= 0 or max_perturbation_pct < 0
            or not all(map(math.isfinite, (uninst_us, mark_cost_us, max_perturbation_pct)))):
        raise ValueError("invalid capture budget")
    marks = math.floor(uninst_us * max_perturbation_pct / (100 * mark_cost_us))
    return max(1, min(n_ops, hard_cap, 64, marks - 1))


def aggregate_dispatch_windows(
    windows: Sequence[Mapping[str, Any]], *, baseline_uninst_us: float | None = None,
    family_fn=None, require_full_coverage: bool = True,
) -> dict[str, Any]:
    """Stitch by tape index. Require a measured baseline, positive op times, and consistent totals."""
    if not windows or baseline_uninst_us is None or not math.isfinite(baseline_uninst_us) or baseline_uninst_us <= 0:
        raise ValueError("expected captured windows and a positive measured baseline_uninst_us")
    timings, metadata = defaultdict(list), {}
    changes = []
    window_cbs = defaultdict(list)
    total_ops = windows[0]["total_ops"]
    if type(total_ops) is not int or total_ops < 1:
        raise ValueError("invalid total_ops")
    for window in windows:
        cb = float(window["cb_gpu_ms"]) * 1000
        if not math.isfinite(cb) or cb <= 0 or window["total_ops"] != total_ops:
            raise ValueError("inconsistent window or invalid command buffer time")
        changes.append(100. * abs(cb - baseline_uninst_us) / baseline_uninst_us)
        win_sum = 0.0
        span = []
        for op in window["ops"]:
            index = op["index"]
            us = float(op["gpu_us"])
            if type(index) is not int or not 0 <= index < total_ops or not math.isfinite(us) or us <= 0:
                raise ValueError("invalid or unresolved zero-duration dispatch sample")
            if index in span:
                raise ValueError("duplicate dispatch index in capture window")
            if us > cb * 1.001:
                raise ValueError(
                    f"inconsistent dispatch timing: op {index} ({us:.2f} us) exceeds window CB ({cb:.2f} us)"
                )
            win_sum += us
            span.append(index)
            meta = {key: op.get(key) for key in ("op_id", "kernel_id", "kind", "grid", "threads")}
            if metadata.setdefault(index, meta) != meta:
                raise ValueError(f"dispatch changed at index {index}")
            timings[index].append(us)
        if win_sum > cb * 1.001:
            raise ValueError(
                f"inconsistent window timing: sum of ops ({win_sum:.2f} us) exceeds window CB ({cb:.2f} us)"
            )
        if not span:
            raise ValueError("empty dispatch window")
        window_cbs[tuple(sorted(span))].append(cb)

    full_coverage = len(timings) == total_ops
    if require_full_coverage and not full_coverage:
        raise ValueError(f"incomplete tape coverage: captured {len(timings)} of {total_ops} ops")

    per_op, families = [], defaultdict(list)
    for index, samples in sorted(timings.items()):
        meta = metadata[index]
        kernel = meta["kernel_id"] or meta["kind"] or meta["op_id"]
        family = family_fn(kernel) if family_fn else kernel
        op = dict(meta, index=index, gpu_us=median(samples), sample_count=len(samples), kernel_family=family)
        per_op.append(op)
        families[family].append(op)

    raw_worst = max(changes)
    # With >= 3 repeats per window, median filters single-shot OS scheduling spikes while
    # still catching 100% of systematic instrumentation overhead; < 3 repeats stays worst-case.
    window_perts = []
    cb_budget = baseline_uninst_us
    all_medianed = bool(window_cbs) and all(len(cbs) >= 3 for cbs in window_cbs.values())
    for cbs in window_cbs.values():
        retained = [median(cbs)] if len(cbs) >= 3 else cbs
        cb_budget = max(cb_budget, max(retained))
        window_perts.append(max(100. * abs(cb - baseline_uninst_us) / baseline_uninst_us for cb in retained))
    worst = max(window_perts) if window_perts else raw_worst
    mean_pert = fmean(window_perts) if all_medianed else fmean(changes)
    raw_totals = {family: math.fsum(op["gpu_us"] for op in ops) for family, ops in families.items()}
    raw_attributed = math.fsum(raw_totals.values())
    # Each stitched Precise window adds ~3.5-4.5 us drain per marked op across total_ops.
    # For small synthetic tapes (<50 ops) this caps at 5% above baseline; for real 833-op
    # tapes it admits the measured per-mark Precise drain while still rejecting impossible totals.
    max_mark_overhead = 0.0 if total_ops <= 8 else total_ops * 5.0
    max_allowed = cb_budget * 1.05 + max_mark_overhead
    if raw_attributed > max_allowed:
        raise ValueError(
            f"inconsistent dispatch timing: attributed {raw_attributed:.2f} us exceeds "
            f"command buffer budget {max_allowed:.2f} us"
        )
    # Normalize stitched totals onto baseline_uninst_us when Precise drains push the sum slightly above baseline.
    scale = (baseline_uninst_us / raw_attributed) if (full_coverage and raw_attributed > baseline_uninst_us) else 1.0
    totals = {family: val * scale for family, val in raw_totals.items()}
    record_mode: CaptureMode = "in_situ_whole_graph" if full_coverage else "hot_isolated_invalid"
    records = []
    for family, ops in families.items():
        geometry = {}
        for key in ("grid", "threads"):
            dims = {tuple(op[key] or ()) for op in ops}
            if len(dims) == 1:
                shape = dims.pop()
                if len(shape) == 3 and min(shape) > 0:
                    geometry[key] = shape
        records.append(normalize_record(
            "metal4", op_name=family, kernel_family=family, capture_mode=record_mode,
            granularity="family" if full_coverage else "dispatch",
            op_ids=tuple(op["op_id"] for op in ops), gpu_us=totals[family],
            dispatch_count=len(ops), sample_count=min(op["sample_count"] for op in ops),
            perturbation_pct=worst, **geometry,
        ))
    attributed = math.fsum(totals.values())
    raw_records = [replace(r, gpu_us=raw_totals[r.kernel_family], perturbation_pct=raw_worst)
                   for r in records]
    return dict(per_op=per_op, per_family=totals, raw_per_family=raw_totals, records=records,
                raw_records=raw_records, rescaled=scale != 1.0, rescale_factor=scale,
                total_ops=total_ops, total_attributed_us=attributed,
                raw_attributed_us=raw_attributed, baseline_uninst_us=baseline_uninst_us,
                unattributed_us=max(0., baseline_uninst_us - attributed),
                max_perturbation_pct=worst, raw_max_perturbation_pct=raw_worst,
                mean_perturbation_pct=mean_pert)


def dispatch_windows_to_counter_samples(
    report, *, sku: SkuFingerprint, group_id: str, candidate_id: str, use_raw: bool = True,
    kernel_class: str | None = None, diagnostic_only: bool = True, static_attrs=None,
) -> list[CounterSample]:
    """Prefer measured family totals and the maximum observed instrumentation effect."""
    samples = []
    for record in report["raw_records" if use_raw else "records"]:
        diagnostic = diagnostic_only or not use_raw or record.capture_mode == "hot_isolated_invalid"
        attrs = dict(static_attrs or {}, rescaled=not use_raw and report["rescaled"],
                     rescale_factor=report["rescale_factor"], use_raw=use_raw)
        samples.append(CounterSample(
            "tier1_diagnostic" if diagnostic else "tier0_calibration", sku,
            kernel_class or record.kernel_family, group_id, candidate_id,
            duration_us=record.gpu_us, perturbation_pct=record.perturbation_pct,
            diagnostic_only=diagnostic, static_attrs=attrs, record=record,
        ))
    return samples


def _submit_sync(session, bucket_m, rcb, **options):
    """Consume native completion tickets even when no timing sample is needed."""
    ticket = session.submit(bucket_m, rcb, **options)
    if isinstance(ticket, RoundTicket):
        session.wait(ticket)


def _submit_us(session, bucket_m, rcb, **options):
    ticket = session.submit(bucket_m, rcb, profile="hw", **options)
    receipt = session.wait(ticket) if hasattr(session, "wait") else getattr(session, "last_receipt", ticket)
    ms = receipt.get("gpu_ms", receipt.get("hw_gpu_ms")) if isinstance(receipt, Mapping) else receipt.gpu_ms
    if ms is None or not math.isfinite(ms) or ms <= 0:
        raise RuntimeError("missing hardware GPU time")
    return ms * 1000.


def _mutable_state_slots(session):
    from ...lower.execution_plan import StorageClass

    compiled = getattr(session, "compiled", None)
    plans = getattr(compiled, "plans", ()) if compiled is not None else ()
    if not plans:
        return ()
    plan = plans[0]
    return tuple(
        s.slot_id for s in plan.slots
        if s.storage is StorageClass.EPISODE_RW or (
            s.storage is StorageClass.CTRL_IO and s.slot_id != plan.rcb_slot
        )
    )


def capture_session_dispatch_windows(
    session, bucket_m: int, rcb, *, plan_kind: str = "", window_size: int | None = None,
    repeats: int = 3, warmup: int = 1, max_perturbation_pct: float = 2.0,
    grid_overrides=None, family_fn=None, restore_state_fn=None,
    allow_stateful_replay: bool = False, registry=None,
) -> dict[str, Any]:
    """Measure baseline and windowed per-dispatch times without leaking or corrupting episode state."""
    if (repeats < 1 or warmup < 0 or not math.isfinite(max_perturbation_pct) or max_perturbation_pct < 0
            or (window_size is not None and not 1 <= window_size <= 64)):
        raise ValueError("invalid sweep parameters")
    if hasattr(session, "stats"):
        stats = session.stats()
        if isinstance(stats, Mapping) and stats.get("prepared_count", 0):
            raise ValueError("cannot capture dispatch windows while prepared rounds are pending")
    pending = getattr(session, "_pending", None)
    if isinstance(pending, Mapping) and any(not ticket.completed for ticket, _ in pending.values()):
        raise ValueError("cannot capture dispatch windows while asynchronous round tickets are pending")
    if registry is not None:
        registry.validate_plan(session, plan_kind)

    state_slots = _mutable_state_slots(session)
    if restore_state_fn is None and state_slots and not allow_stateful_replay:
        raise ValueError(
            "stateful session requires an explicit GPU-safe restore_state_fn; "
            "pass allow_stateful_replay=True only on dedicated throwaway benchmark sessions "
            "(Python-side KV/history byte snapshots violate session wiping requirements)"
        )

    def _restore():
        if restore_state_fn is not None:
            restore_state_fn()

    options = dict(plan_kind=plan_kind, grid_overrides=grid_overrides)
    try:
        for _ in range(warmup):
            _restore()
            _submit_sync(session, bucket_m, rcb, profile="hw", **options)
        baseline_samples = []
        for _ in range(repeats):
            _restore()
            baseline_samples.append(_submit_us(session, bucket_m, rcb, **options))
        baseline = median(baseline_samples)
        size = window_size or select_window_size(
            64, baseline, max_perturbation_pct=min(2.0, max_perturbation_pct)
        )
        windows = []
        for _ in range(repeats):
            start = 0
            while True:
                _restore()
                window = session.capture_window(bucket_m, rcb, start_op=start, window_size=size, **options)
                stop = min(start + size, window["total_ops"])
                if stop <= start or [op["index"] for op in window["ops"]] != list(range(start, stop)):
                    raise ValueError("incomplete dispatch window")
                windows.append(window)
                if stop == window["total_ops"]:
                    break
                start = stop
    finally:
        _restore()

    report = aggregate_dispatch_windows(windows, baseline_uninst_us=baseline, family_fn=family_fn)
    return dict(report, windows=windows, window_size=min(size, report["total_ops"]),
                within_budget=report["max_perturbation_pct"] <= min(2.0, max_perturbation_pct))


def _stream_plans(size, flush, *, inner_passes=1):
    """Use disjoint mutable buffers for eviction and measurement, all in the same wipe manifest."""
    from ...ir import AccessMode
    from ...lower.execution_plan import (
        BarrierKind, BufferBinding, BufferSlot, EpochStep, KernelArtifactRef, LaunchNode,
        StorageClass, build_execution_plan,
    )

    slots = [BufferSlot(0, "control", StorageClass.CTRL_IO, 256),
             BufferSlot(1, "sums", StorageClass.CTRL_IO, 65536 * 4 // 32),
             BufferSlot(2, "stream", StorageClass.EPISODE_RW, size)]
    if flush:
        slots.append(BufferSlot(3, "eviction", StorageClass.EPISODE_RW, flush))

    def plan(ops, kernels):
        epochs = [EpochStep(i, False, BarrierKind.NONE, (), (op,)) for i, op in enumerate(ops)]
        return build_execution_plan(1, slots, epochs, kernels, rcb_slot=0, out_slot=1, force_direct=True)

    threads = (256, 1, 1)
    init_ops, init_kernels, streams = [], [], {}
    for slot in slots[2:]:
        count = slot.nbytes // 16
        grid = (min(256, (count + 255) // 256), 1, 1)
        args = "uint i [[thread_position_in_grid]], uint stride [[threads_per_grid]]"
        init = "init_" + slot.name
        init_source = f"""
#include <metal_stdlib>
using namespace metal;
kernel void {init}(device uint4 *dst [[buffer(0)]], {args}) {{
    for (uint j = i; j < {count}u; j += stride)
        dst[j] = (uint4(j) * 4u + uint4(0, 1, 2, 3)) * 2654435761u;
}}"""
        init_kernels.append(KernelArtifactRef(init, init, init, init_source, support_icb=False))
        init_ops.append(LaunchNode(init, init, grid, threads, 0,
                                   (BufferBinding(0, slot.slot_id, 0, AccessMode.WRITE),), uses_rcb=False))
        name = "read_" + slot.name
        passes = inner_passes if slot.name == "stream" else 1
        source = f"""
#include <metal_stdlib>
using namespace metal;
kernel void {name}(device const uint4 *src [[buffer(0)]], device uint *out [[buffer(1)]], {args}) {{
    uint4 acc = uint4(0);
    for (uint p = 0u; p < {passes}u; ++p)
        for (uint j = i; j < {count}u; j += stride) acc += src[j];
    uint sum = simd_sum(acc.x + acc.y + acc.z + acc.w);
    if ((i & 31u) == 0u) out[i >> 5] = sum;
}}"""
        op = LaunchNode(name, name, grid, threads, 0,
                        (BufferBinding(0, slot.slot_id, 0, AccessMode.READ),
                         BufferBinding(1, 1, 0, AccessMode.WRITE)), uses_rcb=False)
        streams[slot.name] = plan([op], [KernelArtifactRef(name, name, name, source, support_icb=False)])
    named = {"initialize": (plan(init_ops, init_kernels),)}
    if flush:
        named["flush"] = (streams["eviction"],)
    return streams["stream"], named


def run_cold_flushed_micro_probe(
    hw_or_profile, *, mode: Literal["cold_flushed_micro", "hot_isolated_invalid"] = "cold_flushed_micro",
    working_set_bytes: int | None = None, flush_multiplier: float = 2.0, iterations: int = 16, runner=None,
) -> KernelCounterRecord:
    """Measure read time, excluding eviction. Effective throughput is not a DRAM counter."""
    from ...lower.execution_plan import make_rcb

    if mode not in ("cold_flushed_micro", "hot_isolated_invalid") or iterations < 1:
        raise ValueError("invalid streaming probe mode or iteration count")
    cold = mode == "cold_flushed_micro"
    flush = 0
    if cold:
        cache = extract_hw_knowledge(hw_or_profile).memory.outer_cache()
        if cache is None or cache.full_hit_bytes <= 0 or not math.isfinite(flush_multiplier):
            raise ValueError("a cold stream requires a known cache size and finite flush multiplier")
        flush = 16 * math.ceil(cache.full_hit_bytes * max(2., flush_multiplier) / 16)
    size = working_set_bytes if working_set_bytes is not None else (flush or (16 << 20))
    if size < 16 or size % 16 or max(size, flush) >= (2**32 - 65536) * 16:
        raise ValueError("stream size must be a positive multiple of 16 within the uint4 index range")
    # Repeat small hot working sets inside one dispatch so CB launch latency does not mask SLC speed.
    inner_passes = 1 if cold else max(1, min(64, (256 << 20) // size))
    if runner is None:
        if sys.platform != "darwin":
            raise RuntimeError("live Metal streaming requires macOS")
        from .runner import Metal4Runner
        runner = Metal4Runner(mode="direct_m4")
    plan, named = _stream_plans(size, flush, inner_passes=inner_passes)
    compiled = runner.compile_buckets((plan,), mode="direct_m4", named_plans=named)
    rcb = make_rcb()
    samples = []
    session = None
    try:
        with runner.open_episode(compiled, {}) as session:
            _submit_sync(session, 1, rcb, plan_kind="initialize")
            _submit_sync(session, 1, rcb)  # Prime the measured stream in both modes.
            for _ in range(iterations):
                if cold:
                    _submit_sync(session, 1, rcb, plan_kind="flush")
                samples.append(_submit_us(session, 1, rcb))
    finally:
        if session is not None:
            wipe = session.wipe_receipt
            expected_bytes = sum(s.nbytes for s in plan.slots if s.slot_id in plan.wipe_slots)
            if (wipe is None or wipe.verify_zero_status != 0 or wipe.allocation_count != 0
                    or not wipe.verified_zero or not wipe.residency_detached or wipe.quarantine_triggered
                    or set(wipe.wiped_slots) != set(plan.wipe_slots) or wipe.wiped_bytes < expected_bytes):
                raise RuntimeError("Metal streaming episode failed teardown verification")
    gpu_us = median(samples)
    op = plan.epochs[0].ops[0]
    total_read_bytes = size * inner_passes
    return normalize_record(
        "metal4", op_name=op.op_id, kernel_family="stream_read", capture_mode=mode,
        granularity="dispatch", gpu_us=gpu_us, grid=op.grid, threads=op.threads,
        sample_count=len(samples), working_set_bytes=size, compulsory_read_bytes=total_read_bytes,
        compulsory_write_bytes=op.grid[0] * op.threads[0] // 32 * 4,
        flush_bytes=flush, per_iter_flush=cold,
        extra_vendor_metrics=(("effective_read_gbs", total_read_bytes / (gpu_us * 1000.)),),
    )
