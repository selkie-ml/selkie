"""rocprofv3 dispatch receipts. Keep absent measurements distinct from zero."""

import csv
import io
import json
import math
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import mkdtemp

from selkie.counters import CAPTURE_MODES, CaptureMode, normalize_record

from . import _require_platform


@dataclass(frozen=True, slots=True)
class RocmCaptureEvidence:
    mode: CaptureMode
    run_id: str
    pass_id: str
    per_iter_flush: bool = False
    flush_bytes: int = 0
    working_set_bytes: int = 0
    graph_working_set_bytes: int = 0
    perturbation_pct: float | None = None
    whole_graph_verified: bool = False
    cache_bytes: int = 0


def resolve_rocm_capture_mode(evidence: RocmCaptureEvidence | None,
                              fallback: CaptureMode = "hot_isolated_invalid") -> CaptureMode:
    if evidence is None:
        if fallback not in CAPTURE_MODES:
            raise ValueError("invalid fallback capture mode")
        return fallback
    e = evidence
    if (not isinstance(e, RocmCaptureEvidence) or type(e.mode) is not str or e.mode not in CAPTURE_MODES or
            any(type(s) is not str or not s.strip() for s in (e.run_id, e.pass_id)) or
            any(type(n) is not int or n < 0 for n in
                (e.flush_bytes, e.cache_bytes, e.working_set_bytes, e.graph_working_set_bytes)) or
            type(e.per_iter_flush) is not bool or type(e.whole_graph_verified) is not bool or
            e.whole_graph_verified != (e.mode == "in_situ_whole_graph") or
            e.perturbation_pct is not None and (type(e.perturbation_pct) not in (int, float)
                                               or not math.isfinite(e.perturbation_pct))):
        raise ValueError("invalid or contradictory rocprof capture evidence")
    if e.mode == "cold_flushed_micro" and (not e.cache_bytes or not e.per_iter_flush or e.flush_bytes < 2*e.cache_bytes):
        return "hot_isolated_invalid"
    return e.mode


STALL_PMC = ("SQ_INSTS_VALU", "SQ_WAIT_INST_LDS", "SQ_WAIT_INST_VMEM")
PMC = (
    "SQ_WAVES",
    "SQ_INSTS_MFMA",
    "SQ_INSTS_LDS",
    "SQ_LDS_BANK_CONFLICT",
    "TCC_HIT_sum",
    "TCC_MISS_sum",
    "FETCH_SIZE",
    "WRITE_SIZE",
    "GRBM_COUNT",
    "SQ_BUSY_CU_CYCLES",
    "SQ_WAVES_EQ_64",
    "SQ_LDS_ADDR_CONFLICT",
    "TA_BUSY_avr",
)


def _handle(value):
    return value["handle"] if isinstance(value, dict) else value


def _sdk_rows(process):
    counters = {_handle(c["id"]): c["name"] for c in process["counters"]}
    kernels = {
        k["kernel_id"]: k.get("formatted_kernel_name") or k["kernel_name"]
        for k in process["kernel_symbols"]
    }
    traces = {
        d["dispatch_info"]["dispatch_id"]: d
        for d in process.get("buffer_records", {}).get("kernel_dispatch", ())
    }
    for callback in process["callback_records"]["counter_collection"]:
        data = callback["dispatch_data"]
        info = data["dispatch_info"]
        trace = traces.get(info["dispatch_id"], {})
        row = {
            "process_id": process.get("pid", process.get("process_id")),
            **trace,
            **data,
            **info,
            "kernel_name": kernels[info["kernel_id"]],
            "vgpr_count": callback.get("arch_vgpr_count", callback.get("vgpr_count",
                info.get("vgpr_count", info.get("arch_vgpr_count")))),
            "scratch_size": callback.get("scratch_size", info.get("scratch_size", trace.get("scratch_size"))),
            "accum_vgpr_count": callback.get("accum_vgpr_count", info.get("accum_vgpr_count")),
        }
        for metric in callback["records"]:
            name = counters[_handle(metric["counter_id"])]
            yield dict(row, counter_name=name, counter_value=metric["value"],
                       instance_id=metric.get("instance_id", metric.get("instance")))


def _shape(value):
    if isinstance(value, dict):
        return tuple(int(value[axis]) for axis in "xyz")
    if isinstance(value, (list, tuple)):
        return tuple(map(int, value))
    return (int(value), 1, 1)


def _duration(row):
    if "gpu_us" in row:
        return float(row["gpu_us"])
    if "duration_ns" in row:
        return float(row["duration_ns"]) / 1000
    start = row.get("start_timestamp", row.get("start_ns"))
    end = row.get("end_timestamp", row.get("end_ns"))
    if start is None or end is None:
        raise ValueError("missing dispatch timestamps")
    return (int(end) - int(start)) / 1000


def _record(row, raw, capture_mode, *, evidence: RocmCaptureEvidence | None = None):
    capture_mode = resolve_rocm_capture_mode(evidence, capture_mode)
    scope = {k: _handle(row[k]) for k in ("process_id", "agent_id", "queue_id") if k in row}
    if evidence:
        scope.update(run_id=evidence.run_id, pass_id=evidence.pass_id)
    # Dispatch numbers are process-local. Legacy unscoped SDK exports lack a run identity.
    if scope and "dispatch_id" in row:
        scope["dispatch_id"] = row["dispatch_id"]

    def get(*names):
        return next((metrics[k] for k in names if k in metrics), None)

    def pct(n, d):
        return min(100.0, 100.0 * n / d) if n is not None and d else None

    def traffic(size, requests):
        # Derived size counters are KiB. Without a size breakdown, approximate
        # each external request as one 64-byte line.
        kib = get(size)
        count = get(requests + "_SUM", requests)
        if kib is not None:
            return round(kib * 1024)
        return None if count is None else round(count * 64)

    metrics = {k.upper(): v for k, v in raw.items()}
    name = row.get("kernel_name") or row.get("kernel") or row.get("name")
    us = _duration(row)
    if not math.isfinite(us) or us <= 0:
        raise ValueError("invalid dispatch duration")
    hit = get("TCC_HIT_SUM", "TCC_HIT")
    miss = get("TCC_MISS_SUM", "TCC_MISS")
    cache = None if hit is None or miss is None else pct(hit, hit + miss)
    read = traffic("FETCH_SIZE", "TCC_EA0_RDREQ")
    write = traffic("WRITE_SIZE", "TCC_EA0_WRREQ")
    measured = [amount for amount in (read, write) if amount is not None]
    mfma = get("SQ_INSTS_MFMA")
    if mfma is None:
        kinds = [v for k, v in metrics.items() if k.startswith("SQ_INSTS_VALU_MFMA_") and "_MOPS_" not in k]
        mfma = sum(kinds) if kinds else None
    # Instruction density is a proxy for tensor activity.
    density = pct(mfma, get("SQ_BUSY_CU_CYCLES", "GRBM_COUNT"))
    conflicts = get("SQ_LDS_BANK_CONFLICT", "SQ_LDS_ADDR_CONFLICT")
    regs = row.get("vgpr_count", row.get("arch_vgpr_count", get("VGPR_COUNT")))
    # Preserve reported resource counts once per dispatch, even in long CSV.
    resources = {}
    for key in ("accum_vgpr_count", "agpr_count", "private_segment_size", "scratch_size"):
        value = row.get(key, get(key.upper()))
        if value not in (None, "N/A"):
            resources[key.upper()] = int(value)
    if regs not in (None, "N/A"):
        resources["VGPR_Count"] = int(regs)
    if evidence or scope:
        for direction, size, count in (("read", "FETCH_SIZE", read), ("write", "WRITE_SIZE", write)):
            if count is not None:
                source = size + "_KiB" if get(size) is not None else "estimated_64B_requests"
                resources[f"dram_{direction}_bytes"] = count
                resources[f"dram_{direction}_bytes_from_{source}"] = count
        if density is not None:
            resources["mfma_instruction_density_pct"] = density
        if mfma is not None and get("SQ_WAVES"):
            resources["mfma_per_wave"] = mfma / get("SQ_WAVES")
    cycles = get("GRBM_COUNT")

    # The SDK counts work items. The shared schema counts workgroups.
    def shape(key):
        if key + "_x" in row:
            return tuple(int(row.get(key + "_" + axis, 1)) for axis in "xyz")
        return _shape(row.get(key, 1))

    work = shape("grid_size")
    threads = shape("workgroup_size")
    if min(threads) < 1:
        raise ValueError("invalid workgroup size")
    groups = tuple((n + t - 1) // t for n, t in zip(work, threads, strict=True))
    return normalize_record(
        "rocm_hip", capture_source="rocprofv3", capture_backend="rocm_hip",
        op_ids=tuple(f"{k}={v}" for k, v in scope.items()),
        per_iter_flush=bool(evidence and evidence.per_iter_flush),
        flush_bytes=evidence.flush_bytes if evidence else 0,
        working_set_bytes=evidence.working_set_bytes if evidence else 0,
        graph_working_set_bytes=evidence.graph_working_set_bytes if evidence else 0,
        perturbation_pct=evidence.perturbation_pct if evidence else None,
        op_name=name,
        kernel_family=row.get("kernel_family", name),
        capture_mode=capture_mode,
        granularity="dispatch",
        gpu_us=us,
        grid=groups,
        threads=threads,
        registers_per_thread=resources.get("VGPR_Count"),
        cycles=int(cycles) if cycles is not None and cycles.is_integer() else None,
        bytes_accessed=sum(measured) if measured else None,
        cache_hit_pct=cache,
        dram_read_gbs=None if read is None else read / (1000 * us),
        dram_write_gbs=None if write is None else write / (1000 * us),
        smem_bank_conflict_pct=pct(conflicts, get("SQ_INSTS_LDS")),
        tensor_unit_pct=density,
        extra_vendor_metrics=tuple(sorted({**raw, **resources}.items())),
    )


def _instance(row, default=None):
    for key in ("instance_id", "instance", "hardware_instance", "counter_instance_id"):
        if row.get(key) not in (None, ""):
            return str(_handle(row[key])).strip() or None
    return default


def _parse(rows, capture_mode, *, evidence: RocmCaptureEvidence | None = None):
    resolve_rocm_capture_mode(evidence, capture_mode)
    seen = {}
    grouped = {}
    for index, source in enumerate(rows):
        row = {k.strip().lower(): v for k, v in source.items() if v is not None and v != ""}
        if "pid" in row:
            row.setdefault("process_id", row["pid"])
        identity = tuple(_handle(row.get(key)) for key in ("process_id", "agent_id", "queue_id"))
        key = (*identity, row.get("dispatch_id", row.get("start_timestamp", index)))
        prior, metrics = grouped.setdefault(key, (row, {}))
        if prior.get("kernel_name") != row.get("kernel_name") or _duration(prior) != _duration(row):
            raise ValueError("inconsistent dispatch identity")
        instance = _instance(row)
        if "counter_name" in row:
            pairs = [(row["counter_name"], row.get("counter_value"), instance)]
        elif "counters" in row:
            counters = row["counters"]
            pairs = (
                ((name, value, instance) for name, value in counters.items())
                if isinstance(counters, dict)
                else ((entry["name"], entry["value"], _instance(entry, instance)) for entry in counters)
            )
        else:
            pairs = (
                (k, v, instance)
                for k, v in source.items()
                if k.upper().startswith(("SQ_", "TCC_", "GRBM_", "TA_", "FETCH_", "WRITE_"))
            )
        for name, value, instance_id in pairs:
            if value in (None, "", "N/A"):
                continue
            number = float(value)
            if isinstance(value, bool) or not math.isfinite(number) or number < 0:
                raise ValueError(f"invalid counter {name}")
            if name.upper() in ("SCRATCH_SIZE", "VGPR_COUNT", "ACCUM_VGPR_COUNT", "PRIVATE_SEGMENT_SIZE"):
                if not number.is_integer():
                    raise ValueError("non-integral kernel resource count")
                name = "VGPR_Count" if name.upper() == "VGPR_COUNT" else name.upper()
            name, values = seen.setdefault((key, name.casefold()), (name, {}))
            if values and (None in values) != (instance_id is None):
                raise ValueError("mixed aggregate and per-instance rocprof counter")
            if instance_id in values:
                if instance_id is not None or values[instance_id] != number:
                    raise ValueError("conflicting duplicate rocprof counter")
                continue
            values[instance_id] = number
            metrics[name] = metrics.get(name, 0.0) + number
    return tuple(_record(row, metrics, capture_mode, evidence=evidence) for row, metrics in grouped.values())


def parse_rocprof_csv(payload, *, capture_mode="in_situ_whole_graph", evidence: RocmCaptureEvidence | None = None):
    """Read long counter_collection CSV or a wide dispatch table."""
    if isinstance(payload, Path):
        payload = payload.read_text()
    return _parse(csv.DictReader(io.StringIO(payload.lstrip("\ufeff"))), capture_mode, evidence=evidence)


def parse_rocprof_json(payload, *, capture_mode="in_situ_whole_graph", evidence: RocmCaptureEvidence | None = None):
    """Join SDK counter callbacks to dispatch timing or parse flat dispatch rows."""
    if isinstance(payload, Path):
        payload = payload.read_text()
    if isinstance(payload, (str, bytes)):
        payload = json.loads(payload)
    if isinstance(payload, dict):
        if "rocprofiler-sdk-tool" in payload:
            return tuple(
                record
                for process in payload["rocprofiler-sdk-tool"]
                for record in _parse(_sdk_rows(process), capture_mode, evidence=evidence)
            )
        payload = payload.get("dispatches", payload.get("counter_collection", [payload]))
    return _parse(payload, capture_mode, evidence=evidence)


def _pass(bench, kernel, out, variant, iters, counters, *, evidence: RocmCaptureEvidence | None = None, timeout_s=None):
    resolve_rocm_capture_mode(evidence)
    if evidence and (evidence.mode != "hot_isolated_invalid" or evidence.per_iter_flush or evidence.flush_bytes):
        raise ValueError("isolated rocm_prof_bench cannot verify graph execution or cache eviction")
    if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError("expected a positive finite timeout")
    run = Path(mkdtemp(dir=out, prefix="rocprof_"))
    cmd = [
        "/usr/bin/rocprofv3",
        "--pmc",
        *counters,
        "--output-directory",
        str(run),
        "--output-format",
        "csv",
        "--",
        str(bench),
        "--kernel",
        kernel,
        "--variant",
        str(variant),
        "--iters",
        str(iters),
    ]
    subprocess.run(cmd, check=True, **({"timeout": timeout_s} if timeout_s is not None else {}))
    records = tuple(
        record
        for path in sorted(run.rglob("*counter_collection.csv"))
        for record in parse_rocprof_csv(path, capture_mode="hot_isolated_invalid", evidence=evidence)
    )
    requested = {counter.upper() for counter in counters}
    if not any(name.upper() in requested for r in records for name, _ in r.extra_vendor_metrics):
        raise RuntimeError("rocprofv3 returned no counter measurements")
    # The executable issues one warm-up followed by exactly these dispatches.
    # Discard initialization kernels and the warm-up but retain all raw CSVs.
    per_step = {"cascade": 2, "cascade_prefetch": 2, "deltanet": 2, "moe": 3}.get(kernel, 1)
    if kernel.endswith("_streamk"):
        per_step = 3  # Both profile sizes launch a DP prefix, Stream-K tail and reduction.
    return records[-iters * per_step :]


def _pass_options(evidence, timeout_s, suffix=None):
    options = {}
    if evidence is not None:
        options["evidence"] = evidence if suffix is None else replace(
            evidence, pass_id=f"{evidence.pass_id}-{suffix}")
    if timeout_s is not None:
        options["timeout_s"] = timeout_s
    return options


def run_rocprof_capture(bench, kernel, out_dir, variant=0, iters=3, *,
                        evidence: RocmCaptureEvidence | None = None, timeout_s=None):
    """Retry unsupported WRITE_SIZE and split incompatible counter groups.

    Each dispatch keeps its own timing. Never combine rates from different runs.
    """
    _require_platform()
    if type(variant) is not int or variant not in (0, 1, 2) or type(iters) is not int or iters <= 0:
        raise ValueError("invalid variant or iterations")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kind = kernel.removeprefix("p3_").split("_gemm")[0]
    suffix = {"bf16": "BF16", "fp8": "F8", "i8": "I8"}.get(kind)
    if kernel.startswith(("q4_bf16_", "bf16_lmhead_")) and not kernel.endswith("_vec"):
        suffix = "BF16"
    matrix = () if not suffix else ("SQ_INSTS_VALU_MFMA_" + suffix,)
    fallback = tuple("TCC_EA0_WRREQ" if c == "WRITE_SIZE" else c for c in PMC)
    for group in (PMC, fallback):
        try:
            return _pass(bench, kernel, out, variant, iters, group + matrix, **_pass_options(evidence, timeout_s))
        except (subprocess.CalledProcessError, RuntimeError):
            continue
    groups = (
        ("SQ_WAVES", "SQ_WAVES_EQ_64", "SQ_INSTS_MFMA", "SQ_BUSY_CU_CYCLES", *matrix),
        ("SQ_INSTS_LDS", "SQ_LDS_BANK_CONFLICT", "SQ_LDS_ADDR_CONFLICT"),
        ("TCC_HIT_sum", "TCC_MISS_sum", "TA_BUSY_avr", "GRBM_COUNT"),
        ("FETCH_SIZE", "TCC_EA0_WRREQ", "TCC_EA0_RDREQ"),
    )
    return tuple(record for index, group in enumerate(groups) for record in _pass(
        bench, kernel, out, variant, iters, group, **_pass_options(evidence, timeout_s, index)))


def capture_with_stalls(bench, kernel, out_dir, variant=2, iters=3, *,
                        evidence: RocmCaptureEvidence | None = None, timeout_s=None):
    """Isolate optional counters so an unsupported name cannot drop the main pass."""
    records = list(run_rocprof_capture(bench, kernel, out_dir, variant, iters, evidence=evidence, timeout_s=timeout_s))
    for counter in STALL_PMC:
        try:
            records.extend(_pass(bench, kernel, Path(out_dir), variant, iters, (counter,),
                                 **_pass_options(evidence, timeout_s, counter)))
        except (subprocess.CalledProcessError, RuntimeError):
            continue
    return tuple(records)


def diagnose_rocm_counters(records, profile):
    """Run the shared rewrite rules locally against a supplied hardware profile."""
    from selkie.lower.counter_guided import diagnose_rewrites

    return diagnose_rewrites(records, profile)


def rocm_record_to_counter_sample(record, *, sku, kernel_class, group_id, candidate_id,
                                  static_attrs=None, raw_us=(), anchor_drift_pct=None, parity_ok=None,
                                  tier="tier1_diagnostic", diagnostic_only=True):
    """Profiler replays never constitute Tier-0 evidence, even with verified eviction."""
    from selkie.counters import timing_quality
    from selkie.target import CounterSample

    attrs = dict(static_attrs or {})
    attrs.update(diagnostic_only=True, capture_source="rocprofv3", op_ids=record.op_ids,
                 scratch_bytes=record.scratch_bytes, regs=record.registers_per_thread)
    metrics = {k.upper(): v for k, v in record.extra_vendor_metrics}
    for direction, key, rate in (("read", "FETCH_SIZE", record.dram_read_gbs),
                                 ("write", "WRITE_SIZE", record.dram_write_gbs)):
        if rate is not None:
            attrs[f"dram_{direction}_bytes"] = round(rate * 1000 * record.gpu_us)
            attrs[f"dram_{direction}_source"] = key + "_KiB" if key in metrics else "estimated_64B_requests"
    return CounterSample("tier1_diagnostic", sku, kernel_class, group_id, candidate_id, record.gpu_us,
                         record.perturbation_pct, anchor_drift_pct, **timing_quality(raw_us),
                         diagnostic_only=True, static_attrs=attrs, raw_us=tuple(raw_us),
                         parity_ok=parity_ok, record=record)
