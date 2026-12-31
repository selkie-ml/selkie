"""rocprofv3 dispatch receipts. Keep absent measurements distinct from zero."""

import csv
import io
import json
import math
import subprocess
from pathlib import Path
from tempfile import mkdtemp

from selkie.counters import normalize_record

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
            **trace,
            **data,
            **info,
            "kernel_name": kernels[info["kernel_id"]],
            "vgpr_count": callback.get("arch_vgpr_count"),
            "accum_vgpr_count": callback.get("accum_vgpr_count", info.get("accum_vgpr_count")),
        }
        for metric in callback["records"]:
            name = counters[_handle(metric["counter_id"])]
            yield dict(row, counter_name=name, counter_value=metric["value"])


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


def _record(row, raw, capture_mode):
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
    regs = row.get("vgpr_count", row.get("arch_vgpr_count"))
    # Preserve reported resource counts once per dispatch, even in long CSV.
    resources = {}
    for key in ("accum_vgpr_count", "agpr_count", "private_segment_size", "scratch_size"):
        if row.get(key) not in (None, "N/A"):
            resources[key.upper()] = int(row[key])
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
        "rocm_hip",
        op_name=name,
        kernel_family=row.get("kernel_family", name),
        capture_mode=capture_mode,
        granularity="dispatch",
        gpu_us=us,
        grid=groups,
        threads=threads,
        registers_per_thread=int(regs) if regs is not None else None,
        cycles=int(cycles) if cycles is not None and cycles.is_integer() else None,
        bytes_accessed=sum(measured) if measured else None,
        cache_hit_pct=cache,
        dram_read_gbs=None if read is None else read / (1000 * us),
        dram_write_gbs=None if write is None else write / (1000 * us),
        smem_bank_conflict_pct=pct(conflicts, get("SQ_INSTS_LDS")),
        tensor_unit_pct=density,
        extra_vendor_metrics=tuple(sorted({**resources, **raw}.items())),
    )


def _parse(rows, capture_mode):
    grouped = {}
    for index, source in enumerate(rows):
        row = {k.strip().lower(): v for k, v in source.items() if v is not None and v != ""}
        identity = tuple(_handle(row.get(key)) for key in ("process_id", "agent_id", "queue_id"))
        key = (*identity, row.get("dispatch_id", row.get("start_timestamp", index)))
        prior, metrics = grouped.setdefault(key, (row, {}))
        if prior.get("kernel_name") != row.get("kernel_name") or _duration(prior) != _duration(row):
            raise ValueError("inconsistent dispatch identity")
        if "counter_name" in row:
            pairs = [(row["counter_name"], row.get("counter_value"))]
        elif "counters" in row:
            counters = row["counters"]
            pairs = (
                counters.items()
                if isinstance(counters, dict)
                else ((entry["name"], entry["value"]) for entry in counters)
            )
        else:
            pairs = (
                (k, v)
                for k, v in source.items()
                if k.upper().startswith(("SQ_", "TCC_", "GRBM_", "TA_", "FETCH_", "WRITE_"))
            )
        for name, value in pairs:
            if value in (None, "", "N/A"):
                continue
            number = float(value)
            if isinstance(value, bool) or not math.isfinite(number) or number < 0:
                raise ValueError(f"invalid counter {name}")
            # Per-instance values can repeat under one counter handle.
            metrics[name] = metrics.get(name, 0.0) + number
    return tuple(_record(row, metrics, capture_mode) for row, metrics in grouped.values())


def parse_rocprof_csv(payload, *, capture_mode="in_situ_whole_graph"):
    """Read long counter_collection CSV or a wide dispatch table."""
    if isinstance(payload, Path):
        payload = payload.read_text()
    return _parse(csv.DictReader(io.StringIO(payload.lstrip("\ufeff"))), capture_mode)


def parse_rocprof_json(payload, *, capture_mode="in_situ_whole_graph"):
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
                for record in _parse(_sdk_rows(process), capture_mode)
            )
        payload = payload.get("dispatches", payload.get("counter_collection", [payload]))
    return _parse(payload, capture_mode)


def _pass(bench, kernel, out, variant, iters, counters):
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
    subprocess.run(cmd, check=True)
    records = tuple(
        record
        for path in sorted(run.rglob("*counter_collection.csv"))
        for record in parse_rocprof_csv(path, capture_mode="hot_isolated_invalid")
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


def run_rocprof_capture(bench, kernel, out_dir, variant=0, iters=3):
    """Retry unsupported WRITE_SIZE and split incompatible counter groups.

    Each dispatch keeps its own timing. Never combine rates from different runs.
    """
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
            return _pass(bench, kernel, out, variant, iters, group + matrix)
        except (subprocess.CalledProcessError, RuntimeError):
            continue
    groups = (
        ("SQ_WAVES", "SQ_WAVES_EQ_64", "SQ_INSTS_MFMA", "SQ_BUSY_CU_CYCLES", *matrix),
        ("SQ_INSTS_LDS", "SQ_LDS_BANK_CONFLICT", "SQ_LDS_ADDR_CONFLICT"),
        ("TCC_HIT_sum", "TCC_MISS_sum", "TA_BUSY_avr", "GRBM_COUNT"),
        ("FETCH_SIZE", "TCC_EA0_WRREQ", "TCC_EA0_RDREQ"),
    )
    return tuple(record for group in groups for record in _pass(bench, kernel, out, variant, iters, group))


def capture_with_stalls(bench, kernel, out_dir, variant=2, iters=3):
    """Isolate optional counters so an unsupported name cannot drop the main pass."""
    records = list(run_rocprof_capture(bench, kernel, out_dir, variant, iters))
    for counter in STALL_PMC:
        try:
            records.extend(_pass(bench, kernel, Path(out_dir), variant, iters, (counter,)))
        except (subprocess.CalledProcessError, RuntimeError):
            continue
    return tuple(records)


def diagnose_rocm_counters(records, profile):
    """Run the shared rewrite rules locally against a supplied hardware profile."""
    from selkie.lower.counter_guided import diagnose_rewrites

    return diagnose_rewrites(records, profile)
