"""Process counters and offline Instruments CPU Counters trace summaries."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
import ctypes
import errno
from functools import lru_cache
import json
from math import isfinite
from numbers import Real
import os
from pathlib import Path
import platform
import re
import sys
import stat
import struct
import subprocess
import tempfile
from time import perf_counter_ns
from typing import Any, Protocol, TypeVar
import xml.etree.ElementTree as ET

try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import resource
except ImportError:
    resource = None

from ...counters import CaptureMode, CounterGranularity, KernelCounterRecord, normalize_record
from .runner import rusage_delta


__all__ = (
    "COUNTING_MODES", "build_recording_options", "rusage_delta", "measure_with_rusage",
    "parse_xctrace_xml", "normalize_cpu_sme_record", "capture_xctrace_cpu_counters",
    "PerfCounterProvider", "try_open_perf", "measure_with_perf", "cpu_vendor",
)

COUNTING_MODES = (
    "bottlenecks", "sme_streaming", "l1d_miss_sampling", "delivery", "processing",
    "discarded_sampling", "discarded_indirect_sampling",
)

_T = TypeVar("_T")


class _Runner(Protocol):
    def rusage_snapshot(self) -> Mapping[str, Any]: ...


def build_recording_options(
    counting_mode: str, *, process_bucket_ms: int = 10, high_frequency: bool = False,
    counting_level: str = "EL0",
) -> dict[str, Any]:
    """Return the guided CPU Counters recording options accepted by xctrace."""
    if counting_mode not in COUNTING_MODES:
        raise ValueError(f"unknown CPU counting mode {counting_mode!r}")
    if type(process_bucket_ms) is not int or process_bucket_ms <= 0:
        raise ValueError("process_bucket_ms must be a positive integer")
    if type(high_frequency) is not bool or not isinstance(counting_level, str) or not counting_level:
        raise ValueError("expected boolean high_frequency and nonempty counting_level")
    return {"CPU Counters": {
        "allEventsAndFormulas": [],
        "configurationType": {"guided": {}},
        "countingLevel": counting_level,
        "pmiEventAliasOrMnemonic": "",
        "pmiThreshold": 1_000_000,
        "processBucketSize": process_bucket_ms,
        "sampleByTime": True,
        "selectedCountingMode": {"analysisMode": "bottleneck", "countingMode": counting_mode},
        "useDebuggingInformation": False,
        "useHighFrequencyForGuidedMode": high_frequency,
        "useHighFrequencyForManualMode": False,
    }}


def measure_with_rusage(fn: Callable[[], _T], runner: _Runner | None = None) -> tuple[_T, dict[str, Any]]:
    """Measure a single synchronous call, including on a wall-clock-only runner."""
    if runner is None:
        from .runner import CpuSmeRunner
        runner = CpuSmeRunner()
    before = runner.rusage_snapshot()
    linux = (resource is not None and sys.platform.startswith("linux")
             and not before.get("available", before.get("supported")))
    if linux:
        start = resource.getrusage(resource.RUSAGE_SELF)
    result = fn()
    delta = rusage_delta(before, runner.rusage_snapshot())
    if linux:
        end = resource.getrusage(resource.RUSAGE_SELF)
        delta.update(d_user_ns=round((end.ru_utime-start.ru_utime)*1e9),
                     d_system_ns=round((end.ru_stime-start.ru_stime)*1e9))
    return result, delta


@lru_cache(maxsize=1)
def cpu_vendor():
    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64") or machine.startswith("arm"):
        return "apple" if sys.platform == "darwin" else "arm"
    if machine in ("x86_64", "amd64", "i386", "i686"):
        if sys.platform == "darwin":
            return "intel"
        info = platform.processor()
        if sys.platform != "win32":
            try:
                with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
                    info = f.read(4096)
            except OSError:
                pass
        if "AuthenticAMD" in info:
            return "amd"
        if "GenuineIntel" in info:
            return "intel"
    return "generic"


_OPTIONAL_PERF_ERRORS = {errno.EACCES, errno.EPERM, errno.ENOSYS, errno.ENODEV,
                         getattr(errno, "EOPNOTSUPP", errno.ENOSYS)}
_denied_pid = None


def _perf_event_open(event, leader):
    nr = {"x86_64": 298, "aarch64": 241, "arm64": 241, "riscv64": 241}.get(platform.machine())
    if sys.platform != "linux" or nr is None or fcntl is None:
        raise OSError(errno.ENOSYS, "perf_event_open")
    # PERF_ATTR_SIZE_VER0, PERF_TYPE_HARDWARE. Start disabled, EL0 only.
    attr = ctypes.create_string_buffer(64)
    struct.pack_into("=IIQ", attr, 0, 0, len(attr), event)
    struct.pack_into("=Q", attr, 40, 1 | 1 << 5 | 1 << 6)
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.argtypes = [ctypes.c_long, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_ulong]
    syscall.restype = ctypes.c_long
    return syscall(nr, ctypes.byref(attr), 0, -1, leader, 8)  # PERF_FLAG_FD_CLOEXEC


def _checked(value):
    if value == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return value


class PerfCounterProvider:
    """One calling-thread event group. Worker-pool IPC is not implied."""

    def __init__(self, opener=None):
        self.available = False
        self._stack = ExitStack()
        self._opener = opener or _perf_event_open

    def close(self):
        self.available = False
        self._stack.close()

    def _optional(self, operation):
        global _denied_pid
        try:
            return operation()
        except OSError as exc:
            if not isinstance(exc, PermissionError) and exc.errno not in _OPTIONAL_PERF_ERRORS:
                raise
            _denied_pid = os.getpid()
            self.close()

    def _open(self):
        self.cycles = _checked(self._opener(0, -1))
        self._stack.callback(os.close, self.cycles)
        self.instructions = _checked(self._opener(1, self.cycles))
        self._stack.callback(os.close, self.instructions)
        self.available = True
        self._stack.callback(setattr, self, "available", False)

    def open(self):
        if fcntl is None or sys.platform == "win32":
            return self
        if not self.available and _denied_pid != os.getpid():
            try:
                self._optional(self._open)
            except BaseException:
                self.close()
                raise
        return self

    def _read(self):
        _checked(fcntl.ioctl(self.cycles, 0x2401, 1))  # DISABLE, GROUP
        data = [_checked(os.read(fd, 8)) for fd in (self.cycles, self.instructions)]
        if all(len(item) == 8 for item in data):
            cycles, instructions = (int.from_bytes(item, sys.byteorder) for item in data)
            if cycles:
                return dict(available=True, d_cycles=cycles, d_instructions=instructions,
                            ipc=instructions / cycles)

    def measure(self, fn):
        with self._stack:
            self.open()
            if self.available:
                self._optional(lambda: _checked(fcntl.ioctl(self.cycles, 0x2400, 1)))  # ENABLE, GROUP
            start = perf_counter_ns()
            result = fn()
            elapsed = perf_counter_ns() - start
            delta = self._optional(self._read) if self.available else None
            if delta is None:
                delta = dict(available=False, d_cycles=None, d_instructions=None, ipc=None)
            return result, dict(delta, d_wall_ns=elapsed)


def try_open_perf(opener=None):
    return PerfCounterProvider(opener).open()


def measure_with_perf(fn, provider=None, *, opener=None):
    return (provider or PerfCounterProvider(opener)).measure(fn)


def _xml(xml: str) -> ET.Element:
    """Resolve Instruments' interned values, including nested and forward references."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError(f"invalid xctrace XML: {exc}") from exc
    nodes = list(root.iter())
    ids = {node.attrib["id"]: node for node in nodes if "id" in node.attrib}
    for node in nodes:
        for index, child in enumerate(node):
            ref = child.get("ref")
            if ref is not None:
                if ref not in ids:
                    raise ValueError(f"unresolved xctrace XML reference {ref!r}")
                node[index] = ids[ref]
    return root


def _text(node: ET.Element | None) -> str:
    if node is None:
        return ""
    return (node.text or "").strip() or node.get("fmt", "")


def _precise(row: ET.Element) -> bool:
    return _text(row.find("boolean")).lower() in {"true", "yes", "1"}


def _duration(row: ET.Element) -> int:
    return int(_text(row.find("duration")) or 0)


def _pid(process: ET.Element) -> int | None:
    value = process.get("pid") or _text(process.find("pid"))
    if value:
        return int(value)
    match = re.search(r"\((\d+)\)$", process.get("fmt", ""))
    return int(match[1]) if match else None


def _target_pid(toc: ET.Element, executable: str | None = None) -> int | None:
    processes = toc.findall(".//target/process") or toc.findall(".//process")
    if executable and len(processes) > 1:
        name = Path(executable).name
        processes = [p for p in processes if p.get("name") == name or Path(p.get("path", "")).name == name]
    pids = {_pid(p) for p in processes} - {None}
    return pids.pop() if len(pids) == 1 else None


def _rows(xml: str | None, pid: int | None = None) -> list[ET.Element]:
    if not xml:
        return []
    rows = _xml(xml).findall(".//row")
    if pid is None:
        return rows
    return [row for row in rows if (p := row.find("process")) is not None and _pid(p) == pid]


def _values(row: ET.Element) -> list[int]:
    return [int(v) for v in _text(row.find("uint64-array")).split()]


def _counter_metrics(rows: list[ET.Element]) -> dict[str, Any]:
    precise = [row for row in rows if _precise(row)]
    totals: list[int] = []
    weighted: list[int] = []
    durations: list[int] = []
    for row in precise or rows:
        duration = _duration(row)
        for index, value in enumerate(_values(row)):
            if index == len(totals):
                totals.append(0)
                weighted.append(0)
                durations.append(0)
            totals[index] += value
            weighted[index] += value * duration
            durations[index] += duration
    return {
        "row_count": len(rows), "is_precise_count": len(precise), "totals": totals,
        "weighted_averages": [v / d if d else None for v, d in zip(weighted, durations)],
    }


def _remark(row: ET.Element) -> dict[str, Any]:
    name = row.find("recount-remark-name")
    mode = row.find("next-counting-mode")
    if mode is None and name is not None:
        mode = name.find("next-counting-mode")
    mode_fields = mode.findall("string") if mode is not None else []
    core = _text(row.find("core"))
    return {
        "name": _text(row.find("recount-remark-name/string")) or _text(name),
        "severity": _text(row.find("event-concept")),
        "core": int(core) if core else None, "is_precise": _precise(row),
        "duration_ns": _duration(row),
        "suggested_next_mode": _text(mode_fields[1]) if len(mode_fields) > 1 else _text(mode) or None,
        "synopsis": _text(row.find("string")),
    }


def _core_times(rows: list[ET.Element]) -> dict[str, int | float]:
    if not rows:
        return {}
    super_ns = perf_ns = 0
    for row in rows:
        values = _values(row)
        if len(values) >= 2:
            super_ns += values[0]
            perf_ns += values[1]
    total = super_ns + perf_ns
    return {
        "super_ns": super_ns, "performance_ns": perf_ns,
        "super_core_pct": 100 * super_ns / total if total else 0.0,
        "perf_core_pct": 100 * perf_ns / total if total else 0.0,
    }


def _usage(rows: list[ET.Element]) -> dict[str, float]:
    samples = [(float(_text(cpu)), _duration(row)) for row in rows
               if (cpu := row.find("system-cpu-percent")) is not None]
    duration = sum(d for _, d in samples)
    if not duration:
        return {}
    return {
        "cpu_usage_pct": sum(v * d for v, d in samples) / duration,
        "max_cpu_usage_pct": max(v for v, _ in samples),
    }


def parse_xctrace_xml(
    toc_xml: str, *, counter_metrics_xml: str | None = None, remarks_xml: str | None = None,
    core_type_xml: str | None = None, cpu_usage_xml: str | None = None,
    counting_mode: str = "bottlenecks", target_pid: int | None = None,
) -> dict[str, Any]:
    """Summarize process tables for one PID. RemarksByCore is device-wide."""
    toc = _xml(toc_xml)
    if target_pid is None:
        target_pid = _target_pid(toc)
    remarks = [_remark(row) for row in _rows(remarks_xml)]
    return {
        "counting_mode": counting_mode, "target_pid": target_pid,
        "device_core_types": {c.attrib["name"]: int(c.attrib["count"])
                              for c in toc.iter("core-type")},
        "counter_metrics": _counter_metrics(_rows(counter_metrics_xml, target_pid)),
        "remarks": remarks,
        "remark_counts": dict(Counter(r["name"] for r in remarks)),
        "core_type_ns": _core_times(_rows(core_type_xml, target_pid)),
        "cpu_usage": _usage(_rows(cpu_usage_xml, target_pid)),
    }


def normalize_cpu_sme_record(
    op_name: str, *, wall_us: float, kernel_family: str | None = None,
    rusage: Mapping[str, Any] | None = None, xctrace: Mapping[str, Any] | None = None,
    counting_mode: str | None = None, capture_mode: CaptureMode = "in_situ_whole_graph",
    granularity: CounterGranularity = "family", expected_ops: int = 0,
    working_set_bytes: int = 0, dispatch_count: int = 1, workers: int = 1,
    extra_metrics: Mapping[str, float] | None = None, vendor: str | None = None,
) -> KernelCounterRecord:
    """Use wall time for the shared duration field and preserve raw CPU units."""
    metrics: dict[str, Any] = {f"cpu_sme.{k.removeprefix('cpu_sme.')}": v
                               for k, v in (extra_metrics or {}).items()
                               if isinstance(k, str) and k.strip()}
    metrics.update({"cpu_sme.wall_us": wall_us, "cpu_sme.workers": workers})
    cycles = instructions = ipc = None
    if rusage:
        for key in ("d_user_ns", "d_system_ns", "d_wall_ns"):
            metrics["cpu_sme." + key.removeprefix("d_")] = rusage.get(key)
        if (rusage.get("available", rusage.get("supported", True)) and
                (rusage.get("d_cycles") or 0) > 0 and rusage.get("d_instructions") is not None
                and rusage["d_instructions"] >= 0):
            cycles, instructions = rusage["d_cycles"], rusage["d_instructions"]
            ipc = instructions / cycles
            metrics.update({"cpu_sme.ipc": ipc, "cpu_sme.cycles": cycles,
                            "cpu_sme.instructions": instructions})
            for key in ("freq_ghz", "d_cntvct_ns", "energy_mj"):
                metrics["cpu_sme." + key.removeprefix("d_")] = rusage.get(key)
    if xctrace:
        for key in ("super_core_pct", "perf_core_pct"):
            metrics["cpu_sme." + key] = xctrace.get("core_type_ns", {}).get(key)
        metrics["cpu_sme.cpu_usage_pct"] = xctrace.get("cpu_usage", {}).get("cpu_usage_pct")
        mode = counting_mode or xctrace.get("counting_mode", "bottlenecks")
        for index, value in enumerate(xctrace.get("counter_metrics", {}).get("weighted_averages", ())):
            metrics[f"cpu_sme.metric.{mode}.{index}"] = value
        metrics["cpu_sme.remark_count"] = len(xctrace.get("remarks", ()))
    pairs = tuple(sorted((k, float(v)) for k, v in metrics.items()
                         if isinstance(v, Real) and isfinite(v)))
    return normalize_record(
        "cpu_sme", op_name=op_name, kernel_family=kernel_family or op_name, capture_mode=capture_mode,
        granularity=granularity, gpu_us=max(float(wall_us), 1e-6),
        expected_ops=expected_ops, working_set_bytes=working_set_bytes, dispatch_count=dispatch_count,
        extra_vendor_metrics=pairs, vendor=vendor or cpu_vendor(),
        ipc=ipc, cycles=cycles, instructions=instructions,
    )


@contextmanager
def _trace_directory() -> Iterator[Path]:
    """Overwrite private regular files before TemporaryDirectory unlinks the tree."""
    with tempfile.TemporaryDirectory(prefix="selkie_xct_") as directory:
        root = Path(directory)
        root.chmod(0o700)
        try:
            yield root
        finally:
            block = bytes(256 * 1024)
            for path in root.rglob("*"):
                info = path.lstat()
                # A trace bundle can contain links to binaries outside the capture.
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    continue
                fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "wb") as stream:
                    current = os.fstat(fd)
                    if current.st_nlink != 1 or not os.path.samestat(info, current):
                        continue
                    remaining = current.st_size
                    while remaining:
                        remaining -= stream.write(block[:remaining])
                    stream.flush()
                    os.fsync(fd)


def capture_xctrace_cpu_counters(
    cmd: Sequence[str], *, op_name: str = "cpu_sme_workload", counting_mode: str = "bottlenecks",
    time_limit: str = "5s", high_frequency: bool = False, process_bucket_ms: int = 10,
    xctrace_bin: str = "xctrace", timeout_s: float = 90, env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Launch a trusted workload. Only summaries and bounded output tails survive.

    xctrace routes target stdout to a file. Its stderr stream may include
    recorder diagnostics alongside any forwarded workload errors.
    """
    if not cmd or isinstance(cmd, (str, bytes)) or not cmd[0]:
        raise ValueError("expected a nonempty command argument vector")
    if sys.platform == "win32":
        raise RuntimeError("xctrace CPU counters are unavailable on Windows")
    options = build_recording_options(counting_mode, process_bucket_ms=process_bucket_ms,
                                      high_frequency=high_frequency)

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run([xctrace_bin, *args], capture_output=True, text=True, errors="replace",
                                    timeout=timeout_s, env=env, check=False)
        except OSError as exc:
            raise RuntimeError(f"xctrace unavailable ({xctrace_bin}): {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"xctrace {args[0]} timed out after {timeout_s}s") from exc
        if result.returncode:
            detail = (result.stderr or result.stdout)[-4096:]
            raise RuntimeError(f"xctrace {args[0]} failed (exit {result.returncode}): {detail}")
        return result

    with _trace_directory() as root:
        config, trace, output = root / "recording_options.json", root / "cpu.trace", root / "stdout"
        with os.fdopen(os.open(config, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
            json.dump(options, stream)
        recording = run("record", "--template", "CPU Counters", "--recording-options", str(config),
                        "--output", str(trace), "--time-limit", time_limit, "--no-prompt",
                        "--target-stdout", str(output), "--launch", "--", *cmd)
        export = ("export", "--input", str(trace))
        toc = run(*export, "--toc").stdout
        document = _xml(toc)
        target = _target_pid(document, cmd[0])
        if target is None:
            raise RuntimeError("xctrace did not identify a unique target process")
        available = {node.attrib["schema"] for node in document.iter("table") if "schema" in node.attrib}

        def table(*schemas: str) -> str | None:
            for schema in schemas:
                if schema in available:
                    xpath = f'/trace-toc/run[@number="1"]/data/table[@schema="{schema}"]'
                    return run(*export, "--xpath", xpath).stdout
            return None

        result = parse_xctrace_xml(
            toc, target_pid=target, counting_mode=counting_mode,
            counter_metrics_xml=table("CounterMetricAggregatedForProcess", "MetricAggregationForProcess"),
            remarks_xml=table("RemarksByCore"), core_type_xml=table("CoreTypeByProcess"),
            cpu_usage_xml=table("ProcessCPUUsage"),
        )
        target_stdout = ""
        if output.is_file():
            with output.open("rb") as stream:
                stream.seek(max(0, output.stat().st_size - 4096))
                target_stdout = stream.read(4096).decode(errors="replace")
        return dict(result, op_name=op_name, available_tables=sorted(available),
                    stdout=recording.stdout[-4096:],
                    stderr=recording.stderr[-4096:], target_stdout=target_stdout,
                    target_stderr=recording.stderr[-4096:])
