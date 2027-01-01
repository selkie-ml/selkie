"""Read-only hardware discovery. No discovery or SDK loading at import time."""
from collections.abc import Callable, Mapping
import csv
from dataclasses import asdict, dataclass, field, replace
from glob import glob
from hashlib import sha256
import json
from math import prod
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from ._platform import logical_cpu_count, total_ram_bytes, windows_cpu_brand


@dataclass(frozen=True)
class HardwareProbeResult:
    vendor: str = ""
    platform: str = ""
    raw_name: str = ""
    arch: str = ""
    compute_units: int | None = None
    memory_gib: float | None = None
    l2_mib: float | None = None
    shared_bytes: int | None = None
    is_mig_or_partitioned: bool = False
    partition_label: str = ""
    fingerprint: str = ""
    confidence: float = 0.
    diagnostics: dict = field(default_factory=dict)
    detection_failed: bool = False
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


_SDK_PROBES: dict[str, Callable[[], HardwareProbeResult | dict | None]] = {}


def register_sdk_probe(platform: str, fn: Callable | None) -> None:
    """Register a zero-argument probe returning a result or its fields. None removes it."""
    if fn is None:
        _SDK_PROBES.pop(platform, None)
    else:
        _SDK_PROBES[platform] = fn


def parse_mig_slice(text: str) -> tuple[int, float] | None:
    """Extract the GPU slice count and nominal memory from a MIG profile."""
    match = re.search(r"\b([1-9]\d?)g\.([1-9]\d{0,3}(?:\.\d+)?)gb\b", text, re.I)
    return (int(match[1]), float(match[2])) if match else None


def _number(value):
    match = re.match(r"\s*(\d{1,20})\b", value)
    return int(match[1]) if match else 0


def _command(argv):
    return subprocess.run(argv, capture_output=True, text=True, timeout=3, check=False)


@dataclass
class _Host:
    system: str
    machine: str
    env: Mapping[str, str]
    runner: Callable | None
    read_text: Callable
    glob_paths: Callable
    errors: dict[str, str] = field(default_factory=dict)

    def run(self, *args):
        if not self.runner:
            return ""
        operation = f"run.{Path(args[0]).name if args else 'cmd'}"
        try:
            output = self.runner(list(args))
            if isinstance(output, subprocess.CompletedProcess):
                if output.returncode:
                    self.errors[operation] = f"returncode:{output.returncode}"
                    return ""
                output = output.stdout
            return output.strip() if isinstance(output, str) else ""
        except Exception as exc:
            self.errors[operation] = type(exc).__name__
            return ""

    def read(self, path, *, label=None):
        try:
            return self.read_text(path).strip()
        except Exception as exc:
            self.errors[f"read.{label or path}"] = type(exc).__name__
            return ""

    def paths(self, pattern):
        try:
            return sorted(self.glob_paths(pattern))
        except Exception as exc:
            self.errors[f"glob.{pattern}"] = type(exc).__name__
            return []

    def sysctl(self, key):
        return self.run("sysctl", "-n", key)


def _apple(host):
    if host.system != "Darwin":
        return None
    model = host.sysctl("hw.model")
    brand = host.sysctl("machdep.cpu.brand_string")
    generation = re.search(r"\bApple M(\d+)\b", brand, re.I)
    if not generation and not (model and host.machine in ("aarch64", "arm64")):
        return None
    ram = _number(host.sysctl("hw.memsize"))
    display = host.run("system_profiler", "SPDisplaysDataType", "-json")
    cores = re.search(r'(?:sppci_cores|Total Number of Cores)"?\s*:\s*"?(\d+)', display)
    family = {"1": "apple7", "2": "apple8", "3": "apple9", "4": "apple9", "5": "apple10"}
    return HardwareProbeResult(
        raw_name=brand or model, arch=family.get(generation[1], "") if generation else "",
        compute_units=int(cores[1]) if cores else None, memory_gib=ram / 2**30 or None,
        confidence=.95 if cores else .8, diagnostics={"model": model}, source="sysctl")


def _nvidia(host):
    visible = host.env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    if visible in ("", "-1"):
        return None
    fields = "name,compute_cap,memory.total,mig.mode.current"
    query = host.run("nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits")
    listing = host.run("nvidia-smi", "-L")
    groups = re.split(r"(?m)^GPU \d+:\s*", listing)[1:] or [listing]
    index = int(visible) if visible.isdecimal() else next(
        (i for i, group in enumerate(groups) if visible in group), 0)
    group = groups[index] if index < len(groups) else ""
    rows = list(csv.reader(query.splitlines(), skipinitialspace=True))
    row = rows[index] if index < len(rows) else []
    name = row[0] if len(row) >= 2 else group.partition(" (UUID")[0].partition("\n")[0]
    if not name or (not row and not re.search(r"(?i)NVIDIA|GeForce|Tesla|Quadro|MIG ", name)):
        return None
    cap = next((col.strip().replace(".", "") for col in row if re.fullmatch(r"\d{1,2}\.\d", col.strip())), "")
    arch = "sm_" + cap if cap else ""
    if cap in ("100", "103"):
        arch += "a"
    memory = next((_number(col) / 1024 for col in row[1:] if _number(col) >= 256), None)
    profile = group
    if visible.startswith("MIG-"):
        profile = next((line for line in group.splitlines() if visible in line), "")
    mig = parse_mig_slice(name + " " + profile)
    partitioned = bool(mig or visible.startswith("MIG-") or any(col.lower() == "enabled" for col in row))
    label = "MIG" if partitioned else ""
    if mig:
        label = f"{mig[0]}g.{mig[1]:g}gb"
        memory = mig[1]
    elif partitioned:
        memory = None  # The query reports physical memory even for a slice.
    # Identical boards and equal-sized slices can have different power limits.
    # Separate their cache entries without recording raw device identifiers.
    identities = re.findall(r"UUID:\s*([^)]+)", profile)
    identity = identities[-1 if visible.startswith("MIG-") else 0] if identities else visible
    return HardwareProbeResult(
        raw_name=name, arch=arch, memory_gib=memory, is_mig_or_partitioned=partitioned,
        diagnostics={"device_hash": sha256(identity.encode()).hexdigest()},
        partition_label=label, confidence=.9 if cap else .7, source="nvidia-smi")


def _amd(host):
    if host.system == "Windows":
        return None
    properties = {}
    node_name = ""
    for path in host.paths("/sys/class/kfd/kfd/topology/nodes/*/properties"):
        node = dict(re.findall(r"(?m)^(\w+)[ \t]+(\S+)", host.read(path, label="kfd.properties")))
        if _number(node.get("simd_count", "")) or _number(node.get("gfx_target_version", "")):
            properties = node
            node_name = host.read(str(Path(path).with_name("name")), label="kfd.name")
            break
    source = "amd-smi"
    output = host.run(source, "static", "--json")
    if not output:
        source = "rocm-smi"
        output = host.run(source, "--showproductname", "--showmeminfo", "vram", "--json")
    model = re.search(r'(?i)(?:market_name|card series|product_name|device_name)"?\s*:\s*"?([^"\n,}]+)', output)
    sku = re.search(r"(?i)\bMI\d{2,3}\w*\b", output)
    name = model[1].strip() if model else sku[0] if sku else node_name
    version = _number(properties.get("gfx_target_version", ""))
    gfx = re.search(r"(?i)\bgfx[\da-f]+\b", output + " " + node_name)
    arch = gfx[0].lower() if gfx else ""
    if version:
        arch = f"gfx{version // 10000}{version // 100 % 100}{version % 100:x}"
    if not (name or arch or properties):
        return None
    simds = _number(properties.get("simd_count", ""))
    per_cu = _number(properties.get("simd_per_cu", "")) or 4
    ram = _number(properties.get("local_mem_size", ""))
    if not ram:
        total = re.search(r'(?i)(VRAM Total Memory \(B\)|total_vram|vram_size)"?\s*:\s*"?(\d+)', output)
        if total:
            ram = int(total[2]) * (1 if "(B)" in total[1] else 2**20)
    hints = output + " " + " ".join(properties.values())
    partition = re.search(r"(?i)\b(CPX|DPX|TPX|QPX|VF|SR-IOV)\b", hints)
    label = partition[1].upper() if partition else ""
    xcds = _number(properties.get("num_xcc", "") or properties.get("num_xcd", ""))
    if not label and xcds == 1 and arch in ("gfx942", "gfx950"):
        label = "CPX"
    if properties.get("is_virtual_function") == "1" or properties.get("is_vf") == "1":
        label = "VF"
    return HardwareProbeResult(
        raw_name=name or arch, arch=arch, compute_units=simds // per_cu or None,
        memory_gib=ram / 2**30 or None, is_mig_or_partitioned=bool(label), partition_label=label,
        diagnostics={"num_xcd": xcds or None, "simd_count": simds or None},
        confidence=.9 if arch else .65, source="kfd" if properties else source)


def _tpu(host):
    if host.system == "Windows":
        return None
    devices = host.paths("/dev/accel*")
    bounds = host.env.get("TPU_CHIPS_PER_HOST_BOUNDS", "")
    keys = ("TPU_ACCELERATOR_TYPE", "TPU_TYPE", "TPU_VERSION", "TPU_NAME",
            "ACCELERATOR_TYPE", "TPU_METADATA", "TPU_ENV")
    text = " ".join(host.env.get(key, "") for key in keys).lower()
    generation = re.search(r"(?<![a-z0-9])(v4|v5e|v5p|v6e|v[56][ _-]?lite)(?![a-z0-9])", text)
    if not (generation or devices or bounds):
        return None
    arch = re.sub("[ _-]", "", generation[1]).replace("lite", "e") if generation else ""
    chips = prod(map(int, re.split("[,x]", bounds))) if re.fullmatch(r"\d+([,x]\d+){2}", bounds) else len(devices)
    return HardwareProbeResult(
        raw_name=("Google TPU " + arch).strip(), arch=arch,
        confidence=.85 if arch else .3, source="environment" if generation or bounds else "/dev/accel",
        diagnostics={"chips_per_host": chips or None})


def _cpu(host):
    if host.system == "Windows":
        brand = windows_cpu_brand()
        machine = host.machine
        name = brand or platform.processor() or machine
        vendor = flags = ""
        ram = total_ram_bytes() or 0
        source = "registry" if brand else "platform"
    elif host.system == "Darwin":
        name = host.sysctl("machdep.cpu.brand_string")
        machine = host.machine
        vendor = host.sysctl("machdep.cpu.vendor")
        flags = host.sysctl("machdep.cpu.features") + " " + host.sysctl("machdep.cpu.leaf7_features")
        for feature in ("SME2", "BF16", "I8MM"):
            if host.sysctl("hw.optional.arm.FEAT_" + feature) == "1":
                flags += " " + feature
        ram = _number(host.sysctl("hw.memsize"))
        source = "sysctl"
    else:
        summary = host.run("lscpu")
        info = host.read("/proc/cpuinfo").split("\n\n", 1)[0]
        data = {}
        for line in (info + "\n" + summary).splitlines():
            key, sep, value = line.partition(":")
            if sep and value.strip() not in ("", "-", "N/A"):
                data[key.strip().lower()] = value.strip()
        machine = data.get("architecture", host.machine)
        vendor = data.get("vendor id") or data.get("vendor_id") or data.get("cpu implementer", "")
        name = data.get("model name") or data.get("hardware", "")
        flags = data.get("flags") or data.get("features", "")
        mem = re.search(r"MemTotal:\s+(\d+)", host.read("/proc/meminfo"))
        ram = int(mem[1]) * 1024 if mem else 0
        source = "lscpu" if summary else "/proc/cpuinfo" if info else "platform"
    if not ram and host.system != "Windows" and hasattr(os, "sysconf"):
        try:
            ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (ValueError, OSError):
            pass
    tokens = flags.lower().split()
    isa = {feature for feature in ("avx2", "avx512", "amx", "sve2", "sme", "sme2", "bf16", "i8mm")
           if any(token.startswith(feature) or token.endswith("_" + feature) for token in tokens)}
    identity = (vendor + " " + name).lower()
    vendor = next((v for v in ("apple", "amd", "intel", "nvidia") if v in identity), vendor.lower())
    if vendor == "0x61":
        vendor = "apple"
    arch = machine.lower()
    if arch in ("aarch64", "arm64"):
        isa.add("neon")
        if "sme2" in isa and vendor == "apple":
            arch = "arm64_apple_sme2"
        elif "sve2" in isa:
            arch = "arm64_sve2_grace"
        else:
            arch = "arm64_neon"
    elif arch in ("x86_64", "amd64"):
        if "amx" in isa:
            arch = "x86_64_amx_xeon"
        elif "avx512" in isa:
            arch = "x86_64_epyc_genoa_turin" if "epyc" in identity else "x86_64_avx512"
        elif "avx2" in isa:
            arch = "x86_64_avx2"
    if not (name or arch):
        return None
    return HardwareProbeResult(
        raw_name=name or machine, vendor=vendor or "cpu", arch=arch,
        compute_units=logical_cpu_count() if host.system == "Windows" else os.cpu_count(),
        memory_gib=ram / 2**30 if ram > 0 else None, confidence=.9 if tokens else .45,
        diagnostics={"isa_flags": sorted(isa), "machine": machine}, source=source)


_PROBES = {"apple_silicon": ("apple", _apple), "nvidia_cuda": ("nvidia", _nvidia),
           "amd_rocm": ("amd", _amd), "google_tpu": ("google", _tpu), "host_cpu": ("cpu", _cpu)}


def _finalize(result, key, vendor, source):
    if not result:
        return None
    if isinstance(result, dict):
        result = HardwareProbeResult(**result)
    if result.detection_failed:
        return None
    result = replace(result, platform=key, vendor=result.vendor or vendor, source=result.source or source)
    data = result.to_dict()
    json.dumps(data, allow_nan=False)
    if result.fingerprint:
        return result
    for field_name in ("confidence", "source", "diagnostics"):
        del data[field_name]
    data["isa_flags"] = result.diagnostics.get("isa_flags")
    data["chips_per_host"] = result.diagnostics.get("chips_per_host")
    data["device_hash"] = result.diagnostics.get("device_hash")
    digest = sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return replace(result, fingerprint=digest)


def detect_hardware(prefer_platform=None, allow_subprocess=True, *, runner=None, read_text=None,
                    glob_paths=None, environ=None, system=None, machine=None) -> HardwareProbeResult:
    """Probe one requested platform, or try accelerators before the host CPU.

    For offline tests, runner(argv) may return stdout or a CompletedProcess.
    read_text and glob_paths receive string paths. Only local metadata is used.
    """
    errors = {}
    try:
        if system is None:
            system = "Windows" if sys.platform == "win32" else platform.system()
        host = _Host(system,
                     machine if machine is not None else platform.machine(),
                     os.environ if environ is None else environ,
                     (runner or _command) if allow_subprocess else None,
                     read_text or (lambda path: Path(path).read_text(errors="replace")),
                     glob_paths or glob, errors=errors)
        for key in ([prefer_platform] if prefer_platform else _PROBES):
            if key not in _PROBES:
                continue
            vendor, probe = _PROBES[key]
            for source, fn in (("sdk", _SDK_PROBES.get(key)), ("system", lambda: probe(host))):
                if fn is None:
                    continue
                try:
                    result = _finalize(fn(), key, vendor, source)
                    if result:
                        if errors:
                            result = replace(result, diagnostics={**result.diagnostics, "errors": dict(errors)})
                        return result
                except Exception as exc:
                    errors[f"{key}.{source}"] = type(exc).__name__
    except Exception as exc:
        errors["host"] = type(exc).__name__
    return HardwareProbeResult(platform=prefer_platform or "", detection_failed=True,
                               diagnostics={"reason": "No matching device found", "errors": errors})
