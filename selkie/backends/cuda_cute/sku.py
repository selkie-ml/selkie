"""Hardware discovery, SKU selection and calibration checks for CUDA."""
from __future__ import annotations

import csv
import ctypes as ct
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

from selkie.target import ProbeMeasurement, TargetProfile, nvidia_profile_from_table
from . import nvcc_probe, cuda_driver


_DEFAULT_SKU = {
    "sm75": "t4_15gb_sm75", "sm80": "a100_sm80", "sm89": "l4_24gb_sm89",
    "sm90": "h100_80gb_sm90", "sm100": "b200_180gb_sm100",
    "sm103": "b300_mig1g_sm103",
}


def sku_profile(arch: str, name: str = "") -> TargetProfile:
    """Resolve a table projection. Only unnamed targets use architecture defaults."""
    arch = arch.replace("sm_", "sm").removesuffix("a")
    if arch not in _DEFAULT_SKU:
        raise ValueError(f"unsupported CUDA architecture {arch}")
    sku = _DEFAULT_SKU[arch]
    if name and name != sku:
        model = name.lower().replace("_", " ")
        if re.search(r"\ba100\b", model):
            sku = "a100_80gb_sm80" if re.search(r"80\s*gb", model) else "a100_40gb_sm80"
        elif re.search(r"\bl40s\b", model):
            sku = "l40s_48gb_sm89"
        elif re.search(r"\brtx\s*4090\b", model):
            sku = "rtx4090_24gb_sm89"
        elif re.search(r"\bb300\b", model):
            if arch == "sm103":
                if "1g.34gb" not in model:
                    raise ValueError("SM103 calibration is limited to B300 MIG 1g.34gb")
            else:
                sku = "b300_288gb_sm100"
        elif not re.search(r"\b" + sku.split("_")[0] + r"\b", model):
            raise ValueError(f"no {arch} table profile for {name!r}")
    profile = nvidia_profile_from_table(sku)
    if profile.key.arch != arch:
        raise ValueError(f"SKU {sku} does not match {arch}")
    return profile


def cuda_device_ceiling_gbs(info):
    """Only claim a ceiling for an exact catalog SKU and verified partition geometry."""
    from ...hw_catalog import exact_dram_ceiling
    arch = info["arch_target"].replace("_", "").removesuffix("a")
    if info["mig"] and arch != "sm103":
        return None
    profile = sku_profile(arch, "" if info["mig"] else info["device_name"])
    info["sku"].verify_profile(profile)
    return exact_dram_ceiling(profile.key.sku, profile.key.partition)[0]


def _capability_matrix():
    keys = ("bf16", "cp_async", "fp8_hw", "tma", "pdl")
    matrix = {}
    for arch, expected in (
        ("sm75", (False, False, False, False, False)),
        ("sm80", (True, True, False, False, False)),
        ("sm89", (True, True, True, False, False)),
        ("sm90", (True, True, True, True, True)),
        ("sm100", (True, True, True, True, True)),
        ("sm103", (True, True, True, True, True)),
    ):
        caps = matrix[arch] = nvcc_probe.arch_capabilities(arch)
        if any(caps[k] is not value for k, value in zip(keys, expected, strict=True)):
            raise ValueError(f"incorrect CUDA capabilities for {arch}: {caps}")
    return matrix


def _same_pci(first, second):
    # nvidia-smi can print a wider domain field than the CUDA driver.
    return first.lower().lstrip("0") == second.lower().lstrip("0")


def _smi(pci_bus_id):
    fields = ("name", "uuid", "pci.bus_id", "driver_version", "memory.total", "clocks.sm", "clocks.mem")
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + ",".join(fields),
         "--format=csv,noheader,nounits"], text=True, timeout=10)
    rows = csv.reader(output.strip().splitlines(), skipinitialspace=True)
    matches = [r for r in rows if len(r) == len(fields) and _same_pci(r[2], pci_bus_id)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one nvidia-smi device for {pci_bus_id}")
    name, uuid, pci, driver, memory, sm, mem = matches[0]
    if not name or not uuid or not driver or min(int(memory), int(sm), int(mem)) <= 0:
        raise RuntimeError(f"invalid nvidia-smi response for {pci_bus_id}")
    return dict(name=name, uuid=uuid, pci_bus_id=pci, driver_version=driver,
                vram_mib=int(memory), sm_mhz=int(sm), memory_mhz=int(mem))


def _nvrtc_version(compiler, version):
    # A runtime package can provide only the versioned soname.
    soname = "libnvrtc.so." + ("11.2" if version[0] == 11 else str(version[0]))
    libdir = Path(compiler).resolve().parent.parent / "lib64"
    for name in ("libnvrtc.so", soname, libdir / "libnvrtc.so", libdir / soname):
        try:
            lib = ct.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("CUDA certification requires libnvrtc.so")
    major, minor = ct.c_int(), ct.c_int()
    status = lib.nvrtcVersion(ct.byref(major), ct.byref(minor))
    if status or major.value <= 0 or minor.value < 0:
        raise RuntimeError(f"nvrtcVersion failed with status {status}")
    return major.value, minor.value


def hardware_probe(arch: str | None, live: bool) -> dict:
    """Use the first visible CUDA device for all three sources of identity."""
    host = dict(platform=platform.platform(), machine=platform.machine(),
                python=platform.python_version(), cpu_count=os.cpu_count())
    if not live:
        arch = "sm89" if arch is None else arch
        table = sku_profile(arch)
        matrix = _capability_matrix()
        return dict(live=False, host=host, arch=arch, name=table.key.sku, nvcc_version=None,
                    capabilities=matrix[arch], capability_matrix=matrix)

    actual = nvcc_probe._device_arch()
    if arch is not None and arch != actual:
        raise RuntimeError(f"requested {arch}, CUDA driver reports {actual}")
    detector = nvcc_probe.NvccProbeDriver()
    key = detector.device_key()
    if key.arch != actual:
        raise RuntimeError("CUDA device changed during discovery")
    compiler = nvcc_probe.nvcc_path()
    version = detector._toolkit_version
    smi = _smi(key.partition)
    name = key.sku if actual == "sm103" else smi["name"]
    table = sku_profile(actual, name)
    info = dict(live=True, host=host, arch=actual, name=name,
                capabilities=nvcc_probe.arch_capabilities(actual, version),
                nvidia_smi=smi, driver_version=key.driver,
                nvcc_version=version, nvrtc_version=_nvrtc_version(compiler, version),
                ncu=shutil.which("ncu"),
                sku=table.key.sku, nominal_hbm_gbs=table.dram_read_gbs,
                nominal_l2_bytes=table.cache_bytes)
    json.dumps(info, allow_nan=False)
    return info


def _fixture_row(fields, cache_bytes):
    """Deterministic timings in ns, with distinct slopes for paired controls."""
    kind, shape, variant, blocks, launches, _, read, write, ops = fields
    if kind == "dram":
        ns = (read + write) / 256
    elif kind in ("slc", "coherent"):
        ns = read / (2048 if shape[0] <= cache_bytes else 256)
    elif kind in ("matrix", "alu"):
        ns = ops / (64000 if variant.endswith("resident") else 32000)
    elif kind == "ltw":
        ns = dict(Q=3000, X=3200, C=4000, A=4300, J=5000)[variant]
    else:
        ns = launches * dict(independent=500, independent_wide=750, raw_wide=1750,
                             replay=2000, fork_join=800)[variant]
    samples = (round(ns),) * blocks
    return ProbeMeasurement(*fields, samples, samples, 1, valid=True, synthetic=True)


def _replay(arch, version):
    table = sku_profile(arch)
    trials, recipes = nvcc_probe._plan_cuda_probe(
        table.key.cores, arch, table.cache_bytes, toolkit_version=version)
    rows = [_fixture_row(fields, table.cache_bytes) for fields, _ in recipes]
    limits = table.max_threads, table.shared_bytes, table.max_vgprs
    result = nvcc_probe._profile_from_cuda_measurements(
        table.key, limits, table.ram_bytes, rows, arch=arch, toolkit_version=version)
    expected = arch == "sm89" and version >= (12, 4)
    caps = nvcc_probe.arch_capabilities(arch, version)
    for prefix, enabled in (("bf16_", True), ("fp8_", expected)):
        planned = any(t.name.startswith(prefix.encode()) for t in trials)
        replayed = any(tag.startswith(prefix) for tag, _ in result.matrix_tops)
        if planned != enabled or replayed != enabled:
            raise ValueError(f"{arch} CUDA {version} incorrect {prefix} plan or replay")
    if (caps["fp8_mma"] is not expected or result.has_pdl or result.key != table.key
            or result.cache_bytes != table.cache_bytes or result.dram_read_gbs != 256
            or not math.isclose(result.matrix_rate_exact("bf16_32x64x128"), 64, rel_tol=1e-4)):
        raise ValueError(f"{arch} CUDA {version} inconsistent measurement replay")
    report = dict(device=dict(sm=divmod(int(arch[2:]), 10)),
                  nvcc_version=f"release {version[0]}.{version[1]}")
    reason = cuda_driver._fp8_skip_reason(report)
    if (arch == "sm80" and (not isinstance(reason, str) or not reason.strip())
            or arch == "sm89" and reason is not None):
        raise ValueError(f"incorrect FP8 precision guard for {arch}: {reason!r}")
    return dict(arch=arch, nvcc_version=version, trials=len(trials), measurements=len(rows),
                bf16=True, fp8_mma=expected, fp8_skip_reason=reason)


def _stage1_fixture():
    """Minimal success-shaped input for the schema reader, never a device calibration."""
    staging, resources = [], {}
    for mode, pad, size in (("direct_global", 0, 0), ("smem_unpadded", 0, 8192),
                            ("smem_padded", 8, 10240)):
        staging.append(dict(dtype="fp16_f32", kernel=mode, mode=mode, n=2048, k_step=32,
                            padding_elements=pad, layout="row A, column B", verified=True,
                            teraops_s=8.))
        resources[mode] = dict(driver_smem_bytes=size, spill_loads_bytes=0,
                               spill_stores_bytes=0, driver_lmem_bytes=0)
    tc = {tag: dict(supported=True, resident_tops=32., global_reload_tops=8.,
                    rows=[dict(verified=True, mode="resident", passes=128,
                               teraops_s=24., timing_us=dict(median=200.))])
          for tag in ("fp16_f32", "fp16_f16")}
    tc["s8_s32"] = dict(supported=False)
    return dict(
        mode="schema_fixture", verdict="✓", nvcc_version="fixture",
        device=dict(name="schema fixture", uuid="schema-fixture", sm=[7, 5], sm_count=40,
                    memory_bytes=15 << 30, driver_version="fixture", runtime_version="fixture",
                    cuda_version="fixture", attributes=dict(
                        warpSize=32, maxThreadsPerBlock=1024, maxThreadsPerMP=1024,
                        sharedMemPerBlock=65536, sharedMemPerMP=65536, regsPerMP=65536,
                        clockRate=1500000)),
        dvfs=dict(boost=dict(sm_mhz=1200), pairs=[
            dict(cold=dict(us=200.), boosted=dict(us=100.), burn_us=100000.)]),
        dram={k: dict(gbs=200.) for k in ("stream_read_f4", "store_f4", "copy_f4")},
        cache_sweep=[dict(footprint_bytes=size << 20, gbs=rate, gbs_ci=[rate, rate])
                     for size, rate in ((2, 800.), (4, 800.), (8, 200.), (16, 200.))],
        shared=[dict(rows=dict(shared_f4=dict(tbs=4.)), bank_conflict_slowdown=16.)],
        bw_coh_1tg_gbs=40., alu_f32=dict(tops=6.), tensor_cores=tc,
        precision_cliff=dict(rows=[
            dict(dtype=d, m=4096, n=4096, k=4096, verified=True,
                 teraops_s=rate, timing_us=dict(median=us))
            for d, rate, us in (("fp32", 5., 27500.), ("fp16", 20., 6875.))]),
        ptxas=resources, staging=staging, k_step=[],
        warp_ilp=[dict(staging[0], warps_per_cta=4, ilp=1, active_ctas_per_sm=4)],
        issue_us=dict(median=1.), drain_us=dict(median=1.), event_us=dict(median=.2),
        graph_us=dict(graph_1=dict(median=3.), graph_64=dict(median=66.),
                      eager_64=dict(median=128.)),
        graph_soak=dict(rounds=200, verified=200, zero_leak=True),
        wipe=dict(nonzero_count=0, counts=[0]),
        joins=[dict(family="striped", fanin=4, domains=1, partial_bytes=4096, reducers=1,
                    bypass_us=.25, election_us=.5, collapse_us=1., removed_us=2.,
                    delta_us=-.25, identity_verified=True)])


def _schema_check():
    # Feed the path-only reader a small in-memory fixture even on hosts without /dev/shm.
    payload = json.dumps(_stage1_fixture(), allow_nan=False, separators=(",", ":")).encode()
    reader, writer = os.pipe()
    with os.fdopen(reader, "rb"):
        with os.fdopen(writer, "wb", buffering=0) as stream:
            os.set_blocking(writer, False)
            if stream.write(payload) != len(payload):
                raise ValueError("Stage-1 schema fixture exceeds pipe capacity")
        result = cuda_driver.ingest_stage1_receipt(f"/dev/fd/{reader}")
    if result.key.device_uuid != "schema-fixture" or len(result.joins) != 1:
        raise ValueError("incorrect Stage-1 schema fixture roundtrip")
    return dict(source="schema_fixture", ingested=True, measured=False)


def _fp8_summary(report):
    reason = cuda_driver._fp8_skip_reason(report)
    rows = [row for row in report["precision_cliff"]["rows"] if row["dtype"] == "fp8"]
    if not rows or report.get("failures"):
        raise RuntimeError("missing or failed CUDA precision measurements")
    if reason:
        if any(r["supported"] is not False or r.get("reason") != reason for r in rows):
            raise RuntimeError("FP8 architecture guard did not skip the unsupported device")
        return dict(supported=False, skip_reason=reason, skipped_shapes=len(rows))
    measured, skipped = [], []
    for row in rows:
        if row["supported"] is False and row.get("reason"):
            skipped.append({key: row[key] for key in ("m", "n", "k", "reason")})
            continue
        if (row["supported"] is not True or row.get("verified") is not True
                or not math.isfinite(row["teraops_s"]) or row["teraops_s"] <= 0):
            raise RuntimeError(f"FP8 precision check failed: {row.get('reason', 'unverified result')}")
        measured.append({key: row[key] for key in ("m", "n", "k", "teraops_s")})
    if not measured:
        raise RuntimeError("fp8_unavailable: no verified native FP8 measurements")
    return dict(supported=True, rows=measured, skipped=skipped)


def probe_check(arch: str, live: bool, profile: str, skip_stage1: bool) -> dict:
    """Exercise calibration independently of model sessions and profile caches."""
    if profile not in ("fast", "full"):
        raise ValueError(f"unknown CUDA certification profile {profile!r}")
    if not live:
        nvcc_probe.arch_capabilities(arch)
        replay = [_replay(target, version) for target in ("sm80", "sm89")
                  for version in ((12, 3), (12, 4))]
        return dict(live=False, arch=arch, synthetic_replay=replay, stage1=_schema_check())

    key = nvcc_probe.NvccProbeDriver().device_key()
    if key.arch != arch:
        raise RuntimeError(f"requested {arch}, nvcc probe reports {key.arch}")
    result = dict(live=True, arch=arch, device_key=key.to_dict())
    if skip_stage1:
        result["stage1"] = dict(skipped=True, reason="skip_stage1", measured=False)
    elif profile == "full":
        measured, rows = nvcc_probe.NvccProbeDriver().probe()
        if measured.key != key or not rows or any(r.synthetic or not r.valid for r in rows):
            raise RuntimeError("invalid native CUDA calibration")
        result["stage1"] = dict(source="nvcc", measured=True, measurements=len(rows),
                                dram_read_gbs=measured.dram_read_gbs, matrix_tops=dict(measured.matrix_tops))
    else:
        result["stage1"] = _schema_check()
    json.dumps(result, allow_nan=False)
    return result
