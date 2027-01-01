"""Native CUDA calibration, device storage cleanup and Stage-1 receipt replay."""
from contextlib import ExitStack, contextmanager
import ctypes as ct
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from selkie.target import DeviceKey, JoinDelta, TargetProfile, flat_drain_us
from . import nvcc_probe
from .nvcc_probe import (
    NvccProbeDriver, _check_toolkit, _plan_cuda_probe, _profile_from_cuda_measurements,
    cuda_available, load_ram_cdll, probe_cuda_source,
)

P, I, U, Z = ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t


def nvcc_path():
    return nvcc_probe.nvcc_path()


def nvcc_version(compiler: str | None = None) -> tuple[int, int] | None:
    """Return the toolkit release reported by nvcc, if known."""
    return nvcc_probe.nvcc_version(compiler or nvcc_path())


def _sm(device):
    major, minor = device["sm"]
    if type(major) is not int or type(minor) is not int or major < 1 or not 0 <= minor < 10:
        raise ValueError("invalid CUDA compute capability")
    return f"{major}{minor}"


def _compiler_flags(device, source=""):
    code = _sm(device)
    if code == "103" and "tcgen05." in source:
        code += "a"
    return ["--cubin", f"-arch=sm_{code}", "-O3", "--ptxas-options=-v", "-std=c++17"]


def _device_key(report):
    dev = report["device"]
    arch = "sm" + _sm(dev)
    name = re.sub("[^a-z0-9]+", "_", dev["name"].lower()).strip("_").removeprefix("nvidia_")
    if not name:
        raise ValueError("missing CUDA device name")
    # Older Stage-1 receipts stored the UUID in a property dump and
    # recorded the framework version in place of the runtime version.
    uuid = dev.get("uuid") or dev.get("device_uuid")
    if not uuid:
        match = re.search(r"\buuid=([a-fA-F0-9-]{32,36})\b", dev.get("torch_properties", ""))
        identity = (name, arch, dev["sm_count"], dev["memory_bytes"], dev.get("pci_bus_id"))
        uuid = match[1] if match else sha256(json.dumps(identity).encode()).hexdigest()
    runtime = dev.get("runtime_version", dev.get("torch_version", "CUDA"))
    return DeviceKey("cuda_cute", uuid, f"{name}_{arch}", arch, dev["sm_count"], 1,
                     dev.get("partition", "full"), dev.get("os_build", "stage1"),
                     str(dev["driver_version"]), runtime, dev["cuda_version"],
                     report["nvcc_version"].strip(), tuple(_compiler_flags(dev)), 1, 1)


def _drain(report):
    return flat_drain_us(report["issue_us"]["median"], report["drain_us"]["median"])


def _join(row, removed):
    # Stage-1 preserved the entire block at median J-Q. Rebase only the
    # collapse term on the flat edge, preserving all measured contrasts.
    if row.get("identity_verified") is False or not math.isclose(
            row["bypass_us"] + row["election_us"] + row["collapse_us"] - row["removed_us"],
            row["delta_us"], rel_tol=0, abs_tol=1e-8):
        raise ValueError("invalid CUDA join contrast")
    collapse = row["collapse_us"] + (removed - row["removed_us"])
    return JoinDelta(row["family"], row["fanin"], row["domains"], row["partial_bytes"],
                     row["reducers"], row["bypass_us"], row["election_us"], collapse,
                     removed, row["delta_us"])


def _matrix_rates(hw):
    # Match the reference profile's atom tags. Also expose sustained and
    # paired resident/reload slopes by precision for legacy prefix lookups.
    rates = {atom.tag: atom.sustained_tops for atom in hw.atoms}
    for atom in hw.atoms:
        tag = atom.tag if atom.tag == "fp16_f16" else atom.a_dtype
        rates[tag + "_sustained"] = atom.sustained_tops
        # Legacy resident is the paired slope. The atom also retains the
        # long resident observation separately.
        rates[tag + "_resident"] = atom.burst_tops
        rates[tag + "_reload"] = atom.reload_tops
    return tuple(rates.items())


def _law_inputs(report):
    # Clock-locked devices may show no idle penalty, or boost above their
    # nominal clock. Bound only the modeled costs, retaining all raw samples.
    dvfs = report["dvfs"]
    pairs, boost = dvfs["pairs"], dvfs["boost"]
    try:
        mhz = float(boost.get("sm_mhz", "nan"))
    except ValueError:
        mhz = math.nan
    if not math.isfinite(mhz) or mhz <= 0:
        raise ValueError(f"nvidia-smi failed to measure the SM clock: {boost}")
    nominal = report["device"]["attributes"]["clockRate"] / 1000
    if mhz > nominal:
        boost = dict(boost, sm_mhz=nominal)
    first = pairs[0]
    if 0 < first["cold"]["us"] < first["boosted"]["us"]:
        cold = dict(first["cold"], us=first["boosted"]["us"])
        pairs = [dict(first, cold=cold), *pairs[1:]]
    event = report["event_us"]
    if event["median"] < 0:
        event = dict(event, median=0.)
    return dict(report, dvfs=dict(dvfs, boost=boost, pairs=pairs), event_us=event)


def _profile(report):
    from selkie.hw_knowledge import hw_from_cuda_stage1_receipt, validate_cuda_stage1_receipt

    validate_cuda_stage1_receipt(report)
    key = _device_key(report)
    dev, dram = report["device"], report["dram"]
    attr = dev["attributes"]
    sweep = tuple((r["footprint_bytes"], r["gbs"]) for r in report["cache_sweep"])
    issue, drain = report["issue_us"]["median"], _drain(report)
    joins = tuple(_join(j, issue + drain) for j in report["joins"])
    hw = hw_from_cuda_stage1_receipt(_law_inputs(report))
    tags = {a.tag for a in hw.atoms}
    active = sorted(r["active_ctas_per_sm"] for r in report["warp_ilp"] if r["dtype"] in tags)
    cache = hw.memory.outer_cache()
    limits = hw.execution
    return TargetProfile(
        key=key, warp_size=attr["warpSize"], max_threads=attr["maxThreadsPerBlock"],
        shared_bytes=attr.get("sharedMemPerBlockOptin") or attr["sharedMemPerBlock"],
        max_vgprs=limits.max_regs_per_thread, max_bindings=limits.max_bindings,
        ram_bytes=dev["memory_bytes"], has_pdl=hw.sync.has_pdl,
        dram_read_gbs=dram["stream_read_f4"]["gbs"], dram_write_gbs=dram["store_f4"]["gbs"],
        dram_rw_gbs=dram["copy_f4"]["gbs"], cache_sweep=sweep,
        cache_bytes=cache.full_hit_bytes if cache else None, cache_gbs=cache.read_gbs if cache else None,
        alu_f32_tops=report["alu_f32"]["tops"], matrix_tops=_matrix_rates(hw),
        bw_coh_1tg_gbs=report["bw_coh_1tg_gbs"], issue_us=issue, serial_drain_us=drain,
        scope_us=hw.sync.scope_us, enc_switch_us=hw.sync.enc_switch_us, graph_us=hw.sync.graph_launch_us,
        event_us=max(report["event_us"]["median"], 0.),
        residency=(("light", active[-1]), ("medium", active[len(active)//2]), ("heavy", active[0])),
        joins=joins, hw=hw)


def ingest_stage1_receipt(path) -> TargetProfile:
    """Build a measured profile on any host, without loading the CUDA runtime."""
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return _profile(report)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        raise ValueError("incomplete CUDA receipt") from exc


def _on_release(stack, release, *args):
    """Run every release and keep the first failure as the primary exception."""
    def cleanup(_type, primary, _traceback):
        try:
            release(*args)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note(f"CUDA cleanup failed: {error!r}")

    stack.push(cleanup)


@dataclass(frozen=True)
class CudaBuffer:
    """An exclusively owned device allocation or overlapping byte range."""
    address: int
    nbytes: int
    device: int = 0


@dataclass(frozen=True)
class CudaStream:
    handle: int
    device: int = 0


class CudaWipeError(RuntimeError):
    """The session can no longer be reused safely."""


class CudaProbeDriver(NvccProbeDriver):
    """All supported mode names now calibrate through native nvcc discovery."""

    def __init__(self, mode="auto"):
        if mode not in ("auto", "nvcc", "active"):
            raise ValueError(f"unknown CUDA probe mode {mode!r}")
        self.mode = mode

    def available(self):
        return nvcc_probe.cuda_available()


@contextmanager
def _device(cu, ordinal):
    """Borrow the primary context and restore the calling thread's context."""
    context = P()
    cu.cuDevicePrimaryCtxRetain(ct.byref(context), ordinal)
    try:
        cu.cuCtxPushCurrent_v2(context)
        try:
            yield
        finally:
            cu.cuCtxPopCurrent_v2(ct.byref(context))
    finally:
        cu.cuDevicePrimaryCtxRelease_v2(ordinal)


def wipe_cuda_buffers(*items, stream=None) -> dict:
    """Erase CudaBuffer ranges on the default stream or a supplied CudaStream.

    Callers must supply the full storage range, including any padding. Merge
    aliases per device and fence outstanding writers before submitting wipes.
    """
    devices = {}

    def collect(item):
        if isinstance(item, dict):
            collect(tuple(item.values()))
        elif isinstance(item, (list, tuple)):
            for value in item:
                collect(value)
        elif isinstance(item, CudaBuffer):
            device = item.device
            size = item.nbytes
            ptr = item.address
            if type(device) is not int or device < 0 or type(size) is not int or size < 0:
                raise ValueError("invalid CUDA device or size")
            if size:
                if type(ptr) is not int or ptr <= 0 or ptr + size > 1 << 64:
                    raise ValueError("invalid CUDA address")
                devices.setdefault(device, []).append((ptr, ptr + size))
        elif hasattr(item, "nbytes"):
            raise ValueError("wipe requires CUDA buffers")
        else:
            raise TypeError(f"unsupported CUDA wipe buffer type: {type(item).__name__}")

    collect(items)
    if stream is not None and (not isinstance(stream, CudaStream)
                               or type(stream.handle) is not int or not 0 <= stream.handle < 1 << 64
                               or any(device != stream.device for device in devices)):
        raise ValueError("wipe stream must belong to the buffers' device")
    count = total = words = nonzero = 0
    failures = []
    for device, buffers in devices.items():
        try:
            ranges = []
            for ptr, end in sorted(buffers):
                if ranges and ptr < ranges[-1][1]:
                    ranges[-1] = ranges[-1][0], max(ranges[-1][1], end)
                else:
                    ranges.append((ptr, end))
            cu = driver(wipe_only=True)
            with _device(cu, device):
                cu.cuCtxSynchronize()
                current = P(stream.handle if stream is not None else 0)
                with ExitStack() as pending:
                    _on_release(pending, cu.cuStreamSynchronize, current)
                    for ptr, end in ranges:
                        size = end - ptr
                        try:
                            cu.cuMemsetD8Async(ptr, 0, size, current)
                        except Exception as exc:
                            failures.append((device, exc))
                            continue
                        count += 1
                        total += size
                        words += (size + 7) // 8
                check = bytearray(65536)
                dest = (ct.c_ubyte * len(check)).from_buffer(check)
                try:
                    for ptr, end in ranges:
                        while ptr < end:
                            size = min(end - ptr, len(check))
                            cu.cuMemcpyDtoH_v2(dest, ptr, size)
                            nonzero += size - check.count(0, 0, size)
                            ptr += size
                finally:
                    ct.memset(dest, 0, len(check))
        except Exception as exc:
            failures.append((device, exc))
    if failures:
        detail = "; ".join(f"{device}: {exc}" for device, exc in failures)
        if nonzero:
            detail += f"; {nonzero} nonzero bytes"
        raise CudaWipeError(f"CUDA wipe failed, discard this session: {detail}") from failures[0][1]
    if nonzero:
        raise AssertionError(f"CUDA wipe left {nonzero} nonzero bytes")
    return dict(buffers=count, bytes=total, words=words, nonzero_u64_words=0)


@contextmanager
def _control_graph(b, capture):
    cu = b.cu
    graph, executable = P(), P()
    with ExitStack() as resources:
        def end_capture():
            cu.cuStreamEndCapture(b.stream, ct.byref(graph))
            _on_release(resources, cu.cuGraphDestroy, graph)

        cu.cuStreamSynchronize(b.stream)
        with ExitStack() as recording:
            cu.cuStreamBeginCapture_v2(b.stream, 1)  # thread-local capture
            _on_release(recording, end_capture)
            capture()
        cu.cuGraphInstantiateWithFlags(ct.byref(executable), graph, 0)
        _on_release(resources, cu.cuGraphExecDestroy, executable)
        yield lambda: cu.cuGraphLaunch(executable, b.stream)


class _UnsupportedAtom(RuntimeError):
    """The device compiler or driver rejected an optional CUDA instruction."""


def driver(*, wipe_only=False):
    cu = ct.CDLL("libcuda.so.1")
    charp = ct.c_char_p
    cu.cuGetErrorString.argtypes = [I, ct.POINTER(charp)]

    def checked(code, func, args):
        if code:
            reason = charp()
            cu.cuGetErrorString(code, ct.byref(reason))
            message = f"{func.__name__} ({code}) {reason.value!r}"
            if func.__name__ == "cuModuleLoadData" and code in (200, 209, 218, 222):
                raise _UnsupportedAtom(message)
            raise RuntimeError(message)
        return None

    signatures = {
        "cuCtxGetCurrent": [P], "cuCtxGetDevice": [P], "cuDriverGetVersion": [P],
        "cuDeviceGetAttribute": [P, I, I], "cuDeviceGetPCIBusId": [P, I, I],
        "cuModuleLoadData": [P, P], "cuModuleGetFunction": [P, P, ct.c_char_p],
        "cuModuleUnload": [P], "cuFuncGetAttribute": [P, I, P],
        "cuOccupancyMaxActiveBlocksPerMultiprocessor": [P, P, I, Z],
        "cuLaunchKernel": [P, U, U, U, U, U, U, U, P, P, P],
        "cuEventCreate": [P, U], "cuEventRecord": [P, P], "cuEventSynchronize": [P],
        "cuEventElapsedTime": [P, P, P], "cuEventDestroy_v2": [P],
        "cuStreamSynchronize": [P], "cuStreamWaitEvent": [P, P, U],
        "cuStreamBeginCapture_v2": [P, I], "cuStreamEndCapture": [P, P],
        "cuGraphInstantiateWithFlags": [P, P, ct.c_ulonglong],
        "cuGraphLaunch": [P, P], "cuGraphExecDestroy": [P], "cuGraphDestroy": [P],
        "cuMemsetD8Async": [P, ct.c_ubyte, Z, P], "cuMemGetInfo_v2": [P, P],
    }
    if wipe_only:
        signatures = {name: signatures[name] for name in ("cuMemsetD8Async", "cuStreamSynchronize")}
        signatures.update(cuInit=[U], cuCtxSynchronize=[], cuMemcpyDtoH_v2=[P, P, Z],
                          cuDevicePrimaryCtxRetain=[P, I], cuDevicePrimaryCtxRelease_v2=[I],
                          cuCtxPushCurrent_v2=[P], cuCtxPopCurrent_v2=[P])
    for name, args in signatures.items():
        fn = getattr(cu, name)
        fn.restype, fn.argtypes, fn.errcheck = I, args, checked
    if wipe_only:
        cu.cuInit(0)
    return cu


def _fp8_skip_reason(report) -> str | None:
    """Only a known pre-Ada device rules out a native FP8 library probe."""
    try:
        device = report.get("device", {})
        if not isinstance(device.get("sm"), (list, tuple)):
            return None
        arch_sm = int(_sm(device))
    except (AttributeError, TypeError, ValueError):
        return None
    if arch_sm < 89:
        return f"native FP8 tensor cores require sm89+ (device is sm{arch_sm})"
    return None


class Bench:
    def __init__(self, blocks, report, stream=0):
        self.blocks, self.report = blocks, report
        self.cu = driver()
        self.stream = P(stream)
        self.functions = {}
        self.cores = report["device"]["sm_count"]
        self.events = P(), P()
        with ExitStack() as resources:
            for event in self.events:
                self.cu.cuEventCreate(ct.byref(event), 0)
                _on_release(resources, self.cu.cuEventDestroy_v2, event)
            self._resources = resources.pop_all()

    def require(self, condition, message):
        if not condition:
            self.report["failures"].append(message)
            raise ValueError(message)

    def load(self, data, kernels):
        module = P()
        self.cu.cuModuleLoadData(ct.byref(module), ct.c_char_p(data))
        _on_release(self._resources, self.cu.cuModuleUnload, module)
        for name, row in kernels.items():
            fn = P()
            self.cu.cuModuleGetFunction(ct.byref(fn), module, name.encode())
            self.functions[name] = fn
            for attr, key in [(1, "smem_bytes"), (3, "lmem_bytes"), (4, "registers")]:
                val = I()
                self.cu.cuFuncGetAttribute(ct.byref(val), attr, fn)
                row["driver_" + key] = val.value

    def occupancy(self, name, threads):
        value = I()
        self.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ct.byref(value), self.functions[name], threads, 0)
        return value.value

    def close(self):
        if self._resources is not None:
            resources, self._resources = self._resources, None
            _on_release(resources, self.cu.cuStreamSynchronize, self.stream)
            # Also preserve errors for callers that close in a finally block.
            resources.__exit__(*sys.exc_info())


def clocks(report):
    names = ("clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "pstate")

    def query(device):
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", device,
             "--query-gpu=" + ",".join(names), "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=5)
        return dict(zip(("sm_mhz", "memory_mhz", "power_w", "temp_c", "pstate"),
                        raw.strip().split(", "), strict=True))

    try:
        try:
            return query(report["device"]["pci_bus_id"])
        except (subprocess.CalledProcessError, ValueError):
            return query("0")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(error=str(exc))
