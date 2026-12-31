"""CUDA driver event timing and optional, diagnostic-only profiler evidence."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
import ctypes as ct
from ctypes import byref
import math
from statistics import median
import subprocess

from ...counters import timing_quality
from ...target import CounterSample, SkuFingerprint
from .counter_capture import cuda_record_to_counter_sample, parse_ncu_csv

__all__ = ("cuda_driver_available", "query_device_identity", "sample_nvml_telemetry",
           "compile_cubin_nvrtc", "CudaTier0Collector", "collect_ncu_diagnostic",
           "device_timer_sample")


_Handle = ct.c_void_p
_HandleOut = ct.POINTER(_Handle)
_IntOut = ct.POINTER(ct.c_int)
_UIntOut = ct.POINTER(ct.c_uint)
_Buffer = ct.POINTER(ct.c_char)
_Strings = ct.POINTER(ct.c_char_p)
_DevicePtr = ct.c_uint64

_CUDA = {
    "cuInit": (ct.c_uint,),
    "cuDeviceGetCount": (_IntOut,),
    "cuDeviceGet": (_IntOut, ct.c_int),
    "cuDeviceGetName": (_Buffer, ct.c_int, ct.c_int),
    "cuDeviceGetPCIBusId": (_Buffer, ct.c_int, ct.c_int),
    "cuDriverGetVersion": (_IntOut,),
    "cuDeviceGetAttribute": (_IntOut, ct.c_int, ct.c_int),
    "cuCtxGetCurrent": (_HandleOut,),
    "cuCtxSetCurrent": (_Handle,),
    "cuDevicePrimaryCtxRetain": (_HandleOut, ct.c_int),
    "cuDevicePrimaryCtxRelease_v2": (ct.c_int,),
    "cuStreamCreate": (_HandleOut, ct.c_uint),
    "cuStreamDestroy_v2": (_Handle,),
    "cuStreamSynchronize": (_Handle,),
    "cuEventCreate": (_HandleOut, ct.c_uint),
    "cuEventDestroy_v2": (_Handle,),
    "cuEventRecord": (_Handle, _Handle),
    "cuEventSynchronize": (_Handle,),
    "cuEventElapsedTime": (ct.POINTER(ct.c_float), _Handle, _Handle),
    "cuEventElapsedTime_v2": (ct.POINTER(ct.c_float), _Handle, _Handle),
    "cuModuleLoadData": (_HandleOut, ct.c_void_p),
    "cuModuleUnload": (_Handle,),
    "cuModuleGetFunction": (_HandleOut, _Handle, ct.c_char_p),
    "cuFuncGetAttribute": (_IntOut, ct.c_int, _Handle),
    "cuOccupancyMaxActiveBlocksPerMultiprocessor": (_IntOut, _Handle, ct.c_int, ct.c_size_t),
    "cuMemAlloc_v2": (ct.POINTER(_DevicePtr), ct.c_size_t),
    "cuMemFree_v2": (_DevicePtr,),
    "cuMemcpyHtoD_v2": (_DevicePtr, ct.c_void_p, ct.c_size_t),
    "cuMemcpyDtoH_v2": (ct.c_void_p, _DevicePtr, ct.c_size_t),
    "cuMemsetD8Async": (_DevicePtr, ct.c_ubyte, ct.c_size_t, _Handle),
    # Function, grid xyz, block xyz, shared bytes, stream, kernelParams, extra.
    "cuLaunchKernel": (_Handle, *(ct.c_uint,) * 7, _Handle, _HandleOut, _HandleOut),
}
_NVRTC = {
    "nvrtcVersion": (_IntOut, _IntOut),
    "nvrtcCreateProgram": (_HandleOut, ct.c_char_p, ct.c_char_p, ct.c_int, _Strings, _Strings),
    "nvrtcCompileProgram": (_Handle, ct.c_int, _Strings),
    "nvrtcGetProgramLogSize": (_Handle, ct.POINTER(ct.c_size_t)),
    "nvrtcGetProgramLog": (_Handle, _Buffer),
    "nvrtcGetCUBINSize": (_Handle, ct.POINTER(ct.c_size_t)),
    "nvrtcGetCUBIN": (_Handle, _Buffer),
    "nvrtcDestroyProgram": (_HandleOut,),
}
_NVML = {
    "nvmlInit_v2": (),
    "nvmlShutdown": (),
    "nvmlDeviceGetHandleByPciBusId_v2": (ct.c_char_p, _HandleOut),
    "nvmlDeviceGetClockInfo": (_Handle, ct.c_int, _UIntOut),
    "nvmlDeviceGetPowerUsage": (_Handle, _UIntOut),
    "nvmlDeviceGetTemperature": (_Handle, ct.c_int, _UIntOut),
    "nvmlDeviceGetCurrentClocksThrottleReasons": (_Handle, ct.POINTER(ct.c_uint64)),
    "nvmlDeviceGetMigMode": (_Handle, _UIntOut, _UIntOut),
}


def _library(name, signatures):
    """All three APIs return integer status codes. Some symbols are version-specific."""
    lib = ct.CDLL(name)
    for symbol, args in signatures.items():
        fn = getattr(lib, symbol, None)
        if fn is not None:
            fn.argtypes = args
            fn.restype = ct.c_int
    return lib


def _call(fn, *args):
    rc = fn(*args)
    if rc:
        raise RuntimeError(f"{getattr(fn, '__name__', fn)} failed with status {rc}")


def cuda_driver_available() -> bool:
    """Probe the driver without creating a context or loading a framework."""
    try:
        cu = _library("libcuda.so.1", _CUDA)
        count = ct.c_int()
        _call(cu.cuInit, 0)
        _call(cu.cuDeviceGetCount, byref(count))
        return count.value > 0
    except (OSError, AttributeError, RuntimeError):
        return False


_NVML_ERRORS = (OSError, AttributeError, RuntimeError, ct.ArgumentError)


def sample_nvml_telemetry(pci_bus_id: bytes | str) -> dict:
    """Sample the physical parent selected by PCI ID, even with remapped CUDA ordinals."""
    snapshot = dict.fromkeys(("graphics_clock_mhz", "sm_clock_mhz", "mem_clock_mhz",
                              "power_mw", "temp_c", "throttle_reasons", "mig_mode"))
    bus = pci_bus_id.encode() if isinstance(pci_bus_id, str) else pci_bus_id
    try:
        nvml = _library("libnvidia-ml.so.1", _NVML)
        if nvml.nvmlInit_v2():
            return snapshot
        try:
            handle = ct.c_void_p()
            if nvml.nvmlDeviceGetHandleByPciBusId_v2(bus, byref(handle)):
                return snapshot

            def read(name, *args, kind=ct.c_uint):
                value = kind()
                try:
                    fn = getattr(nvml, "nvmlDeviceGet" + name)
                    if not fn(handle, *args, byref(value)):
                        return value.value
                except _NVML_ERRORS:
                    pass
                return None

            snapshot.update(graphics_clock_mhz=read("ClockInfo", 0),
                            sm_clock_mhz=read("ClockInfo", 1),
                            mem_clock_mhz=read("ClockInfo", 2),
                            power_mw=read("PowerUsage"), temp_c=read("Temperature", 0),
                            throttle_reasons=read("CurrentClocksThrottleReasons", kind=ct.c_uint64))
            current, pending = ct.c_uint(), ct.c_uint()
            if not nvml.nvmlDeviceGetMigMode(handle, byref(current), byref(pending)):
                snapshot["mig_mode"] = bool(current.value)
        finally:
            nvml.nvmlShutdown()
    except _NVML_ERRORS:
        pass
    return snapshot


def query_device_identity(device_ordinal: int = 0) -> dict:
    cu = _library("libcuda.so.1", _CUDA)
    _call(cu.cuInit, 0)
    dev, version = ct.c_int(), ct.c_int()
    name, bus = ct.create_string_buffer(256), ct.create_string_buffer(32)
    _call(cu.cuDeviceGet, byref(dev), device_ordinal)
    _call(cu.cuDeviceGetName, name, len(name), dev)
    _call(cu.cuDeviceGetPCIBusId, bus, len(bus), dev)
    _call(cu.cuDriverGetVersion, byref(version))

    def attr(index):
        value = ct.c_int()
        _call(cu.cuDeviceGetAttribute, byref(value), index, dev)
        return value.value

    major, minor = attr(75), attr(76)
    arch = "sm_103a" if (major, minor) == (10, 3) else f"sm_{major}{minor}"
    sm_count, l2_bytes = attr(16), attr(38)
    device_name = name.value.decode(errors="replace")
    normalized = " ".join(device_name.lower().split())
    telemetry = sample_nvml_telemetry(bus.value)
    # The 18-SM B300 slice can expose just the parent name without NVML.
    mig = bool(telemetry["mig_mode"] or "mig" in normalized or (arch == "sm_103a" and sm_count == 18))
    if mig and "mig" not in normalized:
        normalized += " mig"
    driver_major = version.value // 1000
    sku = SkuFingerprint("nvidia", arch, normalized, sm_count, l2_bytes, driver_major)
    return dict(device=dev.value, device_name=device_name, arch=arch, arch_target=arch,
                compute_cap=(major, minor), sm_count=sm_count, l2_bytes=l2_bytes,
                max_smem_per_sm=attr(81), max_threads_per_block=attr(1), regs_per_sm=attr(82),
                warp_size=attr(10), cuda_driver_version=version.value, driver_major=driver_major,
                pci_bus_id=bus.value.decode(), mig=mig, mig_parent_telemetry=mig, sku=sku)


def compile_cubin_nvrtc(source: str, arch_target: str, *, name: str = "kernel.cu",
                        options: Sequence[str] = ()) -> tuple[bytes, str]:
    """Compile in memory for a real SM target. Include compiler diagnostics on failure."""
    for library in ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"):
        try:
            rtc = _library(library, _NVRTC)
            break
        except OSError:
            if library == "libnvrtc.so":
                raise
    major, minor = ct.c_int(), ct.c_int()
    _call(rtc.nvrtcVersion, byref(major), byref(minor))
    program = ct.c_void_p()
    _call(rtc.nvrtcCreateProgram, byref(program), source.encode(), name.encode(), 0, None, None)
    try:
        args = [f"--gpu-architecture={arch_target}", *options]
        argv = (ct.c_char_p * len(args))(*(arg.encode() for arg in args))
        size = ct.c_size_t()
        rc = rtc.nvrtcCompileProgram(program, len(args), argv)
        if rc:
            _call(rtc.nvrtcGetProgramLogSize, program, byref(size))
            log = ct.create_string_buffer(size.value)
            _call(rtc.nvrtcGetProgramLog, program, log)
            raise RuntimeError(f"nvrtcCompileProgram ({rc}) {log.value.decode(errors='replace')}")
        _call(rtc.nvrtcGetCUBINSize, program, byref(size))
        cubin = ct.create_string_buffer(size.value)
        _call(rtc.nvrtcGetCUBIN, program, cubin)
        return cubin.raw, f"{major.value}.{minor.value}"
    finally:
        _call(rtc.nvrtcDestroyProgram, byref(program))


def _statistics(raw_us):
    raw = tuple(float(t) for t in raw_us)
    if not raw:
        raise ValueError("expected positive finite device timings")
    return dict(raw_us=raw, median_us=median(raw), **timing_quality(raw))


def _dimensions(shape):
    dims = (shape, 1, 1) if isinstance(shape, int) else tuple(shape)
    if len(dims) != 3 or any(type(d) is not int or not 0 < d < 2**32 for d in dims):
        raise ValueError("expected a positive CUDA dimension or triple")
    return dims


class CudaTier0Collector:
    """Own a primary context reference and a nonblocking stream on the calling thread."""

    def __init__(self, device_ordinal: int = 0):
        self.device_ordinal = device_ordinal
        self._stack = None
        self._allocations = {}

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("collector already open")
        self.identity = query_device_identity(self.device_ordinal)
        self.sku = self.identity["sku"]
        dev = self.identity["device"]
        cu = self.cu = _library("libcuda.so.1", _CUDA)
        self._elapsed = getattr(cu, "cuEventElapsedTime_v2", None) or cu.cuEventElapsedTime
        with ExitStack() as stack:
            previous, ctx = ct.c_void_p(), ct.c_void_p()
            _call(cu.cuCtxGetCurrent, byref(previous))
            _call(cu.cuDevicePrimaryCtxRetain, byref(ctx), dev)
            stack.callback(_call, cu.cuDevicePrimaryCtxRelease_v2, dev)
            _call(cu.cuCtxSetCurrent, ctx)
            stack.callback(_call, cu.cuCtxSetCurrent, previous)
            self.stream = ct.c_void_p()
            _call(cu.cuStreamCreate, byref(self.stream), 1)
            stack.callback(_call, cu.cuStreamDestroy_v2, self.stream)
            self.start, self.end = ct.c_void_p(), ct.c_void_p()
            for event in (self.start, self.end):
                _call(cu.cuEventCreate, byref(event), 0)
                stack.callback(_call, cu.cuEventDestroy_v2, event)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._stack is not None:
            stack, self._stack = self._stack, None
            with stack:
                _call(self.cu.cuStreamSynchronize, self.stream)

    def _require_open(self):
        if self._stack is None:
            raise RuntimeError("collector is closed")

    def load_module_data(self, image: bytes):
        self._require_open()
        module = ct.c_void_p()
        _call(self.cu.cuModuleLoadData, byref(module), image)
        self._stack.callback(_call, self.cu.cuModuleUnload, module)
        return module

    def query_kernel_resources(self, module, symbol: str, block_threads: int | tuple[int, int, int],
                               dynamic_smem_bytes: int = 0) -> dict:
        """Pass the returned fn handle to launch_and_time and the dict to build_tier0_sample."""
        self._require_open()
        threads = math.prod(_dimensions(block_threads))
        if threads >= 2**31 or type(dynamic_smem_bytes) is not int or not 0 <= dynamic_smem_bytes < 2**32:
            raise ValueError("invalid block size or dynamic shared memory")
        fn, value = ct.c_void_p(), ct.c_int()
        _call(self.cu.cuModuleGetFunction, byref(fn), module, symbol.encode())
        attrs = dict(fn=fn, symbol=symbol, block_threads=threads, dynamic_smem_bytes=dynamic_smem_bytes)
        for index, field in enumerate(("max_threads_per_block", "static_smem_bytes",
                                       "const_size_bytes", "local_bytes", "regs")):
            _call(self.cu.cuFuncGetAttribute, byref(value), index, fn)
            attrs[field] = value.value
        _call(self.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor, byref(value), fn,
              threads, ct.c_size_t(dynamic_smem_bytes))
        attrs["occupancy_blocks_per_sm"] = value.value
        return attrs

    def alloc(self, nbytes: int) -> int:
        self._require_open()
        if type(nbytes) is not int or not 0 < nbytes < 2**64:
            raise ValueError("expected positive allocation size")
        ptr = ct.c_uint64()
        _call(self.cu.cuMemAlloc_v2, byref(ptr), ct.c_size_t(nbytes))
        self._allocations[ptr.value] = ptr
        self._stack.callback(self._release, ptr)
        return ptr.value

    def _release(self, ptr):
        # An explicitly freed address can be reused by a subsequent allocation.
        if self._allocations.get(ptr.value) is ptr:
            _call(self.cu.cuMemFree_v2, ptr)
            del self._allocations[ptr.value]

    def free(self, ptr: int):
        self._require_open()
        if ptr not in self._allocations:
            raise ValueError("unknown allocation")
        self._release(self._allocations[ptr])

    def memcpy_htod(self, dst: int, data: bytes):
        self._require_open()
        data = bytes(data)
        _call(self.cu.cuStreamSynchronize, self.stream)
        _call(self.cu.cuMemcpyHtoD_v2, ct.c_uint64(dst), data, ct.c_size_t(len(data)))

    def memcpy_dtoh(self, src: int, nbytes: int) -> bytes:
        self._require_open()
        data = ct.create_string_buffer(nbytes)
        _call(self.cu.cuStreamSynchronize, self.stream)
        _call(self.cu.cuMemcpyDtoH_v2, data, ct.c_uint64(src), ct.c_size_t(nbytes))
        return data.raw

    def memset_d8_async(self, dst: int, value: int, nbytes: int):
        self._require_open()
        if not 0 <= value <= 255 or not 0 <= nbytes < 2**64:
            raise ValueError("invalid byte fill")
        _call(self.cu.cuMemsetD8Async, ct.c_uint64(dst), ct.c_ubyte(value),
              ct.c_size_t(nbytes), self.stream)

    def _time(self, launch, warmups, repeats):
        self._require_open()
        if warmups < 0 or repeats < 1:
            raise ValueError("expected nonnegative warmups and positive repeats")
        for _ in range(warmups):
            launch()
        raw = []
        ms = ct.c_float()
        for _ in range(repeats):
            _call(self.cu.cuEventRecord, self.start, self.stream)
            launch()
            _call(self.cu.cuEventRecord, self.end, self.stream)
            _call(self.cu.cuEventSynchronize, self.end)
            _call(self._elapsed, byref(ms), self.start, self.end)
            raw.append(ms.value * 1000.)
        return _statistics(raw)

    def launch_and_time(self, fn, grid, block, args, *, shared_mem=0, warmups: int = 1,
                        repeats: int = 7) -> dict:
        """Use ctypes scalars for kernel arguments. Plain integers denote device pointers."""
        self._require_open()
        if type(shared_mem) is not int or not 0 <= shared_mem < 2**32:
            raise ValueError("invalid shared memory size")
        storage = [ct.c_uint64(arg) if isinstance(arg, int) else arg for arg in args]
        params = (ct.c_void_p * len(storage))(*(ct.addressof(arg) for arg in storage))
        handle = ct.c_void_p(fn) if isinstance(fn, int) else fn
        launch = (handle, *_dimensions(grid), *_dimensions(block), shared_mem, self.stream, params, None)
        return self._time(lambda: _call(self.cu.cuLaunchKernel, *launch), warmups, repeats)

    def measure_anchor(self, launch_fn, *, warmup_launches: int = 2, repeats: int = 7) -> dict:
        """Time a callback that enqueues the anchor on this collector's stream."""
        if warmup_launches < 2:
            raise ValueError("anchor requires at least 2 warmup launches")
        return self._time(launch_fn, warmup_launches, repeats)

    def build_tier0_sample(self, *, kernel_class: str, group_id: str, candidate_id: str,
                           timing: dict, resources=None, static_attrs=None,
                           anchor_drift_pct=None, parity_ok=None) -> CounterSample:
        self._require_open()
        attrs = {**(static_attrs or {}), **(resources or {})}
        attrs.pop("fn", None)
        attrs.update(nvml=sample_nvml_telemetry(self.identity["pci_bus_id"]),
                     mig_parent_telemetry=self.identity["mig_parent_telemetry"])
        return CounterSample(
            "tier0_calibration", self.sku, kernel_class, group_id, candidate_id,
            duration_us=timing["median_us"], raw_us=timing["raw_us"], perturbation_pct=0.0,
            iqr_over_median=timing["iqr_over_median"], p95_over_median=timing["p95_over_median"],
            anchor_drift_pct=anchor_drift_pct, parity_ok=parity_ok, static_attrs=attrs,
            diagnostic_only=False,
        )


def collect_ncu_diagnostic(cmd, *, sku: SkuFingerprint, kernel_class="diagnostic",
                           group_id="ncu", candidate_id="ncu", timeout_s=60.0, metrics=None,
                           run_fn=None, mig_parent_telemetry=False) -> tuple[list[CounterSample], dict]:
    """Run one NCU invocation. Never retry a permission failure or profile a MIG parent."""
    if mig_parent_telemetry or "mig" in sku.norm_device_name:
        return [], {"status": "skipped_mig"}
    if not cmd or isinstance(cmd, (str, bytes)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("expected a command argument vector and positive timeout")
    argv = ["ncu", "--csv", "--page", "raw", "--units", "base"]
    if metrics:
        names = metrics.split(",") if isinstance(metrics, str) else list(metrics)
        if "gpu__time_duration.sum" not in names:
            names.append("gpu__time_duration.sum")
        argv.extend(["--metrics", ",".join(names)])
    argv.extend(cmd)
    try:
        result = (run_fn or subprocess.run)(argv, timeout=timeout_s, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return [], {"status": "timeout"}
    except OSError as exc:
        return [], {"status": "unavailable", "error": str(exc)}
    stdout, stderr = result.stdout or "", result.stderr or ""
    if "ERR_NVGPUCTRPERM" in stdout or "ERR_NVGPUCTRPERM" in stderr:
        return [], {"status": "unavailable_perm"}
    if result.returncode:
        return [], {"status": "error", "returncode": result.returncode, "stderr": stderr}
    records = parse_ncu_csv(stdout, capture_mode="cold_flushed_micro", cache_control_all=False,
                            perturbation_pct=None)
    samples = [cuda_record_to_counter_sample(r, sku=sku, kernel_class=kernel_class,
                                             group_id=group_id, candidate_id=candidate_id)
               for r in records]
    return samples, {"status": "ok" if samples else "empty"}


def device_timer_sample(*, sku: SkuFingerprint, kernel_class: str, group_id: str,
                        candidate_id: str, baseline_us: Sequence[float],
                        instrumented_us: Sequence[float], cta_trace=None,
                        static_attrs=None) -> CounterSample:
    base = _statistics(baseline_us)["median_us"]
    stats = _statistics(instrumented_us)
    duration = stats["median_us"]
    attrs = dict(static_attrs or {}, baseline_us=tuple(baseline_us))
    if cta_trace is not None:
        attrs["cta_trace"] = cta_trace
    return CounterSample(
        "tier1_diagnostic", sku, kernel_class, group_id, candidate_id,
        duration_us=duration, perturbation_pct=100 * (duration - base) / base,
        diagnostic_only=True, static_attrs=attrs, raw_us=stats["raw_us"],
        iqr_over_median=stats["iqr_over_median"], p95_over_median=stats["p95_over_median"],
    )
