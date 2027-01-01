"""CUDA driver event timing and optional, diagnostic-only profiler evidence."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import dataclass
import ctypes as ct
from ctypes import byref
import math
from statistics import median
import subprocess
import time

from ...counters import timing_quality
from ...runtime.learn_artifacts import _deadline
from ...runtime.learn_contracts import BatchTimingV1, KernelAttrsV1
from ...target import CounterSample, SkuFingerprint
from .counter_capture import cuda_record_to_counter_sample, parse_ncu_csv

__all__ = ("cuda_driver_available", "query_device_identity", "sample_nvml_telemetry",
           "compile_cubin_nvrtc", "CudaTier0Collector", "collect_ncu_diagnostic",
           "device_timer_sample", "CapturedGraph", "NCU_LEARN_METRICS", "reset_ncu_permission_cache")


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
    "cuDeviceTotalMem_v2": (ct.POINTER(ct.c_size_t), ct.c_int),
    "cuDeviceGetUuid_v2": (_Buffer, ct.c_int),
    "cuCtxGetCurrent": (_HandleOut,),
    "cuCtxSetCurrent": (_Handle,),
    "cuDevicePrimaryCtxRetain": (_HandleOut, ct.c_int),
    "cuDevicePrimaryCtxRelease_v2": (ct.c_int,),
    "cuStreamCreate": (_HandleOut, ct.c_uint),
    "cuStreamDestroy_v2": (_Handle,),
    "cuStreamSynchronize": (_Handle,),
    "cuStreamBeginCapture_v2": (_Handle, ct.c_int),
    "cuStreamEndCapture": (_Handle, _HandleOut),
    "cuStreamWaitEvent": (_Handle, _Handle, ct.c_uint),
    "cuGraphInstantiateWithFlags": (_HandleOut, _Handle, ct.c_uint64),
    "cuGraphInstantiate": (_HandleOut, _Handle, _HandleOut, _Buffer, ct.c_size_t),
    "cuGraphInstantiate_v2": (_HandleOut, _Handle, _HandleOut, _Buffer, ct.c_size_t),
    "cuGraphUpload": (_Handle, _Handle),
    "cuGraphLaunch": (_Handle, _Handle),
    "cuGraphExecDestroy": (_Handle,),
    "cuGraphDestroy": (_Handle,),
    "cuGraphGetNodes": (_Handle, _HandleOut, ct.POINTER(ct.c_size_t)),
    "cuGraphGetEdges": (_Handle, _HandleOut, _HandleOut, ct.POINTER(ct.c_size_t)),
    "cuGraphGetEdges_v2": (_Handle, _HandleOut, _HandleOut, _Handle, ct.POINTER(ct.c_size_t)),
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
    "cuMemsetD32Async": (_DevicePtr, ct.c_uint, ct.c_size_t, _Handle),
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
    "nvmlDeviceGetEnforcedPowerLimit": (_Handle, _UIntOut),
    "nvmlDeviceGetPowerManagementLimit": (_Handle, _UIntOut),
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
                              "power_mw", "temp_c", "throttle_reasons", "raw_throttle_reasons",
                              "power_limit_mw", "mig_mode"))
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

            raw = read("CurrentClocksThrottleReasons", kind=ct.c_uint64)
            # Clear benign idle/app/sw-power-governor/sync-boost/display bits (0x117);
            # keep HW slowdown, SW/HW thermal slowdown, power brake, and unknown bits fail-closed.
            snapshot.update(graphics_clock_mhz=read("ClockInfo", 0),
                            sm_clock_mhz=read("ClockInfo", 1),
                            mem_clock_mhz=read("ClockInfo", 2),
                            power_mw=read("PowerUsage"), temp_c=read("Temperature", 0),
                            power_limit_mw=read("EnforcedPowerLimit") or read("PowerManagementLimit"),
                            raw_throttle_reasons=raw,
                            throttle_reasons=None if raw is None else raw & ~0x117)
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
    uuid = ct.create_string_buffer(16)
    uuid_ok = getattr(cu, "cuDeviceGetUuid_v2", None) and not cu.cuDeviceGetUuid_v2(uuid, dev)
    ram = ct.c_size_t()
    if getattr(cu, "cuDeviceTotalMem_v2", None):
        _call(cu.cuDeviceTotalMem_v2, byref(ram), dev)
    try:
        max_threads_per_sm = attr(39)
    except (KeyError, RuntimeError):
        max_threads_per_sm = None
    return dict(device=dev.value, device_name=device_name, arch=arch, arch_target=arch,
                device_uuid=uuid.raw.hex() if uuid_ok and any(uuid.raw) else bus.value.decode(),
                ram_bytes=ram.value or None, max_threads_per_sm=max_threads_per_sm,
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


@dataclass(slots=True)
class CapturedGraph:
    collector: CudaTier0Collector
    executable: ct.c_void_p
    nodes: int
    edges: int

    def replay(self, count=1):
        if not self.executable or count < 1:
            raise ValueError("expected a live CUDA graph and a positive replay count")
        for _ in range(count):
            _call(self.collector.cu.cuGraphLaunch, self.executable, self.collector.stream)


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
            try:
                _call(self.cu.cuStreamSynchronize, self.stream)
            except BaseException as primary:
                try:
                    stack.close()
                except BaseException as cleanup:
                    primary.add_note(f"CUDA resource release also failed: {cleanup!r}")
                raise
            stack.close()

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
        fn = ct.c_void_p()
        _call(self.cu.cuModuleGetFunction, byref(fn), module, symbol.encode())
        return self.function_resources(fn, symbol, threads, dynamic_smem_bytes)

    def function_resources(self, fn, symbol, threads, dynamic_smem_bytes=0):
        value = ct.c_int()
        attrs = dict(fn=fn, symbol=symbol, block_threads=threads, dynamic_smem_bytes=dynamic_smem_bytes)
        for index, field in enumerate(("max_threads_per_block", "static_smem_bytes",
                                       "const_size_bytes", "local_bytes", "regs")):
            _call(self.cu.cuFuncGetAttribute, byref(value), index, fn)
            attrs[field] = value.value
        _call(self.cu.cuOccupancyMaxActiveBlocksPerMultiprocessor, byref(value), fn,
              threads, ct.c_size_t(dynamic_smem_bytes))
        attrs["occupancy_blocks_per_sm"] = value.value
        return attrs

    def kernel_attrs_v1(self, resources, *, image_digest) -> KernelAttrsV1:
        r = resources
        return KernelAttrsV1("cuda_cute", r["symbol"], image_digest, r["block_threads"],
                             r.get("dynamic_smem_bytes", 0), r.get("regs"), r.get("local_bytes"),
                             r.get("static_smem_bytes"), r.get("max_threads_per_block"),
                             r.get("occupancy_blocks_per_sm"), self.identity.get("max_threads_per_sm"),
                             self.identity["warp_size"], "sm")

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

    def _time(self, launch, warmups, repeats, *, deadline_ns=None, clock_ns=time.monotonic_ns):
        self._require_open()
        if warmups < 0 or repeats < 1:
            raise ValueError("expected nonnegative warmups and positive repeats")
        for _ in range(warmups):
            if deadline_ns is not None:
                _deadline(deadline_ns, clock_ns)
            launch()
        raw = []
        ms = ct.c_float()
        for _ in range(repeats):
            if deadline_ns is not None:
                _deadline(deadline_ns, clock_ns)
            _call(self.cu.cuEventRecord, self.start, self.stream)
            launch()
            _call(self.cu.cuEventRecord, self.end, self.stream)
            _call(self.cu.cuEventSynchronize, self.end)
            _call(self._elapsed, byref(ms), self.start, self.end)
            raw.append(ms.value * 1000.)
        if deadline_ns is not None:
            _deadline(deadline_ns, clock_ns)
        return _statistics(raw)

    @contextmanager
    def capture_graph(self, enqueue):
        self._require_open()
        cu = self.cu
        graph, executable = _Handle(), _Handle()
        with ExitStack() as cleanup:
            _call(cu.cuStreamSynchronize, self.stream)
            # Mode 1 (CU_STREAM_CAPTURE_MODE_THREAD_LOCAL). Keep begin/end on this collector's thread.
            _call(cu.cuStreamBeginCapture_v2, self.stream, 1)
            try:
                enqueue()
            finally:
                # Even an invalidated capture must be ended before the stream can be reused.
                try:
                    status = cu.cuStreamEndCapture(self.stream, byref(graph))
                finally:
                    if graph:
                        cleanup.callback(_call, cu.cuGraphDestroy, graph)
            if status or not graph:
                raise RuntimeError(f"CUDA end capture failed ({status})")
            nodes, edges = ct.c_size_t(), ct.c_size_t()
            _call(cu.cuGraphGetNodes, graph, None, byref(nodes))
            if getattr(cu, "cuGraphGetEdges_v2", None):
                _call(cu.cuGraphGetEdges_v2, graph, None, None, None, byref(edges))
            else:
                _call(cu.cuGraphGetEdges, graph, None, None, byref(edges))
            try:
                if getattr(cu, "cuGraphInstantiateWithFlags", None):
                    _call(cu.cuGraphInstantiateWithFlags, byref(executable), graph, 0)
                else:
                    instantiate = getattr(cu, "cuGraphInstantiate_v2", None) or cu.cuGraphInstantiate
                    _call(instantiate, byref(executable), graph, None, None, 0)
            finally:
                if executable:
                    cleanup.callback(_call, cu.cuGraphExecDestroy, executable)
            if not executable:
                raise RuntimeError("missing executable graph")
            cleanup.callback(_call, cu.cuStreamSynchronize, self.stream)
            if getattr(cu, "cuGraphUpload", None):
                _call(cu.cuGraphUpload, executable, self.stream)
            captured = CapturedGraph(self, executable, nodes.value, edges.value)
            try:
                yield captured
            finally:
                captured.executable = None

    @contextmanager
    def capture_forkjoin_graph(self, lanes, ops_by_lane_fn):
        """One callable per node. Each receives its lane index and nonblocking stream."""
        ops = tuple(ops_by_lane_fn)
        if lanes != 4 or len(ops) <= lanes:
            raise ValueError("expected four populated lanes")
        cu = self.cu
        with ExitStack() as cleanup:
            workers = [_Handle() for _ in range(lanes)]
            fork, joins = _Handle(), [_Handle() for _ in workers]
            for stream in workers:
                try:
                    _call(cu.cuStreamCreate, byref(stream), 1)
                finally:
                    if stream:
                        cleanup.callback(_call, cu.cuStreamDestroy_v2, stream)
            for event in (fork, *joins):
                try:
                    _call(cu.cuEventCreate, byref(event), 2)
                finally:
                    if event:
                        cleanup.callback(_call, cu.cuEventDestroy_v2, event)

            def enqueue():
                _call(cu.cuEventRecord, fork, self.stream)
                for stream in workers:
                    _call(cu.cuStreamWaitEvent, stream, fork, 0)
                for i, op in enumerate(ops):
                    op(i % lanes, workers[i % lanes])
                for stream, event in zip(workers, joins):
                    _call(cu.cuEventRecord, event, stream)
                    _call(cu.cuStreamWaitEvent, self.stream, event, 0)

            with self.capture_graph(enqueue) as graph:
                if (graph.nodes, graph.edges) != (len(ops), len(ops) - lanes):
                    raise RuntimeError("invalid CUDA fork/join topology")
                yield graph

    def time_graph(self, replay_fn, *, inner_rows=16, warmups=6, repeats=15,
                   deadline_ns=None, clock_ns=time.monotonic_ns) -> dict:
        if inner_rows < 1:
            raise ValueError("expected a positive replay count")

        def batch():
            for _ in range(inner_rows):
                replay_fn()

        times = self._time(batch, warmups, repeats, deadline_ns=deadline_ns, clock_ns=clock_ns)["raw_us"]
        result = _statistics(t / inner_rows for t in times)
        graph = getattr(replay_fn, "__self__", None)
        nodes = getattr(graph, "nodes", 1)
        mode = "graph_parallel" if getattr(graph, "edges", 0) == nodes - 4 else "graph_chain"
        timing = BatchTimingV1("cuda_event", mode, inner_rows, nodes, times, result["raw_us"], None, None)
        return dict(result, batch_us=times, inner_rows=inner_rows, batch_timing=timing)

    def measure_direct_launch(self, enqueue_fn, *, launches, warmups=6, repeats=15, inner_reps=1,
                              deadline_ns=None, clock_ns=time.monotonic_ns) -> dict:
        if launches < 1 or inner_reps < 1:
            raise ValueError("expected positive launch and batch counts")

        def batch():
            for _ in range(launches * inner_reps):
                enqueue_fn()

        times = self._time(batch, warmups, repeats, deadline_ns=deadline_ns, clock_ns=clock_ns)["raw_us"]
        return dict(_statistics(t / inner_reps for t in times), batch_us=times, inner_rows=inner_reps)

    def stabilize_clocks(self, burn_fn, anchor_fn, *, deadline_ns=None, clock_ns=time.monotonic_ns,
                         max_windows=12, required_stable=3, spread_pct=2.0) -> dict:
        if min(max_windows, required_stable) < 1 or spread_pct < 0:
            raise ValueError("invalid clock stabilization window")
        history = []
        for window in range(1, max_windows + 1):
            if deadline_ns is not None:
                _deadline(deadline_ns, clock_ns)
            burn_fn()
            anchor = anchor_fn()
            anchor = anchor["median_us"] if isinstance(anchor, dict) else anchor
            nvml = sample_nvml_telemetry(self.identity["pci_bus_id"])
            core, memory = nvml.get("sm_clock_mhz"), nvml.get("mem_clock_mhz")
            available = bool(core and memory)
            history.append((core, memory) if available else (anchor,))
            recent = history[-required_stable:]
            stable = (len(recent) == required_stable and len({len(x) for x in recent}) == 1 and
                      all(min(x) > 0 and 100 * (max(x) - min(x)) <= spread_pct * min(x)
                          for x in zip(*recent)))
            if stable:
                break
        limit = nvml.get("power_limit_mw")
        return dict(clock_core_mhz=core or None, clock_memory_mhz=memory or None, temperature_c=nvml.get("temp_c"),
                    power_limit_w=limit / 1000 if limit else None, throttled=bool(nvml.get("throttle_reasons")),
                    throttle_reasons=nvml.get("throttle_reasons"), raw_throttle_reasons=nvml.get("raw_throttle_reasons"),
                    stable=stable, windows=window, nvml_available=available)

    def measure_perturbation_pct(self, workload_fn, *, warmups=3, repeats=9) -> float:
        """Alternate matched outer windows with and without per-iteration events."""
        if warmups < 0 or repeats < 1:
            raise ValueError("invalid perturbation sample counts")
        with ExitStack() as cleanup:
            start, end = _Handle(), _Handle()
            for event in (start, end):
                _call(self.cu.cuEventCreate, byref(event), 0)
                cleanup.callback(_call, self.cu.cuEventDestroy_v2, event)

            def batch(instrument):
                for _ in range(4):
                    if instrument:
                        _call(self.cu.cuEventRecord, start, self.stream)
                    workload_fn()
                    if instrument:
                        _call(self.cu.cuEventRecord, end, self.stream)

            times = ([], [])
            for i in range(-warmups, repeats):
                for instrument in (i % 2, 1 - i % 2):
                    elapsed = self._time(lambda: batch(instrument), 0, 1)["median_us"]
                    if i >= 0:
                        times[instrument].append(elapsed)
            ratio = 100 * (median(times[1]) / median(times[0]) - 1)
            if not math.isfinite(ratio):
                raise RuntimeError("invalid CUDA event perturbation")
            return ratio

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
                           anchor_drift_pct=None, parity_ok=None, perturbation_pct: float = 0.0,
                           kernel_attrs: KernelAttrsV1 | Sequence[KernelAttrsV1] | None = None) -> CounterSample:
        self._require_open()
        attrs = {**(static_attrs or {}), **(resources or {})}
        attrs.pop("fn", None)
        if kernel_attrs is not None:
            attrs["kernel_attrs"] = (kernel_attrs.to_dict() if isinstance(kernel_attrs, KernelAttrsV1)
                                     else tuple(item.to_dict() for item in kernel_attrs))
        if "nvml" not in attrs:
            attrs["nvml"] = sample_nvml_telemetry(self.identity["pci_bus_id"])
        attrs["mig_parent_telemetry"] = self.identity["mig_parent_telemetry"]
        return CounterSample(
            "tier0_calibration", self.sku, kernel_class, group_id, candidate_id,
            duration_us=timing["median_us"], raw_us=timing["raw_us"], perturbation_pct=perturbation_pct,
            iqr_over_median=timing["iqr_over_median"], p95_over_median=timing["p95_over_median"],
            anchor_drift_pct=anchor_drift_pct, parity_ok=parity_ok, static_attrs=attrs,
            diagnostic_only=False,
        )


NCU_LEARN_METRICS = ("gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
                     "lts__t_sector_hit_rate.pct", "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct")
_permission_denied = set()


def reset_ncu_permission_cache():
    _permission_denied.clear()


def collect_ncu_diagnostic(cmd, *, sku: SkuFingerprint, kernel_class="diagnostic",
                           group_id="ncu", candidate_id="ncu", timeout_s=60.0, metrics=None,
                           manifest=None, probe_dram_amplification: float | None = None, cache_permission=False,
                           run_fn=None, mig_parent_telemetry=False) -> tuple[list[CounterSample], dict]:
    """Run one NCU invocation. Never retry a permission failure or profile a MIG parent."""
    if mig_parent_telemetry or "mig" in sku.norm_device_name:
        return [], {"status": "skipped_mig"}
    if cache_permission and sku in _permission_denied:
        return [], {"status": "unavailable_perm"}
    if not cmd or isinstance(cmd, (str, bytes)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("expected a command argument vector and positive timeout")
    argv = ["ncu", "--csv", "--page", "raw", "--print-units", "base"]
    if metrics is None:
        metrics = NCU_LEARN_METRICS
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
        if cache_permission:
            _permission_denied.add(sku)
        return [], {"status": "unavailable_perm"}
    if result.returncode:
        return [], {"status": "error", "returncode": result.returncode, "stderr": stderr or stdout}
    try:
        records = parse_ncu_csv(stdout, capture_mode="cold_flushed_micro", cache_control_all=False,
                                perturbation_pct=None, manifest=manifest)
        samples = [cuda_record_to_counter_sample(r, sku=sku, kernel_class=kernel_class,
                    group_id=group_id, candidate_id=candidate_id, probe_dram_amplification=probe_dram_amplification)
                   for r in records]
    except (ValueError, TypeError, KeyError, OverflowError, csv.Error) as exc:
        return [], {"status": "parse_error", "error": str(exc)}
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
