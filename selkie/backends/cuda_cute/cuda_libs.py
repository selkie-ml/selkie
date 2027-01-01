"""CUDA discovery and native signatures. Importing this module loads no DLLs.

Win64 x86-64 has a single calling convention for cdecl and stdcall, so CDLL
also works for CUDAAPI and NVML there. Handles are pointers, CUdeviceptr is
uint64_t, and byte counts are size_t. Windows long remains 32 bits.
"""
from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import re
import shutil
import sys
from threading import Lock

from ... import _platform


def dll_suffix() -> str:
    return {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


def nvcc_arch_flags(arch: str, *, accelerated: bool = False, shared: bool = True) -> tuple[str, ...]:
    """Return nvcc architecture flags. CUDA 13.2 -shared builds require -gencode for sm_103a."""
    code = arch.removeprefix("sm_").removeprefix("sm")
    is_a = code.endswith("a") or accelerated or code == "103"
    base = code.removesuffix("a")
    if shared and is_a:
        return ("-gencode", f"arch=compute_{base}a,code=sm_{base}a")
    suffix = "a" if is_a else ""
    return (f"-arch=sm_{base}{suffix}",)


def shared_flags(compiler=None) -> tuple[str, ...]:
    """Graph and numcheck libraries must share the same CUDA runtime."""
    if sys.platform == "win32":
        return ("--shared", "--cudart=shared") if compiler else ("--shared",)
    if compiler:
        libdir = Path(compiler).resolve().parent.parent / "lib64"
        return ("-shared", "--cudart=shared", "-Xcompiler", "-fPIC",
                "-Xlinker", "-rpath", "-Xlinker", str(libdir))
    return ("-shared", "-Xcompiler=-fPIC")


def shared_source(source: str) -> str:
    """Export only the generated host C entry points, never device kernels."""
    if sys.platform != "win32":
        return source
    source = source.replace('__attribute__((visibility("default"))) ', '')
    return re.sub(r'extern "C" (?=(?:const )?(?:int|void)\b)',
                  'extern "C" __declspec(dllexport) ', source)


def _version(path):
    return tuple(map(int, re.findall(r"\d+", Path(path).name)))


def _env_roots(*keys):
    versions = sorted((k for k in os.environ if k.startswith("CUDA_PATH_V")),
                      key=_version, reverse=True)
    for key in (*keys, *versions):
        if value := os.environ.get(key):
            yield Path(value)


def _windows_roots():
    base = Path(os.getenv("ProgramW6432") or os.getenv("ProgramFiles") or r"C:\Program Files")
    return sorted((base / "NVIDIA GPU Computing Toolkit/CUDA").glob("v*"),
                  key=_version, reverse=True)


def _toolkits():
    if sys.platform == "win32":
        yield from _env_roots("CUDA_PATH", "CUDA_HOME")
        yield from _windows_roots()
    else:
        yield from _env_roots("CUDA_HOME", "CUDA_PATH")
        yield Path("/usr/local/cuda")
        yield from sorted(Path("/usr/local").glob("cuda-*"), key=_version, reverse=True)


def _packages():
    # Wheel layouts differ between CUDA 12 (component) and 13 (cu13).
    for entry in sys.path:
        if entry and Path(entry).is_absolute():
            root = Path(entry) / "nvidia"
            if root.is_dir():
                if sys.platform == "win32":
                    for package in ("cuda_nvrtc", "cublas", "cuda_runtime", "cuda_cupti", "cu13"):
                        yield root / package
                else:
                    yield from root.glob("cu*")
    if sys.platform != "win32":
        yield from Path("/usr/local/lib").glob("python*/dist-packages/nvidia/cu*")


_SYSTEM_LIBS = ("/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64-nvidia")


def _path_dirs():
    for entry in os.get_exec_path():
        path = Path(entry.strip('"'))
        if path.is_absolute():
            yield path


def cuda_bin_dirs() -> list[Path]:
    win = sys.platform == "win32"
    dirs = [root / ("bin" if win else "lib64") for root in _toolkits()]
    if win:
        # CUDA 13 also ships platform-specific DLLs in bin/x64. A toolkit
        # found only through PATH still needs its shared cudart registered.
        dirs.extend(p for p in _path_dirs() if (p / "nvcc.exe").is_file())
        dirs = [p for d in dirs for p in (d, d / "x64")]
    else:
        dirs.extend(map(Path, _SYSTEM_LIBS))
    dirs.extend(root / ("bin" if win else "lib") for root in _packages())
    return [p for p in dict.fromkeys(dirs) if p.is_dir()]


_dll_lock = Lock()
_dll_handles: list[object] = []
_registered: set[Path] = set()


def register_cuda_dll_dirs() -> list[object]:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return []
    with _dll_lock:
        for directory in cuda_bin_dirs():
            path = directory.absolute()
            if path not in _registered:
                _dll_handles.append(os.add_dll_directory(str(path)))
                _registered.add(path)
        return _dll_handles.copy()


def find_nvcc() -> str | None:
    win = sys.platform == "win32"

    def locate(roots):
        for root in roots:
            path = root / "bin" / ("nvcc.exe" if win else "nvcc")
            if path.is_file() and (win or os.access(path, os.X_OK)):
                return str(path.absolute())
        return None

    return (locate(_env_roots("CUDA_HOME", "CUDA_PATH")) or shutil.which("nvcc")
            or locate(_windows_roots() if win else [Path("/usr/local/cuda")]))


def toolkit_root() -> Path:
    if root := next(_env_roots("CUDA_HOME", "CUDA_PATH"), None):
        return root
    if compiler := find_nvcc():
        return Path(compiler).resolve().parent.parent
    return next(_toolkits(), Path(sys.prefix))


def _windows_candidates(pattern, names=(), *, preferred=None, extras=(), exact_re=None):
    register_cuda_dll_dirs()
    dirs = cuda_bin_dirs() + list(extras)
    # Modern ctypes does not search PATH for dependencies by default. Use
    # absolute paths so the loader also searches the selected DLL's directory.
    dirs.extend(_path_dirs())
    if preferred:
        dirs.insert(0, preferred)

    def priority(path):
        standard = exact_re is None or exact_re.fullmatch(path.name) is not None
        return standard, path.parent == preferred, _version(path)

    matches = (p for d in dict.fromkeys(dirs) if d == preferred or (d.is_absolute() and d.is_dir())
               for p in d.glob(pattern) if ".alt." not in p.name.lower())
    yield from sorted(matches, key=priority, reverse=True)
    yield from (name for name in names if ".alt." not in name.lower())


def _linux_candidates(names, pattern, preferred=None, extras=()):
    if preferred:
        yield from (preferred / name for name in names)
        yield from sorted(preferred.glob(pattern), key=_version, reverse=True)
    yield from names
    for directory in (*cuda_bin_dirs(), *extras):
        yield from sorted(directory.glob(pattern), key=_version, reverse=True)


def _nvrtc_paths(preferred_dir):
    if sys.platform == "win32":
        return _windows_candidates(
            "nvrtc64_*.dll", ("nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"),
            preferred=preferred_dir, exact_re=re.compile(r"nvrtc64_\d+_\d+\.dll", re.IGNORECASE))
    return _linux_candidates(("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so",
                              "libnvrtc.so.11.2"), "libnvrtc.so*", preferred_dir)


def load_library(name, signatures):
    lib = ct.CDLL(str(name))
    for symbol, args in signatures.items():
        fn = getattr(lib, symbol, None)
        if fn is not None:
            fn.argtypes = args
            fn.restype = ct.c_char_p if symbol == "nvrtcGetErrorString" else ct.c_int
    return lib


def _load(paths, signatures):
    last = None
    for name in paths:
        try:
            return load_library(name, signatures)
        except OSError as exc:
            last = exc
    if last is None:
        raise OSError("No CUDA library candidates found")
    raise last


def driver_name() -> str:
    return "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"


def load_cuda_driver() -> ct.CDLL:
    names = [driver_name()]
    if sys.platform != "win32":
        names.extend(Path(d) / driver_name() for d in _SYSTEM_LIBS)
        names.append("libcuda.so")
    return _load(names, _CUDA)


def load_nvrtc(*, preferred_dir: Path | None = None) -> ct.CDLL:
    return _load(_nvrtc_paths(preferred_dir), _NVRTC)


def nvrtc_candidates():
    """Glue compilation retries other NVRTC/header pairs on target mismatch."""
    roots = [*_toolkits(), *_packages()]
    seen = set()
    for path in _nvrtc_paths(None):
        try:
            lib = load_library(path, _NVRTC)
        except OSError:
            continue
        actual = Path(path)
        if sys.platform.startswith("linux") and not actual.is_absolute():
            try:
                lines = Path("/proc/self/maps").read_text().splitlines()
            except OSError:
                lines = ()
            for line in lines:
                mapped = Path(line.split()[-1])
                if mapped.is_absolute() and mapped.name.startswith(actual.name):
                    actual = mapped
                    break
        if actual.resolve() in seen:
            continue
        seen.add(actual.resolve())
        first = [actual.parent.parent, actual.resolve().parent.parent] if actual.is_absolute() else []
        for root in dict.fromkeys(first + roots):
            inc = root / "include"
            if all((inc / h).is_file() for h in ("cuda_bf16.h", "cuda_fp16.h")):
                yield lib, str(actual), inc
                break


def load_cublaslt() -> ct.CDLL:
    if sys.platform == "win32":
        paths = _windows_candidates("cublasLt64_*.dll", ("cublasLt64_13.dll", "cublasLt64_12.dll"))
    else:
        paths = _linux_candidates(("libcublasLt.so.13", "libcublasLt.so.12",
                                   "/usr/local/cuda/lib64/libcublasLt.so.13", "libcublasLt.so"),
                                  "libcublasLt.so*")
    return _load(paths, _CUBLASLT)


def load_nvml() -> ct.CDLL:
    if sys.platform == "win32":
        return _load(("nvml.dll",
                      Path(os.getenv("ProgramW6432", r"C:\Program Files")) / "NVIDIA Corporation/NVSMI/nvml.dll",
                      Path(os.getenv("SystemRoot", r"C:\Windows")) / "System32/nvml.dll"), _NVML)
    return _load(("libnvidia-ml.so.1",), _NVML)


def load_cupti() -> ct.CDLL:
    if sys.platform == "win32":
        extras = [root / "extras/CUPTI/lib64" for root in _toolkits()]
        paths = _windows_candidates("cupti64_*.dll", extras=extras)
    else:
        toolkit = toolkit_root()
        extras = [root / "extras/CUPTI/lib64" for root in dict.fromkeys([toolkit, *_toolkits()])]
        paths = _linux_candidates(("libcupti.so.13", "libcupti.so.12", "libcupti.so"),
                                  "libcupti.so*", extras=[toolkit / "lib64", *extras])
    return _load(paths, _CUPTI)


def free_library(lib: ct.CDLL | None) -> bool:
    return _platform.free_library(lib)


# Explicit native signatures, including optional symbols on older drivers.
_Handle = ct.c_void_p
_HandleOut = ct.POINTER(_Handle)
_IntOut = ct.POINTER(ct.c_int)
_UIntOut = ct.POINTER(ct.c_uint)
_Buffer = ct.POINTER(ct.c_char)
_Strings = ct.POINTER(ct.c_char_p)
_DevicePtr = ct.c_uint64

_CUDA = {
    "cuGetErrorString": (ct.c_int, ct.POINTER(ct.c_char_p)),
    "cuDeviceComputeCapability": (_IntOut, _IntOut, ct.c_int),
    "cuCtxGetDevice": (_IntOut,),
    "cuCtxCreate_v2": (_HandleOut, ct.c_uint, ct.c_int),
    "cuCtxDestroy_v2": (_Handle,),
    "cuCtxPushCurrent_v2": (_Handle,),
    "cuCtxPopCurrent_v2": (_HandleOut,),
    "cuCtxSynchronize": (),
    "cuMemGetInfo_v2": (ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)),
    "cuMemHostAlloc": (_HandleOut, ct.c_size_t, ct.c_uint),
    "cuMemAllocHost_v2": (_HandleOut, ct.c_size_t),
    "cuMemFreeHost": (_Handle,),
    "cuMemcpyDtoD_v2": (_DevicePtr, _DevicePtr, ct.c_size_t),
    "cuMemcpyDtoDAsync_v2": (_DevicePtr, _DevicePtr, ct.c_size_t, _Handle),
    "cuMemcpyHtoDAsync_v2": (_DevicePtr, _Handle, ct.c_size_t, _Handle),
    "cuMemcpyDtoHAsync_v2": (_Handle, _DevicePtr, ct.c_size_t, _Handle),
    "cuMemsetD16_v2": (_DevicePtr, ct.c_ushort, ct.c_size_t),
    "cuFuncSetAttribute": (_Handle, ct.c_int, ct.c_int),
    "cuLaunchKernelEx": (_Handle, _Handle, _HandleOut, _HandleOut),
    "cuModuleLoadDataEx": (_HandleOut, _Handle, ct.c_uint, _IntOut, _HandleOut),
    "cuTensorMapEncodeTiled": (_Handle, ct.c_int, ct.c_uint, _Handle, _Handle, _Handle,
                               _Handle, _Handle, ct.c_int, ct.c_int, ct.c_int, ct.c_int),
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
    "nvrtcGetPTXSize": (_Handle, ct.POINTER(ct.c_size_t)),
    "nvrtcGetPTX": (_Handle, _Buffer),
    "nvrtcGetErrorString": (ct.c_int,),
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
_CUBLASLT = {
    "cublasLtCreate": (_HandleOut,),
    "cublasLtDestroy": (_Handle,),
    "cublasLtMatmulDescCreate": (_HandleOut, ct.c_int, ct.c_int),
    "cublasLtMatmulDescDestroy": (_Handle,),
    "cublasLtMatmulDescSetAttribute": (_Handle, ct.c_int, _Handle, ct.c_size_t),
    "cublasLtMatmulPreferenceCreate": (_HandleOut,),
    "cublasLtMatmulPreferenceDestroy": (_Handle,),
    "cublasLtMatmulPreferenceSetAttribute": (_Handle, ct.c_int, _Handle, ct.c_size_t),
    "cublasLtMatrixLayoutCreate": (_HandleOut, ct.c_int, ct.c_uint64, ct.c_uint64, ct.c_int64),
    "cublasLtMatrixLayoutDestroy": (_Handle,),
    "cublasLtMatmulAlgoGetHeuristic": (*(_Handle,) * 7, ct.c_int, _Handle, _IntOut),
    "cublasLtMatmul": (*(_Handle,) * 14, ct.c_size_t, _Handle),
}
_CUPTI = {
    "cuptiActivityEnable": (ct.c_int,),
    "cuptiActivityDisable": (ct.c_int,),
    "cuptiActivityFlushAll": (ct.c_uint32,),
    "cuptiActivityGetNextRecord": (_Handle, ct.c_size_t, _HandleOut),
    "cuptiActivityRegisterCallbacks": (_Handle, _Handle),
}
