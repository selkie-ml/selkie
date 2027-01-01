"""Offline CUDA calibration. Importing this module never opens a driver or builds code."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import stat
from statistics import median
import subprocess
import sys
import tempfile
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from uuid import UUID
import weakref

from . import cuda_libs

from ..._platform import win_retry_sharing
from ...probe import join_delta
from ...target import (DeviceKey, ProbeMeasurement, TargetProfile, cache_plateau_gbs,
                       detect_cache_knee)

_MIB = 1 << 20
_FOOTPRINTS = (1, 2, 4, 8, 16, 24, 32, 40, 48, 64, 96, 128, 192, 256)
_FANINS = (2, 4, 8, 16, 32, 64, 256, 1024)
_BLOCKS = 7
_ARCHES = ("sm75", "sm80", "sm89", "sm90", "sm100", "sm103")


def _windows_cache_root(subdir):
    if configured := os.getenv("SELKIE_CUDA_CACHE_ROOT"):
        root = Path(configured)
    elif local := os.getenv("LOCALAPPDATA"):
        root = Path(local) / "selkie/cuda_cache"
    else:
        root = Path(tempfile.gettempdir()) / "selkie_cuda_cache"
    child = PureWindowsPath(subdir)
    if not root.is_absolute() or not root.name or ".." in root.parts:
        raise ValueError("expected an absolute private CUDA cache directory")
    if child.anchor or any(":" in p or p.endswith((".", " ")) for p in child.parts):
        raise ValueError("expected a relative cache subdirectory without '..'")
    path = root.joinpath(*child.parts)
    # Check each ancestor before creating anything below it. Junctions and
    # other reparse points can redirect writes just like symbolic links.
    for directory in (*reversed(path.parents), path):
        try:
            info = directory.lstat()
        except FileNotFoundError:
            directory.mkdir(mode=0o700, exist_ok=True)
            info = directory.lstat()
        if (not stat.S_ISDIR(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise PermissionError(f"unsafe CUDA cache directory: {directory}")
    return path


def ram_cache_root(subdir: str = "") -> Path:
    """Create private cache directories on Linux tmpfs or in the Windows user profile."""
    if sys.platform == "win32":
        return _windows_cache_root(subdir)
    shm = Path("/dev/shm")
    root = Path(os.environ.get("SELKIE_CUDA_CACHE_ROOT", "/dev/shm/.selkie_cache"))
    child = Path(subdir)
    if shm not in root.parents or ".." in root.parts or shm not in root.resolve().parents:
        raise ValueError("SELKIE_CUDA_CACHE_ROOT must be strictly inside /dev/shm/")
    if child.is_absolute() or ".." in child.parts:
        raise ValueError("cache subdirectory must be a relative path without '..'")

    path = root / child
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(shm, flags)
    try:
        for part in path.relative_to(shm).parts:
            try:
                os.mkdir(part, mode=0o700, dir_fd=fd)
            except FileExistsError:
                pass
            try:
                nested = os.open(part, flags, dir_fd=fd)
            except NotADirectoryError as exc:
                raise PermissionError(f"not a real cache directory: {part}") from exc
            os.close(fd)
            fd = nested
            if os.fstat(fd).st_uid != os.getuid():
                raise PermissionError(f"cache directory owned by another user: {part}")
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)
    return path


def ram_cuda_env(tmp_dir: str | Path) -> dict[str, str]:
    t = str(tmp_dir)
    return dict(os.environ, TMPDIR=t, TMP=t, TEMP=t, CUDA_CACHE_PATH=t, CUPTI_CACHE_DIR=t,
                PYTHONDONTWRITEBYTECODE="1")


def arch_capabilities(arch: str, toolkit_version: tuple[int, int] | None = None) -> dict[str, object]:
    """Return hardware capabilities, gating compiler features when a release is known."""
    if arch not in _ARCHES:
        raise ValueError(f"unsupported CUDA device architecture {arch}")
    sm = int(arch[2:])
    return dict(arch=arch, sm=sm, int8=True, fp16=True, bf16=sm >= 80, tf32=sm >= 80,
                cp_async=sm >= 80, fp8_hw=sm >= 89,
                fp8_mma=sm >= 89 and (toolkit_version is None or toolkit_version >= (12, 4)),
                tma=sm >= 90, wgmma=sm == 90,
                pdl=sm >= 90 and (toolkit_version is None or toolkit_version >= (12, 3)),
                fp4=sm >= 100 and (toolkit_version is None or toolkit_version >=
                                   ((12, 9) if sm == 103 else (12, 8))),
                causal_copy_kind=("tma_zero_fill" if sm >= 90 else
                                  "cp_async_zero_fill" if sm >= 80 else "checked_zero_fill"))


class _Trial(ct.Structure):
    _fields_ = [("name", ct.c_char_p),
                *((s, ct.c_uint32) for s in ("groups", "threads", "x", "y", "z")),
                *((s, ct.c_uint64) for s in ("gpu", "wall", "checksum"))]


class _Device(ct.Structure):
    _fields_ = [("name", ct.c_char*256), ("pci", ct.c_char*32), ("uuid", ct.c_ubyte*16),
                *((s, ct.c_int) for s in ("sm", "cores", "warp", "threads", "driver",
                                          "runtime", "sdk")),
                *((s, ct.c_uint64) for s in ("shared", "l2", "ram"))]


def nvcc_path() -> str | None:
    return cuda_libs.find_nvcc()


def nvcc_version(compiler: str | None = None) -> tuple[int, int] | None:
    """Return the toolkit release reported by nvcc, if known."""
    return _release(_nvcc_output(compiler or nvcc_path()))


def _nvcc_output(compiler):
    if not compiler:
        return None
    try:
        return subprocess.check_output([compiler, "--version"], text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None


def _release(output):
    match = re.search(r"\brelease\s+(\d+)\.(\d+)\b", output or "")
    return (int(match[1]), int(match[2])) if match else None


def _checked_toolchain(compiler, arch):
    output = _nvcc_output(compiler)
    release = _release(output)
    _check_toolkit(arch, release)
    return compiler, arch, release, output


def _device_arch() -> str:
    # Detect the actual visible device before compiling. An sm80-only binary
    # would silently execute the FP8 stub on an Ada GPU.
    try:
        cuda = cuda_libs.load_cuda_driver()
        device, major, minor = ct.c_int(), ct.c_int(), ct.c_int()
        if cuda.cuInit(0) or cuda.cuDeviceGet(ct.byref(device), 0):
            raise RuntimeError("no usable CUDA device at ordinal 0")
        attribute = getattr(cuda, "cuDeviceGetAttribute", None)
        if (attribute is None or attribute(ct.byref(major), 75, device)
                or attribute(ct.byref(minor), 76, device)):
            if cuda.cuDeviceComputeCapability(ct.byref(major), ct.byref(minor), device):
                raise RuntimeError("no usable CUDA device at ordinal 0")
    except (AttributeError, OSError) as exc:
        raise RuntimeError("CUDA probe requires a working NVIDIA driver") from exc
    arch = f"sm{major.value}{minor.value}"
    if arch not in _ARCHES:
        raise RuntimeError(f"unsupported CUDA device architecture {arch}")
    return arch


def cuda_available() -> bool:
    try:
        compiler = nvcc_path()
        if not compiler:
            return False
        arch = _device_arch()
        _checked_toolchain(compiler, arch)
        return True
    except Exception:
        return False


def probe_cuda_source() -> str:
    return Path(__file__).with_name("probe.cu").read_text(encoding="utf-8")


_library_fd_lock = Lock()
_next_library_fd = 3


def _cleanup_dll(owner, path):
    # Windows holds an image section open until its last loader reference goes.
    if not cuda_libs.free_library(owner) and owner._handle:
        raise OSError(f"FreeLibrary failed for {path}")
    win_retry_sharing(lambda: path.unlink(missing_ok=True))
    win_retry_sharing(path.parent.rmdir)
    return True


def unload_ram_cdll(lib: ct.CDLL | None) -> bool:
    cleanup = vars(lib).get("unload") if lib is not None else None
    return bool(cleanup and cleanup())


def load_ram_cdll(so_bytes: bytes, label: str = "selkie_cuda") -> ct.CDLL:
    """Use a private DLL on Windows or a Linux memfd even on noexec tmpfs."""
    if sys.platform == "win32":
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
            raise ValueError("invalid DLL label")
        cuda_libs.register_cuda_dll_dirs()
        directory = tempfile.mkdtemp(prefix=f"{label}_", dir=str(ram_cache_root("dlls")))
        path = Path(directory, "image.dll")
        owner = SimpleNamespace(_handle=0)
        try:
            with path.open("xb") as image:
                image.write(so_bytes)
            lib = ct.CDLL(str(path))
            # A finalizer holding lib itself would keep it alive forever.
            # Share one release token with free_library and explicit unload.
            owner._handle = lib._handle
            lib._selkie_owner = owner
            lib.unload = weakref.finalize(lib, _cleanup_dll, owner, path)
            lib.unload.atexit = True
            return lib
        except BaseException:
            _cleanup_dll(owner, path)
            raise

    import fcntl

    # dlopen caches paths after close. Give each image a fresh /proc/self/fd name.
    global _next_library_fd
    with os.fdopen(os.memfd_create(label, os.MFD_CLOEXEC), "wb") as image:
        image.write(so_bytes)
        image.flush()
        with _library_fd_lock:
            fd = fcntl.fcntl(image.fileno(), fcntl.F_DUPFD_CLOEXEC, _next_library_fd)
            _next_library_fd = fd + 1
        try:
            return ct.CDLL(f"/proc/self/fd/{fd}")
        finally:
            os.close(fd)


@lru_cache(maxsize=1)
def _build(nvcc, flags, version):
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix="selkie_cuda_", dir=str(ram_cache_root("nvcc_probe"))) as tmp:
        os.chmod(tmp, 0o700)
        source, library = Path(tmp, "probe.cu"), Path(tmp, "probe" + cuda_libs.dll_suffix())
        source.write_text(cuda_libs.shared_source(probe_cuda_source()), encoding="utf-8")
        result = subprocess.run([nvcc, *flags, str(source), "-o", str(library)],
                                cwd=tmp, env=ram_cuda_env(tmp), capture_output=True, text=True, timeout=180)
        if result.returncode:
            raise RuntimeError("CUDA probe compilation failed\n" + (result.stdout + result.stderr)[-8000:])
        image = library.read_bytes()
    lib = load_ram_cdll(image)
    lib.selkie_cuda_device_info.argtypes = [ct.POINTER(_Device), ct.c_char_p, ct.c_size_t]
    lib.selkie_cuda_probe_run.argtypes = [ct.POINTER(_Trial), ct.c_int, ct.c_char_p, ct.c_size_t]
    lib.selkie_cuda_device_info.restype = lib.selkie_cuda_probe_run.restype = ct.c_int
    return lib, version.strip().splitlines()[-1], perf_counter() - start


def _tiles(arch, toolkit_version: tuple[int, int] | None = None):
    caps = arch_capabilities(arch, toolkit_version)
    for dtype in ("s8", "bf16", "fp16", "fp8_e4m3"):
        if dtype == "bf16" and not caps["bf16"]:
            continue
        if dtype == "fp8_e4m3" and not caps["fp8_mma"]:
            continue
        for m, k in ((16, 256), (32, 128)):
            bits = 8 if dtype in ("s8", "fp8_e4m3") else 16
            for mode in ("resident", "reload"):
                # Distinguish formats sharing storage width in raw measurements.
                variant = mode if dtype in ("s8", "bf16") else f"{dtype}_{mode}"
                yield (m, 64, k, bits), variant, f"{dtype}_{m}x64x{k}", mode


def _domains(sm_count):
    return tuple(dict.fromkeys((1, 16, sm_count)))


def _plan_cuda_probe(sm_count: int, arch: str, l2_bytes: int = 40 << 20,
                     toolkit_version: tuple[int, int] | None = None):
    """Two warm-ups and seven matched blocks, alternating paired order."""
    if (type(sm_count) is not int or sm_count <= 0 or type(l2_bytes) is not int
            or l2_bytes <= 0 or arch not in _ARCHES):
        raise ValueError("invalid CUDA device geometry")
    trials, recipes = [], []

    def series(kind, shape, specs):
        indices = [[] for _ in specs]
        for block in range(-2, _BLOCKS):
            order = range(len(specs))
            for i in (reversed(order) if block % 2 else order):
                _, name, groups, threads, x, y, z, *_ = specs[i]
                if block >= 0:
                    indices[i].append(len(trials))
                trials.append(_Trial(name.encode(), groups, threads, x, y, block % 2 if z is None else z))
        for spec, idx in zip(specs, indices, strict=True):
            variant, _, _, _, _, passes, _, read, write, ops, launches = spec
            fields = (kind, shape, variant, _BLOCKS, launches, 1 if kind == "ltw" else passes,
                      read, write, ops)
            recipes.append((fields, idx))

    size = max(256*_MIB, math.ceil(4*l2_bytes/4096)*4096)
    groups = 4*sm_count
    series("dram", (size,), [
        ("read", "stream_read", groups, 256, size//16, 1, None, size, 0, 0, 1),
        ("write", "store4", size//4096, 256, size//16, 1, None, 0, size, 0, 1),
        ("copy", "copy4", size//4096, 256, size//16, 1, None, size, size, 0, 1),
    ])
    for kind, kernel, sweep, grid in (("slc", "stream_l2", _FOOTPRINTS, groups),
                                      ("coherent", "coherent_read", (1, 2, 4), 1)):
        for mb in sweep:
            low = max(4, math.ceil(128/mb)) if kind == "slc" else 4
            size = mb*_MIB
            series(kind, (size,), [
                (label, kernel, grid, 256, size//16, p+1, None, size*(p+1), 0, 0, 1)
                for label, p in (("short", low), ("long", 2*low))
            ])
    ctas = 32*sm_count
    series("alu", (128, 4), [
        (label, "alu_fma4", ctas, 128, 0, p, 0, ctas*128*24, ctas*128*16, ctas*128*4*2*p, 1)
        for label, p in (("short", 512), ("long", 1024))
    ])
    for shape, variant, tag, mode in _tiles(arch, toolkit_version):
        m, n, k, bits = shape
        # One staged tile per CTA. On reload each of the eight warps
        # requests A and its own 8-column stripe of B from device memory.
        tile_bytes = ((m if mode == "resident" else 8*m)+n)*k*bits//8
        series("matrix", shape, [
            (variant, tag+"_"+mode, groups, 256, m, p, k,
             groups*tile_bytes*(1 if mode == "resident" else p),
             groups*m*n*4, groups*2*m*n*k*p, 1) for p in (128, 256)
        ])
    for kind, tag in (("dispatch", "independent"), ("graph", "replay"), ("event", "fork_join")):
        series(kind, (32,), [(tag, tag, n, 32, 1, 1, 0, n*4, n*4, 0, n) for n in (16, 64)])
    wide = 16*sm_count
    series("dispatch", (wide*256, 256), [
        (tag, tag, n, 256, wide, 1, 0, n*wide*256*4, n*wide*256*4, 0, n)
        for tag in ("independent_wide", "raw_wide") for n in (16, 64)
    ])
    for f in _FANINS:
        for d in _domains(sm_count):
            reducers = min(groups, math.ceil(f/16)*d)
            series("ltw", (f, d, 4096), [
                (arm, "ltw"+arm, f*d, 256, f, d, reducers, 4096*f*d if arm in "QXJ" else 0,
                 4096*d*(f + int(arm in "QXJ")) + 16*d*int(arm in "AJ"), 0, 2 if arm in "QX" else 1)
                for arm in "QXCAJ"
            ])
    return (_Trial*len(trials))(*trials), recipes


def _measurements(trials, recipes):
    for fields, indices in recipes:
        samples = [trials[i] for i in indices]
        checksums = {t.checksum for t in samples}
        if len(checksums) != 1 or not all(checksums):
            raise RuntimeError(f"inconsistent CUDA checksum for {fields[:3]}")
        yield ProbeMeasurement(*fields, tuple(t.gpu for t in samples), tuple(t.wall for t in samples),
                               checksums.pop(), True, False)


def _differences(short, long):
    return [b-a for a, b in zip(short.gpu_ns, long.gpu_ns, strict=True)]


def _rate(short, long):
    work = (long.ops-short.ops)/1000 if long.ops else long.read_bytes-short.read_bytes
    times = sorted(_differences(short, long))
    if work <= 0 or median(times) <= 0:
        raise ValueError(f"unresolved CUDA rate for {short.kind} {short.shape}")
    return work/median(times), (work/times[-2], work/times[1] if times[1] > 0 else math.inf)


def _profile_from_cuda_measurements(key: DeviceKey, limits: tuple[int, int, int], ram_bytes: int,
                                    rows, *, arch: str,
                                    toolkit_version: tuple[int, int] | None = None) -> TargetProfile:
    """Replay raw paired GPU timings without invoking CUDA or consulting nominal rates."""
    rows = tuple(rows)
    if arch != key.arch or arch not in _ARCHES:
        raise ValueError("CUDA architecture mismatch")
    if any(not r.valid or r.checksum <= 0 or r.blocks != _BLOCKS for r in rows):
        raise ValueError("invalid CUDA timing blocks or checksum")

    def select(kind, shape=None, variant=None):
        return sorted((r for r in rows if r.kind == kind and (shape is None or r.shape == shape)
                       and (variant is None or r.variant == variant)), key=lambda r: (r.passes, r.dispatches))

    def rate(kind, shape=None, variant=None):
        pair = select(kind, shape, variant)
        if len(pair) != 2 or pair[0].passes >= pair[1].passes or any(r.dispatches != 1 for r in pair):
            raise ValueError(f"missing CUDA slope pair for {kind} {shape} {variant}")
        if kind in ("slc", "coherent") and any(r.read_bytes != r.passes*shape[0] for r in pair):
            raise ValueError(f"invalid CUDA stream byte count for {shape}")
        if kind in ("matrix", "alu") and any(not r.ops for r in pair):
            raise ValueError(f"missing CUDA operation count for {kind}")
        return _rate(*pair)

    sweep, bands = [], []
    for mb in _FOOTPRINTS:
        size = mb*_MIB
        throughput, band = rate("slc", (size,))
        sweep.append((size, throughput))
        bands.append(band)
    knee = detect_cache_knee(sweep, bands) if all(math.isfinite(b[1]) for b in bands) else None
    matrix = tuple((tag+("_reload" if mode == "reload" else ""), rate("matrix", shape, variant)[0])
                   for shape, variant, tag, mode in _tiles(arch, toolkit_version))

    def slope(kind, variant):
        pair = select(kind, variant=variant)
        if [r.dispatches for r in pair] != [16, 64] or pair[0].shape != pair[1].shape:
            raise ValueError(f"missing CUDA dispatch pair for {variant}")
        return [ns/48000 for ns in _differences(*pair)]

    narrow = slope("dispatch", "independent")
    issue = median(narrow)
    raw = slope("dispatch", "raw_wide")
    independent = slope("dispatch", "independent_wide")
    if [(r.shape, r.read_bytes, r.write_bytes) for r in select("dispatch", variant="raw_wide")] != [
            (r.shape, r.read_bytes, r.write_bytes) for r in select("dispatch", variant="independent_wide")]:
        raise ValueError("mismatched wide dispatch pairs")
    drain = median(a-b for a, b in zip(raw, independent, strict=True))
    graph = median(slope("graph", "replay"))
    event = median(a-b for a, b in zip(slope("event", "fork_join"), narrow, strict=True))
    if min(issue, drain, graph, event) <= 0:
        raise ValueError("unresolved CUDA dispatch, drain, graph or event slope")
    joins = []
    for f in _FANINS:
        for d in _domains(key.cores):
            arms = select("ltw", (f, d, 4096))
            if sorted(r.variant for r in arms) != sorted("QXCAJ"):
                raise ValueError("missing CUDA join arm")
            if len({r.checksum for r in arms}) != 1:
                raise ValueError("inconsistent CUDA join checksums")
            reducers = min(4*key.cores, math.ceil(f/16)*d)
            blocks = [join_delta("striped", f, d, 4096, reducers, H0=issue+drain,
                                 **{r.variant: r.gpu_ns[i]/1000 for r in arms}) for i in range(_BLOCKS)]
            joins.append(sorted(blocks, key=lambda j: j.delta_us)[_BLOCKS//2])

    def dram(variant):
        row, = select("dram", variant=variant)
        return (row.read_bytes + row.write_bytes)/median(row.gpu_ns)

    coherent = median(rate("coherent", (mb*_MIB,))[0] for mb in (1, 2, 4))
    if len({r.checksum for r in select("dram")}) != 1:
        raise ValueError("inconsistent CUDA stream checksums")
    return TargetProfile(
        key, 32, *limits, 64, ram_bytes,
        arch in ("sm90", "sm100", "sm103") and toolkit_version is not None and toolkit_version >= (12, 3),
        dram("read"), dram("write"), dram("copy"), knee, cache_plateau_gbs(sweep, knee),
        tuple(sweep), rate("alu")[0], matrix, coherent, issue, drain, 0., None,
        graph, event, (), tuple(joins), measurement_basis="probed_realized")


def _call(fn, *args):
    error = ct.create_string_buffer(8192)
    if fn(*args, error, len(error)):
        raise RuntimeError("CUDA probe failed: " + error.value.decode(errors="replace"))


def _check_toolkit(arch, version):
    if arch == "sm100" and (version is None or version < (12, 8)):
        raise RuntimeError("SM100 (Blackwell) native compilation requires CUDA 12.8 or later")
    if version is None:
        raise RuntimeError("CUDA probe requires a valid release from nvcc --version")
    if arch == "sm103" and version < (12, 9):
        raise RuntimeError("SM103 (Blackwell Ultra) native compilation requires CUDA 12.9 or later")
    if arch == "sm89" and version < (11, 8):
        raise RuntimeError("SM89 (Ada) native compilation requires CUDA 11.8 or later")
    if arch == "sm90" and version < (12, 0):
        raise RuntimeError("SM90 (Hopper) native compilation requires CUDA 12.0 or later")


class NvccProbeDriver:
    """Calibrate the first visible GPU. Never substitute synthetic data."""

    compile_s = 0.
    probe_elapsed_s = 0.

    def device_key(self) -> DeviceKey:
        self.compile_s = self.probe_elapsed_s = 0.
        compiler = nvcc_path()
        if not compiler:
            raise RuntimeError("CUDA probe requires nvcc and a live NVIDIA GPU")
        arch = _device_arch()
        return self._nvcc_device_key(*_checked_toolchain(compiler, arch), _build, _call)

    def _nvcc_device_key(self, compiler, arch, toolkit, output, build, call):
        self._toolkit_version = toolkit
        flags = ("-std=c++17", "-O3", *cuda_libs.shared_flags(), *cuda_libs.nvcc_arch_flags(arch, shared=True))
        try:
            self._lib, version, self.compile_s = build(compiler, flags, output)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"cannot build or load CUDA probe: {exc}") from exc
        self._info = info = _Device()
        call(self._lib.selkie_cuda_device_info, ct.byref(info))
        if arch != f"sm{info.sm}" or info.warp != 32:
            raise RuntimeError("CUDA runtime and driver device mismatch")
        return DeviceKey("cuda_cute", str(UUID(bytes=bytes(info.uuid))), info.name.decode(), arch,
                         info.cores, 1, info.pci.decode(), platform.platform(), f"CUDA-{info.driver}",
                         f"cudart-{info.runtime}", f"CUDA-{info.sdk}", version, flags, 1, 1)

    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]:
        self.compile_s = self.probe_elapsed_s = 0.
        return self._probe_nvcc(self.device_key(), _plan_cuda_probe, _call, _measurements,
                                _profile_from_cuda_measurements)

    def _probe_nvcc(self, key, plan, call, measurements, make_profile):
        start = perf_counter()
        trials, recipes = plan(key.cores, key.arch, self._info.l2, self._toolkit_version)
        call(self._lib.selkie_cuda_probe_run, trials, len(trials))
        rows = tuple(measurements(trials, recipes))
        limits = self._info.threads, self._info.shared, 255
        profile = make_profile(key, limits, self._info.ram, rows, arch=key.arch,
                               toolkit_version=self._toolkit_version)
        self.probe_elapsed_s = perf_counter() - start
        return profile, rows
