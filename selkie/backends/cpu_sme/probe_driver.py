"""Live, synchronous CPU measurements. No model inputs or cached episode data.

The shared TargetProfile has GPU-shaped fields. One CPU worker is a scalar
scheduling unit, with one address space and no exposed register allocator.
issue_us and serial_drain_us are the narrow and wide pool barrier medians.
alu_f32_tops uses the measured FP32 matrix path. bw_coh_1tg_gbs counts packed
Q4 weight bytes gathered by one pool. No graph, encoder or cache is inferred.
Both timing vectors hold synchronous CPU completion times, as there is no
separate device clock. A barrier sample is the native median in nanoseconds.
"""
from contextlib import contextmanager
import ctypes as ct
from math import prod
from pathlib import Path
import os
import platform
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np

from selkie.target import DeviceKey, ProbeMeasurement, TargetProfile
from selkie.counters import timing_quality
from .build_ext import _matrix as build_matrix, _sysctlbyname
from .cpu58_ops import pack_q4_nk
from .runner import CpuSmeRunner


def _cpu_brand():
    if sys.platform == "win32":
        try:
            import winreg
            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                brand = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
                if brand:
                    return brand
        except (ImportError, OSError):
            pass
    elif platform.system() == "Darwin":
        buf = ct.create_string_buffer(256)
        size = ct.c_size_t(len(buf))
        rc = _sysctlbyname(b"machdep.cpu.brand_string", buf, ct.byref(size), None, 0)
        if rc == 0 and buf.value:
            return buf.value.decode()
    return platform.processor() or platform.machine()


def physical_memory():
    if sys.platform != "win32":
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")

    class MemoryStatus(ct.Structure):
        _fields_ = [("length", ct.c_uint32), ("load", ct.c_uint32), ("total", ct.c_uint64),
                    ("remaining", ct.c_uint64 * 6)]

    status = MemoryStatus(length=ct.sizeof(MemoryStatus))
    query = ct.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = [ct.POINTER(MemoryStatus)]
    query.restype = ct.c_int
    if not query(ct.byref(status)):
        raise ct.WinError(ct.get_last_error())
    return status.total


def _windows_caches():
    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX has a variable-length tail.
    # Only the fixed prefix of CACHE_RELATIONSHIP is needed.
    class Cache(ct.Structure):
        _fields_ = [("relation", ct.c_uint32), ("size", ct.c_uint32), ("level", ct.c_uint8),
                    ("ways", ct.c_uint8), ("line", ct.c_uint16), ("capacity", ct.c_uint32),
                    ("kind", ct.c_uint32)]

    query = ct.WinDLL("kernel32", use_last_error=True).GetLogicalProcessorInformationEx
    query.argtypes = [ct.c_int, ct.c_void_p, ct.POINTER(ct.c_uint32)]
    query.restype = ct.c_int
    length = ct.c_uint32()
    query(2, None, ct.byref(length))  # RelationCache
    if not length.value:
        return {}
    buf = ct.create_string_buffer(length.value)
    if not query(2, buf, ct.byref(length)):
        return {}
    sizes = {}
    offset = 0
    while offset + ct.sizeof(Cache) <= length.value:
        entry = Cache.from_buffer(buf, offset)
        if not ct.sizeof(Cache) <= entry.size <= length.value - offset:
            return {}
        if entry.relation == 2 and entry.kind in (0, 2) and entry.capacity:  # unified or data
            sizes.setdefault(entry.level, entry.capacity)
        offset += entry.size
    return sizes


def _buffer(session, shape, dtype, fill):
    value = session.allocate(prod(shape) * np.dtype(dtype).itemsize).view(dtype).reshape(shape)
    value.fill(fill)
    return value


def _measure(rows, kind, shape, variant, call, *, read=0, write=0, ops=0, blocks=3):
    call()  # warm the exact kernel, working set and worker tier
    times = []
    for _ in range(blocks):
        start = perf_counter_ns()
        out = call()
        times.append(perf_counter_ns() - start)
    checksum = int(out.sum(dtype=np.float64)) if isinstance(out, np.ndarray) else int(out)
    rows.append(ProbeMeasurement(kind, shape, variant, len(times), 1, 1, read, write,
                                 ops, tuple(times), tuple(times), checksum, True, False))
    return median(times), out


def _dram(runner, session, rows):
    size = 192 << 20
    src = _buffer(session, (size,), np.uint8, 37)
    dst = _buffer(session, (size,), np.uint8, 0)
    rates = []
    for mode, read, write in (("read", size, 0), ("write", 0, size), ("copy", size, size)):
        ns, checksum = _measure(rows, "dram", (size,), mode,
                                lambda: runner.memory_sweep(src, dst, mode), read=read, write=write)
        if mode == "read":
            if checksum != 37 * size:
                raise RuntimeError("CPU read probe checksum failed")
        elif (int(dst.min()), int(dst.max())) != ((1, 1) if mode == "write" else (37, 37)):
            raise RuntimeError(f"CPU {mode} probe verification failed")
        rates.append((read + write) / ns)
    return rates


def _matrix(runner, session, rows, native):
    side = 512 if native else 128
    shape = (side, side)
    rates = []
    for kind, tag, width in (("bf16", "bf16", 2), ("int8", "s8", 1), ("fp32", "fp32", 4)):
        dtype = np.int8 if kind == "int8" else np.float32
        a = _buffer(session, shape, dtype, 1)
        b = _buffer(session, shape, dtype, -2)
        run = runner.prepare_gemm(a, b, kind=kind)
        ops = 2 * side**3
        ns, result = _measure(rows, "matrix", (side, side, side), tag, run,
                              read=2 * side**2 * width, write=4 * side**2, ops=ops, blocks=11)
        if result.shape != shape or not np.allclose(result, -2 * side, rtol=0, atol=1e-4):
            raise RuntimeError(f"CPU {kind} probe verification failed")
        rates.append((tag, ops / (1000 * ns)))
    return tuple(rates)


def _gather(runner, session, rows, *, small=False):
    # Four disjoint selections over 204 MiB. Each timed call reads new
    # expert rows instead of replaying a small, cache-resident weight matrix.
    e, n, k = (16, 128, 256) if small else (16, 6144, 4096)
    x = _buffer(session, (1, k), np.float32, 1)
    selections = _buffer(session, (4, 1, 4), np.int32, 0)
    selections[:] = np.arange(e, dtype=np.int32).reshape(4, 1, 4).T
    ids = selections[-1]
    words = _buffer(session, (e, n, k // 8), np.uint32, 0)
    scales = _buffer(session, (e, n, k // 64), np.float16, 1 / 64)
    for i in range(e):
        words[i].fill(i * 0x11111111)
    read = (words.nbytes + scales.nbytes) * ids.size // e
    routes = iter(selections)
    ns, out = _measure(rows, "moe_gather", (1, ids.size, n, k), "q4_g64",
                       lambda: runner.moe_gemv_q4_g64(x, next(routes), words, scales),
                       read=read, write=4 * ids.size * n, ops=2 * ids.size * n * k)
    if out.shape != (*ids.shape, n) or not np.allclose(
            out, ids[..., None] * (k / 64), rtol=0, atol=1e-4):
        raise RuntimeError("CPU Q4 expert gather verification failed")
    return read / ns


class CpuSmeProbeDriver:
    """Probe the live extension, identifying portable and streaming runs separately."""

    def __init__(self, workers=None):
        self.runner = CpuSmeRunner(workers=workers, fast_only=False)
        self.receipt = None
        info = self.runner.device_info()
        self.profile58, self.probe58 = info.get("profile58", {}), info.get("probe58", {})
        arch = detect_isa(info)
        self.native = arch == "sme2"
        self.fast = info.get("fast_tier_workers", 1)
        self.wide = info.get("wide_tier_workers", 1)
        info.setdefault("ncpu", os.cpu_count() or 1)
        info.setdefault("svl_bytes", 0)
        sku = _cpu_brand()
        compiler = "xcrun clang++" if platform.system() == "Darwin" else "c++"
        if sys.platform == "win32":
            compiler = Path(build_matrix()[0][0]).name if self.runner.ext is not None else "numpy"
        self._key = DeviceKey(
            backend="cpu_sme", device_uuid=f"{sku}-{platform.machine()}-{info['ncpu']}",
            sku=sku, arch=arch, cores=info["ncpu"], dies=1,
            partition=f"workers={self.runner.workers},tiers={self.fast}/{self.wide}",
            os_build=platform.release(), driver=platform.system(), runtime=platform.python_version(),
            sdk=platform.python_implementation(), compiler=compiler,
            flags=(arch, f"svl_bytes={info['svl_bytes']}"), abi=1, probe_rev=1)

    def device_key(self) -> DeviceKey:
        return self._key

    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]:
        self.receipt = None
        rows = []
        runner = self.runner
        with runner.open_episode() as session:
            read, write, copy = _dram(runner, session, rows)
            rates = _matrix(runner, session, rows, self.native)
            gather = _gather(runner, session, rows, small=runner.ext is None)
            barriers = []
            for wide, count in ((False, self.fast), (True, self.wide)):
                times = tuple(round(runner.barrier_us(repeats=100, wide=wide) * 1000) for _ in range(3))
                rows.append(ProbeMeasurement("barrier", (count,), "wide" if wide else "fast",
                                             len(times), 1, 1, 0, 0, 0, times, times, 0, True, False))
                barriers.append(median(times) / 1000)
        self.receipt = session.receipt
        if self.receipt.verify_zero_status != 0 or not self.receipt.verified_zero:
            raise RuntimeError("CPU probe episode failed zero verification")
        ram = physical_memory()
        profile = TargetProfile(
            key=self._key, warp_size=1, max_threads=self.wide, shared_bytes=ram,
            max_vgprs=1, max_bindings=6, ram_bytes=ram, has_pdl=False, has_graph=False,
            dram_read_gbs=read, dram_write_gbs=write, dram_rw_gbs=copy,
            cache_bytes=None, cache_gbs=None, cache_sweep=(), alu_f32_tops=dict(rates)["fp32"],
            matrix_tops=rates, bw_coh_1tg_gbs=gather, issue_us=barriers[0],
            serial_drain_us=barriers[1], scope_us=0., enc_switch_us=None, graph_us=0.,
            event_us=0., residency=(), joins=())
        return profile, tuple(rows)


def detect_isa(info, last=None):
    """Decode usable CPU58 flags, narrowing to the actual kernel when known."""
    p = info.get("profile58", {})
    mask = p.get("usable", 0)
    kernel = last.get("kernel") if last is not None else None
    if last is not None and kernel not in (2, 3, 4, 5, 6, 7):
        return "portable"
    if kernel not in (2, 7):
        if info.get("has_sme2") and info.get("svl_bytes") == 64:
            return "sme2"
        if (p.get("tile") == 2 and p.get("amx_tile_cfg_supported")
                and mask & (1 << 23) and mask & (3 << 24)):
            return "amx"
    if mask & (1 << 18):
        return "avx512"
    if mask & (1 << 16):
        return "avx2"
    if info.get("has_neon") or mask & 1:
        return "neon"
    return "portable"


def cache_geometry():
    """Only report levels exposed by the OS. Sizes are per sharing domain."""
    sizes = {}
    if sys.platform == "win32":
        return _windows_caches()
    if platform.system() == "Darwin":
        for level, name in enumerate(("l1dcachesize", "l2cachesize", "l3cachesize"), 1):
            for prefix in ("hw.perflevel0.", "hw."):
                value = ct.c_uint64()
                length = ct.c_size_t(8)
                if not _sysctlbyname((prefix + name).encode(), ct.byref(value),
                                     ct.byref(length), None, 0) and value.value:
                    sizes[level] = value.value
                    break
    else:
        for path in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
            try:
                if (path / "type").read_text().strip() == "Instruction":
                    continue
                size = (path / "size").read_text().strip().upper()
                level = int((path / "level").read_text())
                sizes[level] = int(size.rstrip("KM")) * {"K": 1024, "M": 1 << 20}.get(size[-1:], 1)
            except (OSError, ValueError):
                continue
    return sizes


def cache_level(size, geometry):
    for level, capacity in sorted(geometry.items()):
        if size <= capacity:
            return f"L{level}" if level == 1 or level - 1 in geometry else "unknown"
    return "DRAM" if geometry and size >= 2 * max(geometry.values()) else "unknown"


def cpu_limit():
    if sys.platform == "win32":
        return os.cpu_count() or 1
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return count


def memory_limit(ram):
    if sys.platform == "win32":
        return ram
    try:
        return min(ram, int(Path("/sys/fs/cgroup/memory.max").read_text()))
    except (OSError, ValueError):
        return ram


def worker_tiers(info, limit):
    fast, wide = info.get("fast_tier_workers", 1), info.get("wide_tier_workers", 1)
    cap = max(1, min(limit, cpu_limit(), wide, info.get("profile58", {}).get("allowed", wide)))
    return sorted({min(cap, n) for n in (1, 2, 4, 8, fast, wide, cap) if n > 0})


@contextmanager
def verified_episode(runner):
    session = None
    try:
        with runner.open_episode() as session:
            yield session
    finally:
        if session is not None:
            receipt = session.receipt
            if not receipt or not receipt.verified_zero or receipt.verify_zero_status or runner.quarantined:
                raise RuntimeError("CPU calibration wipe failed")


def _bench(fn, check, repeats=5):
    fn()
    raw = []
    for _ in range(repeats):
        check()
        start = perf_counter_ns()
        result = fn()
        raw.append((perf_counter_ns() - start) / 1000)
    return result, dict(median_us=median(raw), repeats=len(raw), **timing_quality(raw))


def _sweep(runner, session, geometry, sizes, check):
    src = _buffer(session, (max(sizes),), np.uint8, 37)
    dst = _buffer(session, src.shape, np.uint8, 0)
    points = []
    for size in sizes:
        count = max(1, (1 << 20) // size)
        a, b = src[:size], dst[:size]
        for mode in ("read", "write", "copy"):
            checksum, stats = _bench(lambda: runner.memory_sweep(a, b, mode, repeats=count), check)
            expected = 1 if mode == "write" else 37
            if mode == "read":
                valid = checksum == 37 * size * count
            else:
                valid = b.min() == expected and b.max() == expected
            if not valid:
                raise RuntimeError("CPU sweep parity failed")
            read = 0 if mode == "write" else size
            write = 0 if mode == "read" else size
            points.append(dict(size_bytes=size, working_set_bytes=read + write,
                               level=cache_level(read + write, geometry), mode=mode,
                               read_bytes=read, write_bytes=write, batch=count,
                               gbs=(read + write) * count / (1000 * stats["median_us"]),
                               implementation=runner.probe_implementation, **stats))
    return points


def _pack_rates(runner, session, check):
    rates = {}
    for kind, dtype in (("bf16", np.float32), ("fp32", np.float32), ("int8", np.int8), ("q4", np.uint8)):
        w = _buffer(session, (256, 256), dtype, 1)
        allocated = []
        raw_fn = (lambda: pack_q4_nk(w)) if kind == "q4" else (lambda: runner.pack_b(w, kind))

        def tracked():
            arr = raw_fn()
            allocated.append(arr)
            return arr

        try:
            out, stats = _bench(tracked, check)
            if not np.all(out == {"q4": 17, "bf16": 0x3f80}.get(kind, 1)):
                raise RuntimeError("CPU weight pack parity failed")
            rates[kind] = stats["median_us"] / out.nbytes
        finally:
            for arr in allocated:
                arr.fill(0)
                if arr.any():
                    raise RuntimeError("CPU pack buffer wipe failed")
    return rates


def _matrix_points(runner, session, check, full):
    points = []
    shapes = [(1, 1024, 1024), (8, 1024, 1024), (256, 256, 256)]
    if full:
        shapes += [(1, 1024, 4096), (4, 1024, 1024), (16, 1024, 1024),
                   (32, 1024, 1024), (512, 512, 512)]
    for m, n, k in shapes:
        check()
        for kind in ("bf16", "int8", "fp32"):
            dtype = np.int8 if kind == "int8" else np.float32
            a = _buffer(session, (m, k), dtype, 1)
            b = _buffer(session, (k, n), dtype, -2)
            if runner.ext is None:
                # Single-threaded contraction, exact for these BF16-representable values.
                out = _buffer(session, (m, n), np.int32 if kind == "int8" else np.float32, 0)
                def run():
                    return np.einsum("ik,kj->ij", a, b, out=out, dtype=out.dtype, optimize=False)
                variants = [("numpy", run)]
            else:
                variants = [("prepared", runner.prepare_gemm(a, b, kind)),
                            ("inclusive", lambda: runner._gemm(a, b, kind))]
                if m <= 32 and kind != "fp32" and runner.workers == 1:
                    variants.append(("micro58", lambda: runner.micro58("gemm", a, b, kind=kind)))
            for name, fn in variants:
                result, stats = _bench(fn, check, repeats=5)
                if not np.all(result == -2 * k):
                    raise RuntimeError("CPU matrix parity failed")
                info = runner.device_info()
                last = info.get("last58", {})
                points.append(dict(m=m, n=n, k=k, kind=kind, variant=name,
                                   isa=detect_isa(info, last), kernel=last.get("kernel"),
                                   workers=last.get("workers", 1),
                                   tops=2*m*n*k / (1e6 * stats["median_us"]), **stats))
    return points


def micro_roof(runner, factory, limit, ram, check):
    info, geometry = runner.device_info(), cache_geometry()
    tiers = worker_tiers(info, limit)
    sizes = [16 << 10, 256 << 10, 8 << 20, 128 << 20]
    span = max(geometry.values(), default=0) * 2 + (8 << 20)
    if max(geometry.values(), default=0) > 64 << 20 and span <= ram // 8:
        sizes.append(span)
    curves = []
    for w in tiers:
        check()
        fast = w <= info.get("fast_tier_workers", 1)
        tier = factory(workers=w, fast_only=fast) if runner.ext is not None else runner
        full = w == tiers[-1]
        with verified_episode(tier) as session:
            dispatch = tier.barrier_us(wide=not fast)
            points = _sweep(tier, session, geometry, sizes, check)
            packing = _pack_rates(tier, session, check)
            gather = _gather(tier, session, [], small=True)
        with verified_episode(tier) as session:
            matrix = _matrix_points(tier, session, check, full)
        curves.append(dict(workers=w, fast_only=fast, dispatch_us=dispatch,
                           implementation=tier.probe_implementation, working_sets=points,
                           matrix=matrix, pack_us_per_byte=packing, q4_gbs=gather))
    return dict(isa=detect_isa(info), worker_scaling=curves, wipe_ok=True,
                cache_bytes={f"L{i}": size for i, size in geometry.items()})
