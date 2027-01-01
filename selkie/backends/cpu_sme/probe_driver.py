"""Live, synchronous CPU measurements. No model inputs or cached episode data.

The shared TargetProfile has GPU-shaped fields. One CPU worker is a scalar
scheduling unit, with one address space and no exposed register allocator.
issue_us and serial_drain_us are the narrow and wide pool barrier medians.
alu_f32_tops uses the measured FP32 matrix path. bw_coh_1tg_gbs counts packed
Q4 weight bytes gathered by one pool. No graph, encoder or cache is inferred.
Both timing vectors hold synchronous CPU completion times, as there is no
separate device clock. A barrier sample is the native median in nanoseconds.
"""
from math import prod
import os
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np

from selkie.target import DeviceKey, ProbeMeasurement, TargetProfile
from .build_ext import device_info, sme2_available
from .runner import CpuSmeRunner


def _cpu_brand():
    if platform.system() == "Darwin":
        import ctypes

        buf = ctypes.create_string_buffer(256)
        size = ctypes.c_size_t(len(buf))
        rc = ctypes.CDLL(None).sysctlbyname(b"machdep.cpu.brand_string", buf,
                                           ctypes.byref(size), None, 0)
        if rc == 0 and buf.value:
            return buf.value.decode()
    return platform.processor() or platform.machine()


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


def _gather(runner, session, rows):
    # Four disjoint selections over 204 MiB. Each timed call reads new
    # expert rows instead of replaying a small, cache-resident weight matrix.
    e, n, k = 16, 6144, 4096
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
        info = device_info()
        self.profile58, self.probe58 = info["profile58"], info["probe58"]
        self.native = sme2_available()
        self.fast, self.wide = info["fast_tier_workers"], info["wide_tier_workers"]
        arch = "sme2" if self.native else "neon" if info["has_neon"] else "portable"
        if self.profile58["arch"] == 2 and self.profile58["usable"]:
            arch = "amx" if self.profile58["tile"] == 2 else "x86_64"
        sku = _cpu_brand()
        self._key = DeviceKey(
            backend="cpu_sme", device_uuid=f"{sku}-{platform.machine()}-{info['ncpu']}",
            sku=sku, arch=arch, cores=info["ncpu"], dies=1,
            partition=f"workers={self.runner.workers},tiers={self.fast}/{self.wide}",
            os_build=platform.release(), driver=platform.system(), runtime=platform.python_version(),
            sdk=platform.python_implementation(), compiler="xcrun clang++" if platform.system() == "Darwin" else "c++",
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
            gather = _gather(runner, session, rows)
            barriers = []
            for wide, count in ((False, self.fast), (True, self.wide)):
                times = tuple(round(runner.barrier_us(repeats=100, wide=wide) * 1000) for _ in range(3))
                rows.append(ProbeMeasurement("barrier", (count,), "wide" if wide else "fast",
                                             len(times), 1, 1, 0, 0, 0, times, times, 0, True, False))
                barriers.append(median(times) / 1000)
        self.receipt = session.receipt
        if self.receipt.verify_zero_status != 0 or not self.receipt.verified_zero:
            raise RuntimeError("CPU probe episode failed zero verification")
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        profile = TargetProfile(
            key=self._key, warp_size=1, max_threads=self.wide, shared_bytes=ram,
            max_vgprs=1, max_bindings=6, ram_bytes=ram, has_pdl=False, has_graph=False,
            dram_read_gbs=read, dram_write_gbs=write, dram_rw_gbs=copy,
            cache_bytes=None, cache_gbs=None, cache_sweep=(), alu_f32_tops=dict(rates)["fp32"],
            matrix_tops=rates, bw_coh_1tg_gbs=gather, issue_us=barriers[0],
            serial_drain_us=barriers[1], scope_us=0., enc_switch_us=None, graph_us=0.,
            event_us=0., residency=(), joins=())
        return profile, tuple(rows)
