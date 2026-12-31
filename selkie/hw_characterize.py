"""Bounded, synchronous measurements in physical units."""
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
import math
from statistics import median
from time import perf_counter_ns

import numpy as np

from .hw_detect import HardwareProbeResult


@dataclass(frozen=True, slots=True)
class CharacterizationResult:
    backend: str
    observations: dict[str, float]
    obs_sigma_log: float
    elapsed_s: float
    metadata: dict
    checksum: float

    def to_dict(self):
        return asdict(self)


def _cpu(probe, *, budget_s):
    """Measure useful bytes per ns, counting both sides of each copy.

    Arrays are touched before timing. Cache bandwidth is a working-set proxy,
    and the FP32 GEMM rate is kept separate from accelerator tensor rates.
    """
    start = perf_counter_ns()
    deadline = start + int(budget_s * 1e9)
    src = np.full((64 << 20) // 4, 1.25, dtype=np.float32)
    dst = np.full_like(src, 2.)
    small = src[:(256 << 10) // 4]
    hot = dst[:small.size]
    tile = src[:96**2].reshape(96, 96)
    out = np.empty_like(tile)
    tiny = np.ones(1, dtype=np.float32)
    checksum = 0.

    def measure(op, repeats=1):
        nonlocal checksum
        timings = []
        for _ in range(5):
            if perf_counter_ns() >= deadline:
                if timings:
                    break
                raise TimeoutError("CPU characterization budget exhausted")
            before = perf_counter_ns()
            for _ in range(repeats):
                value = op()
            timings.append(max(1, perf_counter_ns() - before) / repeats)
            checksum += float(value)
        return median(timings)

    def write():
        dst.fill(2.5)
        return dst[-1]

    def copy():
        np.copyto(dst, src)
        return dst[-1]

    def hot_copy():
        np.copyto(hot, small)
        return hot[-1]

    def issue():
        np.add(tiny, 1., out=tiny)
        return tiny[0]

    def gemm():
        np.matmul(tile, tile, out=out)
        return out[-1, -1]

    gemm()  # Warm up the math library.
    observations = {
        "dram_read_gbs": src.nbytes / measure(src.sum),
        "dram_write_gbs": dst.nbytes / measure(write),
        "dram_rw_gbs": 2 * src.nbytes / measure(copy),
        "l2_gbs": 2 * small.nbytes / measure(hot_copy, 32),
        "issue_us": measure(issue, 512) / 1000,
    }
    fp32 = 2 * tile.shape[0] ** 3 / measure(gemm, 8)
    checksum += float(out.sum()) + float(dst.sum())
    metadata = {"stream_bytes": src.nbytes, "cache_working_set_bytes": 2 * small.nbytes,
                "cpu_fp32_gflops": fp32, "gemm_dimension": tile.shape[0]}
    return CharacterizationResult("host_cpu", observations, .05, (perf_counter_ns() - start) / 1e9,
                                  metadata, checksum)


_RUNNERS = {"host_cpu": _cpu}


def register_characterizer(name: str, fn: Callable | None) -> None:
    """Install fn(probe, *, budget_s) or restore the built-in behavior with None."""
    if fn is not None:
        _RUNNERS[name] = fn
    elif name == "host_cpu":
        _RUNNERS[name] = _cpu
    else:
        _RUNNERS.pop(name, None)


def get_characterizer(name: str) -> Callable | None:
    return _RUNNERS.get(name)


def auto_characterize(probe: HardwareProbeResult | None = None, *, budget_s: float = 5.,
                      probe_runner: Callable | None = None) -> CharacterizationResult:
    """Measure a device, identifying CPU fallback explicitly if no hook exists.

    Registered runners must respect budget_s and return a CharacterizationResult.
    A one-argument test runner may also return a mapping of observed metrics.
    """
    if not 0 < budget_s <= 5:
        raise ValueError("budget_s must be in (0, 5]")
    name = probe.platform if probe and probe.platform else "host_cpu"
    if probe_runner is not None:
        start = perf_counter_ns()
        sample = probe_runner(probe)
        if isinstance(sample, Mapping):
            sample = CharacterizationResult(name, dict(sample), .05, (perf_counter_ns() - start) / 1e9,
                                            {"source": "injected"}, 0.)
    else:
        run = get_characterizer(name) or _cpu
        sample = run(probe, budget_s=budget_s)
    if not isinstance(sample, CharacterizationResult):
        raise TypeError("expected a CharacterizationResult")
    if not sample.observations or not all(math.isfinite(x) and x > 0 for x in
                                         (*sample.observations.values(), sample.obs_sigma_log)):
        raise ValueError("expected finite positive measurements and noise")
    return sample
