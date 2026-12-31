"""Hardware-only probe registry, cache and deterministic CPU fixtures."""
from collections.abc import Callable
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from typing import Protocol, runtime_checkable

from selkie.target import (DeviceKey, HARDWARE_PROFILES, JoinDelta, ProbeMeasurement,
                           SYNTHETIC_M5U_PROFILE, TargetProfile)


@runtime_checkable
class ProbeDriver(Protocol):
    def device_key(self) -> DeviceKey: ...
    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]: ...


def detect_cache_knee(sweep, intervals=None) -> int | None:
    """Return the last hot footprint before a sustained drop, or no estimate."""
    samples = tuple(sweep)
    bands = tuple(intervals) if intervals is not None else tuple((v, v) for _, v in samples)
    last = 0
    for (size, rate), (lo, hi) in zip(samples, bands, strict=True):
        if size <= last or not 0 < lo <= rate <= hi or not isfinite(rate):
            raise ValueError("invalid bandwidth sweep")
        last = size
    # Require two points on the cold plateau. A single noisy dip is inconclusive.
    candidates = []
    for i in range(len(samples) - 2):
        size, hot = samples[i]
        drop = 1 - max(samples[i+1][1], samples[i+2][1]) / hot
        if (drop >= .1 - 1e-12 and max(hi for _, hi in bands[i+1:]) < bands[i][0]
                and all(rate <= .9 * hot for _, rate in samples[i+1:])):
            candidates.append((drop, size))
    return max(candidates)[1] if candidates else None


def join_delta(family, fanin, domains, partial_bytes, reducers, Q, X, C, A, J, H0):
    """Contrast within one matched block. All six times are microseconds."""
    if any(not isfinite(t) or t <= 0 for t in (Q, X, C, A, J, H0)):
        raise ValueError("invalid arm time")
    return JoinDelta(family, fanin, domains, partial_bytes, reducers, X-Q, A-C,
                     (J-A) - (X-C-H0), H0, J-Q)


class SyntheticProbeDriver:
    """Reproducible raw blocks with a common intercept to exercise slope estimators."""

    def __init__(self, profile=SYNTHETIC_M5U_PROFILE):
        if profile.key.backend != "synthetic":
            raise ValueError("fixture must have a synthetic key")
        self.profile = profile

    def device_key(self):
        return self.profile.key

    def probe(self):
        p = self.profile
        rows = []

        def add(kind, shape, variant, ns, *, dispatches=1, passes=1, read=0, write=0, ops=0):
            t = round(ns)
            rows.append(ProbeMeasurement(kind, shape, variant, 7, dispatches, passes,
                                         read, write, ops, tuple(range(t-3, t+4)),
                                         tuple(range(t+997, t+1004)), sum(shape)*passes, True, True))

        size = 256 << 20
        for tag, r, w, rate in (("read", size, 0, p.dram_read_gbs),
                                ("write", 0, size, p.dram_write_gbs),
                                ("copy", size, size, p.dram_rw_gbs)):
            add("dram", (size,), tag, (r+w)/rate, read=r, write=w)
        for size, rate in p.cache_sweep:
            count = max(4, ceil((128 << 20)/size))
            for label, passes in (("short", count), ("long", 2*count)):
                add("slc", (size,), label, 2500 + size/p.dram_read_gbs + passes*size/rate,
                    passes=passes+1, read=(passes+1)*size)
        for rounds in (512, 1024):
            threads = 32*p.key.cores*128
            ops = threads * 4 * 2 * 2 * rounds
            add("alu", (128, 4, 2), "short" if rounds == 512 else "long", 2500 + ops/(1000*p.alu_f32_tops),
                passes=rounds, ops=ops, read=threads*48, write=threads*32)
        atoms = {a.tag: a for a in p.knowledge.atoms}
        for tag, rate in p.matrix_tops:
            # Useful TPU rates describe the unpadded workload. Named
            # reference rates carry their geometry in the compute atom.
            dims = re.search(r"_m(\d+)_n(\d+)_k(\d+)$|_(\d+)x(\d+)x(\d+)$", tag)
            if dims:
                m, n, k = (int(x) for x in dims.groups() if x is not None)
                bits = 8 if tag.startswith("s8") else 16
            elif tag in atoms:
                atom = atoms[tag]
                m, n, k, bits = atom.atom_m, atom.atom_n, atom.atom_k, atom.a_bits
            else:
                raise ValueError(f"missing matrix dimensions for {tag!r}")
            groups = 4*p.key.cores
            for rounds in (128, 256):
                ops = groups * 2*m*n*k * rounds
                for variant, throughput in (("resident", rate), ("reload", rate*.75)):
                    panel_bytes = 64 if variant == "resident" else k*rounds*bits//8
                    add("matrix", (m, n, k, bits), variant, 2500 + ops/(1000*throughput),
                        passes=rounds, ops=ops, read=groups*(m+n)*panel_bytes, write=groups*m*n*4)
        for size in (1 << 20, 2 << 20, 4 << 20):
            for label, passes in (("short", 5), ("long", 9)):
                add("coherent", (size,), label, 2500 + passes*size/p.bw_coh_1tg_gbs,
                    passes=passes, read=passes*size)
        for n in (16, 64):
            for tag, drain in (("independent", 0.), ("raw", p.serial_drain_us)):
                add("dispatch", (32,), tag, 2500 + 1000*n*(p.issue_us+drain),
                    dispatches=n, read=4*n, write=4*n)
        for kind, n, cost, tags in (("scope", 80, p.scope_us, ("group", "singleton")),
                                     ("encoder", 64, p.enc_switch_us, ("one", "switch"))):
            if cost is not None:
                for tag, count in zip(tags, (1, n)):
                    add(kind, (32,), tag, 2500 + 1000*(n*p.issue_us + (count-1)*cost),
                        dispatches=n, read=4*n, write=4*n)
        for j in p.joins:
            size = j.fanin*j.domains*j.partial_bytes
            c = round(2500 + size/p.dram_write_gbs + j.bypass_us*1000)
            x = c + round(1000*j.removed_us + size/p.dram_read_gbs)
            q = x - round(1000*j.bypass_us)
            a = c + round(1000*j.election_us)
            for tag, ns in zip("QXCAJ", (q, x, c, a, q + round(1000*j.delta_us))):
                output = j.partial_bytes*j.domains if tag in "QXJ" else 0
                marker = 16*j.domains if tag in "AJ" else 0
                add("ltw", (j.fanin, j.domains, j.partial_bytes), tag, ns,
                    dispatches=2 if tag in "QX" else 1, write=size+output+marker,
                    read=size if tag in "QXJ" else 0)
        return p, tuple(rows)


# Probing a component of a composite platform must not change future discovery.
EXPLICIT_PROBE_TARGETS = frozenset({"cpu_sme", "apple_ane"})
_DRIVERS: dict[str, Callable[[], ProbeDriver]] = {"synthetic": SyntheticProbeDriver}
_AVAILABILITY: dict[str, Callable[[], bool]] = {}
_MEMORY: dict[str, TargetProfile] = {}


def register_probe_driver(name, factory, *, available=None):
    if (not isinstance(name, str) or not name or not callable(factory)
            or available is not None and not callable(available)):
        raise ValueError("expected a named probe factory")
    _DRIVERS[name] = factory
    if available is None:
        _AVAILABILITY.pop(name, None)
    else:
        _AVAILABILITY[name] = available


def _available(name):
    if name.startswith("metal") and sys.platform != "darwin":
        return False
    try:
        return name not in _AVAILABILITY or _AVAILABILITY[name]()
    except (ImportError, OSError, RuntimeError):
        return False


def get_probe_driver(name) -> ProbeDriver:
    if name == "auto" and name not in _DRIVERS:
        name = next((k for k in _DRIVERS if k != "synthetic"
                     and k not in EXPLICIT_PROBE_TARGETS and _available(k)), "synthetic")
    if name in _DRIVERS:
        driver = _DRIVERS[name]()
    elif name in HARDWARE_PROFILES:
        driver = SyntheticProbeDriver(HARDWARE_PROFILES[name])
    else:
        raise ValueError(f"no registered probe for {name!r}")
    if not isinstance(driver, ProbeDriver):
        raise TypeError("factory must construct a ProbeDriver")
    return driver


def probe(target="auto", *, cache_dir=None, force=False) -> TargetProfile:
    """Cache profiles by complete hardware key. No compiled objects or model data."""
    if isinstance(target, TargetProfile):
        return target
    driver = get_probe_driver(target) if isinstance(target, str) else target
    key = driver.device_key()
    fingerprint = key.fingerprint_sha256()
    path = Path(cache_dir) / (fingerprint + ".json") if cache_dir is not None else None
    if not force:
        if path is None and fingerprint in _MEMORY:
            return _MEMORY[fingerprint]
        if path is not None and path.is_file():
            try:
                profile = TargetProfile.from_dict(json.loads(path.read_text()))
                if profile.key == key:
                    return profile
            except (ValueError, TypeError, OverflowError):
                pass  # Corrupt or outdated entry. Re-probe before replacing it.
    profile, rows = driver.probe()
    if (profile.key != key or not rows or
            any(not row.valid or row.synthetic != (key.backend == "synthetic") for row in rows)):
        raise ValueError("invalid measurement or device mismatch")
    if path is None:
        _MEMORY[fingerprint] = profile
    else:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            json.dump(profile.to_dict(), stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        os.replace(stream.name, path)
    return profile
