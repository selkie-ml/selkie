"""Explicitly warmed, unprivileged CPU translation probe and sealed sidecar."""
import ctypes as ct
from dataclasses import replace
import fcntl
import os
from pathlib import Path
import platform
import stat
from statistics import median
import subprocess
import tempfile
import threading
import time
from typing import Protocol

from selkie.representation_contracts import (
    PROBE_MAX_BUDGET_MS, TranslationHierarchy, digest_json, validate_translation_hierarchy,
)
from selkie.runtime.w69b_cache import cache_geometry_detailed
from selkie.runtime.w69b_translation_model import (
    TRANSLATION_TTL_NS, detect_walker_knee, preserves_coverage, seal_translation,
    stream_protection, translation_coverage, unseal_translation,
)


class TranslationProbeBackend(Protocol):
    def ready(self) -> bool: ...
    def measure(self, key_digest: str, *, deadline_ns: int) -> TranslationHierarchy | None: ...


def _build_root():
    shm = Path("/dev/shm")
    try:
        if not os.statvfs(shm).f_flag & getattr(os, "ST_NOEXEC", 8):
            root = shm / ".selkie_cache"
            root.mkdir(mode=0o700, exist_ok=True)
            st = root.lstat()
            if (stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()
                    and stat.S_IMODE(st.st_mode) == 0o700):
                return root
    except OSError:
        pass
    return None


class _Window(ct.Structure):
    _fields_ = [("times", ct.c_uint64 * 5), ("chunks", ct.c_uint64 * 5)]

    def measurements(self):
        elapsed = self.times[-1] - self.times[0]
        if elapsed <= 0:
            raise ValueError("invalid victim window")
        # Reject stalls in either participant, including a descheduled victim
        # whose stream made all its progress in one quarter of the chase.
        sustained = all(0 < self.times[i+1]-self.times[i] <= elapsed/2
                        and self.chunks[i+1]-self.chunks[i] >= 2 for i in range(4))
        transferred = (self.chunks[-1]-self.chunks[0])*16384
        return elapsed/(8*4096), transferred/elapsed, sustained


class _Sample(ct.Structure):
    _fields_ = [("solo", ct.c_double), ("normal", _Window), ("hinted", _Window)]


class _Results(ct.Structure):
    _fields_ = [("compact", ct.c_double * 8 * 3), ("spaced", ct.c_double * 8 * 3),
                ("mlp", ct.c_double * 4), ("threads", ct.c_double * 3),
                ("samples", _Sample * 5)]


def build_native_probe():
    """Compile and load only on explicit preparation. Unlink after dlopen."""
    src = Path(__file__).with_name("w69b_probe_cpu.cpp")
    with tempfile.TemporaryDirectory(dir=_build_root()) as tmp:
        so = Path(tmp, "translation.so")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC",
                        "-shared", "-pthread", src, "-o", so], check=True,
                       env=dict(os.environ, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1"))
        lib = ct.CDLL(str(so))
        lib.w69b_probe.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_uint, ct.c_uint64,
                                   ct.POINTER(_Results)]
        lib.w69b_geometry.argtypes = [ct.c_void_p]*4
        lib.w69b_geometry.restype = None
        return lib


def _geometry(lib):
    sizes = cache_geometry_detailed()
    missing = {"l1i_bytes", "l1d_bytes", "l2_bytes"} - sizes.keys()
    if not missing:
        return sizes, ()
    data_samples, code_samples = [], []
    mem, order = ct.create_string_buffer(32 << 20), ct.create_string_buffer(1 << 20)
    for _ in range(3):
        data, code = (ct.c_double * 11)(), (ct.c_double * 7)()
        lib.w69b_geometry(mem, order, data, code)
        data_samples.append(data)
        code_samples.append(code)
    data = list(map(median, zip(*data_samples)))
    code = list(map(median, zip(*code_samples)))
    # Effective working-set transitions only. Do not fill in a CPU model table
    # when a hypervisor omits sysfs sizes, or assume L1I and L1D are identical.
    estimates = {}
    for i, kb in enumerate((32, 64, 128, 192, 256, 384)):
        if code[i+1] > 1.5*max(code[:i+1]) > 0:
            estimates["l1i_bytes"] = kb << 10
            break
    first = next((i for i in range(1, 6) if data[i] > 1.6*data[0]), None)
    if first:
        estimates["l1d_bytes"] = 32768 << (first-1)
        # Largest later sustained transition, excluding the L1 boundary.
        candidates = range(first+1, len(data)-1)
        i = max(candidates, key=lambda j: min(data[j:j+2])/data[j-1])
        if min(data[i:i+2]) > 1.4*data[i-1]:
            estimates["l2_bytes"] = 32768 << (i-1)
    sizes.update({k: estimates[k] for k in missing if k in estimates})
    return sizes, tuple(f"{k}: OS size unavailable, " +
                        ("effective estimate" if k in sizes else "unknown") for k in sorted(missing))


def _walker_reference(deltas, steps):
    """Estimate the reference miss fraction and incremental ns per walk.

    Require two resolved TLB transitions and a positive paired latency
    difference at the actual 2048-page sweep size. A raw chain time includes
    data service and cannot serve as a translation measurement.
    """
    if len(steps) < 2 or steps[1] >= 2048:
        return None, None
    excess = median(row[-1] - row[0] for row in deltas)
    if excess <= 1:
        return None, None
    miss_frac = 1 - steps[1] / 2048
    return miss_frac, excess / miss_frac


class _NativeCPU:
    def __init__(self, clock_ns=time.monotonic_ns, *, pressure_fits=None):
        # Only independently fitted curves matching this exact probe cell.
        self.pressure_fits = dict(pressure_fits or {})
        self.clock_ns = clock_ns
        self.lib = build_native_probe()
        self.sizes, self.notes = _geometry(self.lib)
        self.page = os.sysconf("SC_PAGE_SIZE")
        self.arm = platform.machine().lower() in ("arm64", "aarch64")
        self.scratch = ct.create_string_buffer(2048*self.page + (4 << 20))
        self.lock = threading.Lock()

    def ready(self):
        return not self.lock.locked()

    def measure(self, key_digest, *, deadline_ns):
        out = _Results()
        if not self.lock.acquire(False):
            return None
        try:
            remaining = deadline_ns - self.clock_ns()
            if remaining <= 0 or not self.lib.w69b_probe(
                    self.scratch, len(self.scratch), self.page, remaining, ct.byref(out)):
                return None
        finally:
            self.lock.release()
        deltas = [[s-c for s, c in zip(spaced, compact)]
                  for spaced, compact in zip(out.spaced, out.compact)]
        # Require a positive step in at least two independently ordered trials.
        steps = [16 << (i-1) for i in range(1, 8)
                 if sum(row[i]-row[i-1] > 1 for row in deltas) >= 2]
        geometry = dict(stride_bytes=self.page, span_bytes=2048*self.page)
        miss_frac_ref, service_ns = _walker_reference(deltas, steps)
        knees = []
        for axis in ("mlp", "threads"):
            times = tuple(getattr(out, axis))
            if min(times) > 0:
                knees.append(detect_walker_knee((1, 2, 4, 8)[:len(times)], times, axis=axis,
                                                miss_frac_ref=miss_frac_ref, service_ns=service_ns, **geometry))
        trials = [(s.solo, s.normal.measurements(), s.hinted.measurements()) for s in out.samples]
        solo, ordinary, streaming = zip(*trials)
        normal, nb, normal_ok = zip(*ordinary)
        hinted, hb, hinted_ok = zip(*streaming)
        hint = "ldnp" if self.arm else "none"
        fit = self.pressure_fits.get((key_digest, hint, self.page, 2048*self.page, 4 << 20))
        cell = stream_protection(solo, normal, hinted, normal_gbs=nb, hinted_gbs=hb,
                                 overlap_ok=all(normal_ok+hinted_ok), hint=hint, pressure_fit_eta=fit,
                                 stream_bytes=4 << 20, **geometry)
        evidence = digest_json([deltas, list(out.mlp), list(out.threads), trials, fit])
        return TranslationHierarchy(
            key_digest=key_digest, engine="cpu", source="live", page_bytes=self.page,
            os_page_bytes=self.page, supports_arm_ldnp=self.arm, walker_knees=tuple(knees),
            walk_miss_ns=service_ns, tlb_l1_entries=steps[0] if steps else None,
            tlb_l2_entries=steps[1] if len(steps) > 1 else None,
            stream_protection=(cell,), evidence_digest=evidence, rejected=self.notes,
            **{k: self.sizes.get(k) for k in ("l1i_bytes", "l1d_bytes", "l2_bytes")})


def _read(path, key=None):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return None
            raw = f.read(65537)
        if len(raw) > 65536:
            return None
        obj, record = unseal_translation(raw.decode("ascii"), key)
        return obj, record
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        pass
    return None


def _publish(path, record, ttl_ns, clock, end):
    # Lock the directory to serialize refreshes without a persistent lock file.
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    tmp = None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = _read(path)
        created = time.time_ns()
        if old:
            obj, incumbent = old
            if (incumbent.key_digest == record.key_digest
                    and obj["created_ns"] <= created < obj["expires_ns"]):
                return incumbent if clock() < end else None
            if obj["physical_generation"] or not preserves_coverage(incumbent, record):
                return None
        generation = old[0]["generation"]+1 if old else 1
        if generation >= 2**64 or created+ttl_ns >= 2**64:
            return None
        payload = seal_translation(record, generation=generation, created_ns=created,
                                   expires_ns=created+ttl_ns)
        if len(payload) > 65536 or clock()+1_000_000 >= end:
            return None
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(payload.encode("ascii"))
        # Final acceptance point. A successful atomic rename commits the
        # accepted result, so never report a timeout after replacing the file.
        if clock()+1_000_000 >= end:
            return None
        os.replace(tmp, path)
        tmp = None
        return record
    finally:
        os.close(fd)
        if tmp:
            tmp.unlink(missing_ok=True)


def probe_translation_hierarchy(key_digest: str, *, backend: TranslationProbeBackend | None,
                                deadline_ns: int, clock_ns=time.monotonic_ns, cache_only=False,
                                cache_dir=None, ttl_ns=TRANSLATION_TTL_NS,
                                max_wall_ns=49_000_000) -> TranslationHierarchy | None:
    start = clock_ns()
    end = min(deadline_ns, start+max_wall_ns, start+int(PROBE_MAX_BUDGET_MS*1e6))
    if (end <= start or type(key_digest) is not str or not key_digest
            or type(ttl_ns) is not int or ttl_ns <= 0):
        return None
    path = Path(cache_dir, "translation.v1.json") if cache_dir is not None else None
    if path and (path.parent / "physical.v2.json").exists():
        # An explicit path into a learning namespace must use the same locks,
        # generation checks and publication as an attached session provider.
        if path.parent.name != key_digest:
            return None
        from selkie.runtime.learn_registry import attach_translation_sidecar
        from selkie.runtime.learn_store import LearnStore
        try:
            with LearnStore.open_physical(key_digest, root=path.parent.parent, readonly=cache_only,
                                          deadline_ns=end) as store:
                provider = SidecarTranslationProbeProvider(backend=backend, clock_ns=clock_ns, ttl_ns=ttl_ns)
                return attach_translation_sidecar(store, key_digest=key_digest, deadline_ns=end,
                                                  cache_only=cache_only, provider=provider)
        except (ValueError, OSError):
            return None
    cached = path and _read(path, key_digest)
    if cached and cached[0]["physical_generation"]:
        return None
    if cached and cached[0]["created_ns"] <= time.time_ns() < cached[0]["expires_ns"]:
        return cached[1] if clock_ns() < end else None
    if cache_only or backend is None or clock_ns()+6_000_000 >= end:
        return None
    try:
        # Reserve time for scratch erasure, validation and atomic publication.
        if not backend.ready() or clock_ns()+6_000_000 >= end:
            return None
        record = backend.measure(key_digest, deadline_ns=end-5_000_000)
        if (clock_ns() >= end or not isinstance(record, TranslationHierarchy) or record.key_digest != key_digest
                or record.source == "unknown" or not record.evidence_digest):
            return None
        validate_translation_hierarchy(record)
        if not translation_coverage(record):
            return None
        record = replace(record, probe_budget_ms=(end-start)/1e6)
        if path:
            if clock_ns()+2_000_000 >= end:
                return None
            return _publish(path, record, ttl_ns, clock_ns, end)
        return record if clock_ns() < end else None
    except (OSError, ValueError):
        return None


class SidecarTranslationProbeProvider:
    """One caller-owned cache directory per identity and mapping regime."""
    def __init__(self, cache_dir=None, *, backend=None, clock_ns=time.monotonic_ns,
                 ttl_ns=TRANSLATION_TTL_NS):
        self.cache_dir, self.backend = cache_dir, backend
        self.clock_ns, self.ttl_ns = clock_ns, ttl_ns

    def prepare(self, *, pressure_fits=None):
        if self.backend is None:
            self.backend = _NativeCPU(self.clock_ns, pressure_fits=pressure_fits)
        elif pressure_fits is not None:
            raise ValueError("pressure fits must be supplied at preparation")
        return self

    def probe_translation(self, key_digest: str, *, deadline_ns: int,
                          cache_only: bool = False) -> TranslationHierarchy | None:
        return probe_translation_hierarchy(key_digest, backend=self.backend, deadline_ns=deadline_ns,
                                           clock_ns=self.clock_ns, cache_only=cache_only,
                                           cache_dir=self.cache_dir, ttl_ns=self.ttl_ns)
