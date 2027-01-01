"""CPU-only v2 bandwidth evidence and separate, non-certifying kernel diagnostics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import platform
from statistics import median
import sys
import time

import numpy as np

from importlib.metadata import PackageNotFoundError, version

from ...counters import timing_quality
from ...hw_catalog import HardwareCatalog
from ...hw_detect import detect_hardware
from ...learn_math import Design, digest_json
from ...runtime.learn_calibration import admit_roof_channels, load_calibration, v2_topology_digest
from ...runtime.learn_contracts import (LearningCapabilities, LiveIdentity, PhysicalCeilings,
                                        RoofPacket, SafetyProof)
from ...runtime.learn_registry import translation_hooks
from ...runtime.learn_fit import physical_priors
from ...runtime.learn_store import _root_path
from ...target import CounterSample, DeviceKey, LearnKey, SkuFingerprint, TargetProfile
from . import build_ext
from .cost_model import bind_selector_root, curves_for_fit, publish_selector
from .counter_capture import cpu_vendor, measure_with_perf, measure_with_rusage
from .probe_driver import cache_geometry, cpu_limit, memory_limit, micro_roof, physical_memory, verified_episode
from .runner import CpuSmeRunner


# LearnStore owns publication. Discovery only instantiates the cold provider.
discover_translation_provider, attach_translation_sidecar = translation_hooks(
    __package__, factory="selkie.backends.w69b_translation:SidecarTranslationProbeProvider")


def _selkie_version() -> str:
    try:
        return version("selkie-ml")
    except PackageNotFoundError:
        return "0.4.2"


@lru_cache(1)
def _source_digest():
    h = sha256()
    for name in ("learn.py", "probe_driver.py", "counter_capture.py", "runner.py",
                 "cpu58_ops.py", "cost_model.py", *build_ext._SOURCES):
        path = Path(__file__).parent / name
        if path.is_file():
            h.update(name.encode())
            h.update(path.read_bytes())
    return h.hexdigest()


@lru_cache(8)
def _host_identity(limit, affinity, implementation):
    # Darwin CPU brand and SME feature discovery use the unprivileged sysctl reader.
    probe = detect_hardware("host_cpu", allow_subprocess=sys.platform == "darwin")
    arch = probe.arch or "portable"
    priors = {p.arch: p for p in HardwareCatalog.load_default().priors if p.platform == "host_cpu"}
    rates = (priors.get(arch) or priors["arm64_neon"]).params
    read, write, rw = (rates[f"dram_{d}_gbs"].mean for d in ("read", "write", "rw"))
    cores = probe.compute_units or os.cpu_count() or 1
    ram = int(probe.memory_gib * 2**30) if probe.memory_gib else physical_memory()
    sku = probe.raw_name or platform.machine()
    key = DeviceKey("cpu_sme", probe.fingerprint or sku, sku, arch, cores, 1,
                    f"workers={limit},affinity={affinity}", platform.release(), platform.system(),
                    platform.python_version(), np.__version__, platform.python_compiler(),
                    (arch, *probe.diagnostics.get("isa_flags", ()), f"measurement={implementation}"), 1, 2)
    # Unknown geometry uses a conservative eviction budget, never a claimed cache level.
    cache = max(cache_geometry().values(), default=16 << 20)
    profile = TargetProfile(key=key, warp_size=1, max_threads=limit, shared_bytes=ram,
        max_vgprs=1, max_bindings=6, ram_bytes=ram, has_pdl=False, has_graph=False,
        dram_read_gbs=read, dram_write_gbs=write, dram_rw_gbs=rw,
        cache_bytes=cache, cache_gbs=read, cache_sweep=(), alu_f32_tops=rw / 4000,
        matrix_tops=(), bw_coh_1tg_gbs=rw / cores, issue_us=1., serial_drain_us=1.,
        scope_us=0., enc_switch_us=None, graph_us=0., event_us=0., residency=(), joins=())
    return _identity(profile)


def _identity(profile):
    sku = SkuFingerprint.from_target_profile(profile, vendor=cpu_vendor())
    key = LearnKey.from_live(sku, profile.key, selkie_version=_selkie_version(),
        driver_version=profile.key.os_build, toolchain_digest=digest_json(profile.key.to_dict()),
        ram_bytes=profile.ram_bytes, topology_digest=v2_topology_digest(profile),
        probe_source_digest=_source_digest(), estimator_revision="cpu.v2")
    return LiveIdentity(key, profile, sku)


@lru_cache(1)
def _apple_ports():
    # The unified memory bus is shared. Use chip bandwidth, not the GPU port limit.
    import re
    ports = {}
    for p in HardwareCatalog.load_default().priors:
        if p.platform == "apple_silicon" and p.metadata.get("chip_bw_gbs"):
            rate = float(p.metadata["chip_bw_gbs"])
            for label in (p.id, p.display_name, *p.aliases):
                low = label.lower().strip()
                ports[low] = (p.id, rate)
                norm = re.sub(r"\s*\(\d+-core\)$", "", low)
                norm = re.sub(r"_\d+c$", "", norm)
                ports.setdefault(norm, (p.id, rate))
                ports.setdefault(norm.replace(" ", "_"), (p.id, rate))
                ports.setdefault(norm.replace("_", " "), (p.id, rate))
                if not norm.startswith("apple "):
                    ports.setdefault("apple " + norm.replace("_", " "), (p.id, rate))
                    ports.setdefault("apple_" + norm.replace(" ", "_"), (p.id, rate))
    return ports


@lru_cache(1)
def _memory_channels():
    if sys.platform == "win32":
        return 0
    # Count populated EDAC channels once per controller, not once per DIMM/rank.
    populated = set()
    for path in Path("/sys/devices/system/edac/mc").glob("mc[0-9]*/dimm*/dimm_location"):
        try:
            fields = path.read_text().lower().split()
            channel = int(fields[fields.index("channel") + 1])
            if int(path.with_name("size").read_text()) > 0:
                populated.add((path.parent.parent.name, channel))
        except (OSError, IndexError, ValueError):
            continue
    return len(populated)


def _envelope(sku, threads=None):
    name = sku.norm_device_name
    if sku.vendor == "apple" and name in _apple_ports():
        part, rate = _apple_ports()[name]
        # Ultra chips split unified memory across two UltraFusion dies; a
        # single-die fast-tier CPU pool addresses one die's memory port.
        if "ultra" in name and threads is not None and threads <= max(12, sku.n_cores // 2):
            return rate / 2.0, ("apple_silicon", part, "single_die_cpu_port")
        return rate, ("apple_silicon", part, "chip_bw_gbs")
    # Conservative architectural envelopes when no SKU ceiling is published.
    # DDR5-6400 transfers 6.4 GT/s over 8 data bytes per populated channel.
    channels = _memory_channels()
    if channels:
        return 51.2 * channels, ("edac", channels, "DDR5-6400", 64)
    if sku.arch == "arm64_sve2_grace":
        return 512., ("grace", "LPDDR5X", 512)
    if sku.arch == "arm64_neon" or sku.vendor == "apple":
        # Two 64-bit LPDDR5X-8533 channels. This is an assumed upper
        # envelope on an unidentified host, not a detected channel count.
        return 136.528, ("arm", "assumed", 2, "LPDDR5X-8533", 64)
    # Four DDR5-6400 channels for generic x86, eight for server families.
    count = 8 if sku.arch in ("x86_64_amx_xeon", "x86_64_epyc_genoa_turin") else 4
    return 51.2 * count, (sku.arch, "assumed", count, "DDR5-6400", 64)


def _ceilings(identity, threads=None):
    topo = v2_topology_digest(identity.profile)
    bound, source = _envelope(identity.sku, threads=threads)
    return PhysicalCeilings(bound, bound, "device", topo, digest_json(("cpu.v3", topo, source, bound)))


WARMUPS = 5
REPEATS = 15
BLOCKS = 3
# Predeclared batch sizes per acquisition implementation. The single-worker
# native stream needs a longer timer interval to amortize scheduling jitter.
ARM_PASSES = {"cpu58": 8, "numpy_portable": 4}


def _timed_stream(transfer, evict, check, expected):
    """Fixed acquisition. The outer timer includes the per-transfer timer overhead."""
    def verify(values):
        if expected is not None and any(v != expected for v in values):
            raise RuntimeError("CPU stream checksum failed")

    for _ in range(WARMUPS):
        check()
        evict()
        verify(transfer())
    raw, outer = [], []
    for _ in range(REPEATS):
        check()
        evict()
        begin = time.perf_counter_ns()
        start = time.perf_counter_ns()
        values = transfer()
        end = time.perf_counter_ns()
        finish = time.perf_counter_ns()
        verify(values)
        raw.append((end - start) / 1000)
        outer.append((finish - begin) / 1000)
    return tuple(raw), tuple(outer)


def _stream_rows(session, sku, regime, threads, check):
    """Measure all blocks between independent, identical cold read anchors."""
    ultra = sku.vendor == "apple" and "ultra" in sku.norm_device_name
    unit = max(64 << 20 if ultra else 32 << 20, 2 * sku.l2_bytes)
    flush_bytes = max(256 << 20 if ultra else unit, unit)
    native = session.runner.ext is not None
    summed = threads == 1 and sku.arch == "arm64_neon"
    # Batch complete streams, never averages of separately timed calls.
    # Each pass traverses at least twice the cache budget before reuse.
    implementation = "cpu58" if native else "numpy_portable"
    passes = ARM_PASSES[implementation] if summed else (8 if ultra and native else 12 if native and sku.vendor == "apple" else 1)
    dtype = np.uint64 if summed else np.uint8
    src = session.allocate(3 * unit)
    dst = session.allocate(3 * unit)
    flush = session.allocate(flush_bytes // 2 if (native and threads > 1) else flush_bytes)
    flush_dst = session.allocate(flush_bytes // 2) if (native and threads > 1) else None
    src.view(dtype).fill(37)
    dst.fill(0)
    flush.fill(1)
    if flush_dst is not None:
        flush_dst.fill(2)

    def evict():
        if flush_dst is not None:
            session.runner.memory_sweep(flush, flush_dst, "copy", repeats=1)
        else:
            flush.fill(2)

    rows = []
    with ThreadPoolExecutor(threads) if threads > 1 and not native else nullcontext() as pool:
        def measure(mode, size):
            read = mode == "read"
            data = (src if read else dst)[:size].view(dtype)
            parts = np.array_split(data, threads)
            op = (np.sum if summed else np.max) if read else _fill
            expected = 37 * data.size * passes if native else 37 * data.size if summed else 37

            def transfer():
                if native:
                    kernel = mode + "_u64" if summed else mode
                    return [session.runner.memory_sweep(src[:size], dst[:size], kernel, repeats=passes)]
                return list(pool.map(op, parts)) if pool else [op(data) for _ in range(passes)]

            if not read:
                data.fill(0)
            timing = _timed_stream(transfer, evict, check, expected if read else None)
            if not read and (data.min() != 1 or data.max() != 1):
                raise RuntimeError("CPU stream write parity failed")
            return timing

        # Predeclared untimed clock-ramp warmup before pre-anchor so Apple
        # Silicon clusters reach boost P-state without touching perf_counter_ns.
        if sku.vendor == "apple" and native:
            for _ in range(WARMUPS):
                check()
                evict()
                session.runner.memory_sweep(src[:2 * unit], dst[:2 * unit], "read", repeats=passes)
        pre, _ = measure("read", unit)
        for block in range(BLOCKS):
            for scale in (1, 3, 2):
                for mode in ("read", "write"):
                    raw, outer = measure(mode, scale * unit)
                    rows.append((block, scale, mode, raw, outer))
        post, _ = measure("read", unit)

    drift = 100 * (median(post) / median(pre) - 1)
    train, held = [], []
    for block, scale, mode, raw, outer in rows:
        perturbation = 100 * (sum(outer) / sum(raw) - 1)
        size = scale * unit * passes
        attrs = dict(block_id=str(block), pure=True, synthetic=True, flush_ok=True,
                     flush_bytes=flush_bytes, read_bytes=size if mode == "read" else 0,
                     write_bytes=size if mode == "write" else 0, launches=1 if native else passes,
                     stream_passes=passes, workers=threads,
                     working_set_bytes=scale * unit,
                     dispatch_mode="direct", timer_domain="host_wall", regime_digest=regime,
                     implementation=implementation, stream_kernel=mode + "_u64" if summed else mode,
                     warmup_count=WARMUPS, outer_us=outer, anchor_pre_us=pre, anchor_post_us=post)
        (held if scale == 2 else train).append(CounterSample(
            "tier0_calibration", sku, "stream", f"{block}-{mode}-{scale}", mode,
            median(raw), perturbation_pct=perturbation, anchor_drift_pct=drift, raw_us=raw,
            static_attrs=attrs, parity_ok=True, **timing_quality(raw)))
    return tuple(train), tuple(held)


def _fill(a):
    a.fill(1)


def _portable_only():
    return os.getenv("SELKIE_CPU_SME_PORTABLE") == "1"


def _design(identity):
    return Design(key_digest=identity.key.digest, physical_priors=physical_priors(identity.profile))


class CpuLearningBackend:
    backend = "cpu_sme"
    capabilities = LearningCapabilities(frozenset({"bw"}), False, False, False, False, False, False, True)

    def __init__(self, *, identity=None, workers=None, runner_factory=None, clock_ns=None,
                 root=None, implementation=None):
        if workers is not None and (type(workers) is not int or workers <= 0):
            raise ValueError("invalid CPU worker cap")
        if implementation not in (None, "cpu58", "numpy_portable"):
            raise ValueError("invalid CPU measurement implementation")
        self.clock = clock_ns or time.monotonic_ns
        self.factory = runner_factory or CpuSmeRunner
        self.limit = min(workers or 64, cpu_limit(), 64)
        self.affinity = tuple(sorted(os.sched_getaffinity(0))) if hasattr(os, "sched_getaffinity") else ()
        self.probe_source_digest = _source_digest()
        self.root = root
        self._automatic = identity is None and implementation is None
        if identity:
            implementation = next((flag.split("=", 1)[1] for flag in identity.profile.key.flags
                                   if flag.startswith("measurement=")), implementation)
        self.implementation = implementation or ("numpy_portable" if _portable_only() else "cpu58")
        self._identity = identity or _host_identity(self.limit, self.affinity, self.implementation)
        self.limit = min(self.limit, self._identity.sku.n_cores)
        sku = self._identity.sku
        threads = 1 if sku.arch == "arm64_neon" else 8
        if sku.vendor == "apple":
            threads = 12
        self.regime_payload = dict(threads=min(self.limit, threads), timer_domain="host_wall")
        self.device_ceilings = _ceilings(self._identity, threads=self.regime_payload["threads"])
        self._packet = self._runner = None
        self._closed = False

    def _bind_session(self, root, deadline, cache_only, refresh):
        self.root = _root_path(root)
        if self._automatic and self.implementation == "cpu58":
            # Prefer the native namespace, then a previously acquired portable
            # generation. A warm read must not depend on the new time budget
            # or whether this process has already built the extension.
            native = self.root / self._identity.key.digest / "physical.v2.json"
            if not native.is_file():
                portable = _host_identity(self.limit, self.affinity, "numpy_portable")
                cached = (self.root / portable.key.digest / "physical.v2.json").is_file()
                short = deadline is not None and deadline - self.clock() < 8_000_000_000
                if cache_only or (cached and not refresh) or (self.factory is CpuSmeRunner and short):
                    self.implementation = "numpy_portable"
                else:
                    self._runner = self.factory(workers=self.regime_payload["threads"],
                                                fast_only=self._identity.sku.vendor == "apple")
                    if self._runner.ext is None:
                        self.implementation = "numpy_portable"
                if self.implementation == "numpy_portable":
                    self._identity = portable
                    self.device_ceilings = _ceilings(portable, threads=self.regime_payload["threads"])
        bind_selector_root(self._identity.key.digest, self.root)

    def identity(self) -> LiveIdentity:
        # Wave 67A passes neither root nor deadline to the factory. Bind once
        # at its direct session identity call, before it opens the namespace.
        # Do not retain the frame, mutate the session or patch shared runtime code.
        caller = sys._getframe(1)
        if (caller.f_globals.get("__name__") == "selkie.runtime.learn_session"
                and caller.f_code.co_name == "_acquire_physical"):
            context = caller.f_locals
            session = context["self"]
            if session.backend is self:
                self._bind_session(session.root, context["deadline"], context["cache_only"], session._refresh)
        return self._identity

    def calibration_packet(self, request, *, deadline_ns) -> RoofPacket:
        if self._closed:
            raise RuntimeError("closed CPU calibration backend")
        ident = self.identity()
        if request.key_digest != ident.key.digest or request.implementation_digest != self.probe_source_digest:
            raise ValueError("CPU calibration identity mismatch")

        def check():
            remaining = deadline_ns - self.clock()
            if remaining <= 80_000_000:
                raise TimeoutError("CPU calibration deadline")
            return remaining

        check()
        portable = self.implementation == "numpy_portable"
        ram = memory_limit(ident.profile.ram_bytes)
        if max(512 << 20, 14 * ident.sku.l2_bytes) > ram:
            raise RuntimeError("insufficient RAM for cold CPU streams")
        runner = self._runner or self.factory(workers=self.regime_payload["threads"],
                                               fast_only=ident.sku.vendor == "apple",
                                               **({"portable": True} if portable else {}))
        if (runner.ext is None) != portable:
            raise RuntimeError("CPU measurement implementation changed after namespace selection")
        self._request = request
        check()
        with verified_episode(runner) as session:
            train, held = _stream_rows(session, ident.sku, request.regime_digest,
                                       self.regime_payload["threads"], check)
        check()

        def measure():
            return micro_roof(runner, self.factory, self.limit, ram, check)

        if sys.platform == "linux":
            diagnostics, counters = measure_with_perf(measure)
            diagnostics["perf"] = counters
        else:
            diagnostics, counters = measure_with_rusage(measure, runner)
            diagnostics["rusage_v6"] = counters
        check()
        proof = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, request.key_digest)
        self._packet = RoofPacket(request.key_digest, request.design_digest, self.probe_source_digest,
            train, held, proof, "selkie.learn.roof.v2", ("bw",), request.regime_digest,
            self.regime_payload, self.device_ceilings)
        self._diagnostics = dict(diagnostics, implementation=self.implementation)
        return self._packet

    def fit_calibration(self, packet, *, records=(), anchors=()) -> dict:
        if self._closed or packet is not self._packet or packet is None:
            raise ValueError("unknown CPU calibration packet")
        # The provider callback receives no admission decision. Apply the
        # same frozen admission rule before staging an evidence-bound sidecar.
        # Only the store's published fit can subsequently select it.
        identity = self.identity()
        design = _design(identity)
        incumbent = load_calibration(identity, root=self.root, design_digest=design.design_digest,
                                     implementation_digest=self.probe_source_digest,
                                     device_ceilings=self.device_ceilings)
        fit = admit_roof_channels(packet, identity=identity, request=self._request,
                                  design=design, incumbent=incumbent)
        result = dict(self._diagnostics, calibration_digest=fit.evidence_digest)
        result["selector_available"] = publish_selector(fit, result, self.root)
        return result

    def close(self):
        self._closed = True
        self._packet = self._diagnostics = self._runner = None

    def cached_calibration(self, root=None):
        return cached_calibration(self.root if root is None else root)


def open_calibration_backend(target, *, identity=None, clock_ns=None):
    names = ("host_cpu", "cpu_sme")
    if isinstance(target, TargetProfile):
        if target.key.backend not in names:
            return None
        if identity is None:
            portable = "measurement=numpy_portable" in target.key.flags
            live = CpuLearningBackend(clock_ns=clock_ns, implementation=(
                "numpy_portable" if portable else "cpu58")).identity()
            if target.key != live.profile.key:
                return None
            identity = _identity(target)
        elif identity.profile.key != target.key:
            return None
    elif target not in (*names, "auto"):
        return None
    if identity and identity.profile.key.backend not in names:
        return None
    return CpuLearningBackend(identity=identity, clock_ns=clock_ns)


def cached_calibration(root=None, *, implementation=None):
    """Read an existing CPU generation without building or measuring anything."""
    names = ("numpy_portable",) if _portable_only() else ("cpu58", "numpy_portable")
    for name in (implementation,) if implementation else names:
        backend = CpuLearningBackend(root=root, implementation=name)
        identity = backend.identity()
        try:
            path = _root_path(root)
            fit = load_calibration(identity, root=path, design_digest=_design(identity).design_digest,
                                   implementation_digest=backend.probe_source_digest,
                                   device_ceilings=backend.device_ceilings)
            if fit and fit.bw_accepted:
                bind_selector_root(fit.key_digest, path)
                curves_for_fit(fit, root=path, reload=True)
                return fit
        except (OSError, ValueError):
            continue
        finally:
            backend.close()
    return None
