"""Closed-loop gfx942 calibration using HIP events and a MALL-sized cold arena."""
from __future__ import annotations

import ctypes as ct
from dataclasses import replace
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys
from statistics import median

import numpy as np

from ...counters import timing_quality
from ...learn_math import digest_json
from ...runtime.learn_artifacts import BoundLearningBackend, _deadline
from ...runtime.learn_calibration import calibration_regime, v2_topology_digest
from ...runtime.learn_contracts import (BatchTimingV1, CHANNELS, KernelAttrsV1, LaunchDiagnosticsV1,
    LearningCapabilities, LiveIdentity, PhysicalCeilings, RoofPacket, RoofRequest, SafetyProof)
from ...runtime.learn_registry import translation_hooks
from ...target import CounterSample, DeviceKey, LearnKey, SkuFingerprint, TargetProfile
from . import _require_platform
from .learn_probes import ROCM_BW_ROTATING_INNER, rocm_probe_source_digest

discover_translation_provider, attach_translation_sidecar = translation_hooks(__package__)

_MIB = 1 << 20
_SERIAL, _FORK, _DIRECT = "serial_1x1_cap", "forkjoin_4lane", "direct_launch"
_STREAMS = (("R_64M", 64, 0), ("R_128M", 128, 0), ("W_64M", 0, 64), ("W_128M", 0, 128),
            ("RW_64M", 64, 64), ("RW_128M", 128, 128), ("R_192M", 192, 0), ("W_192M", 0, 192),
            ("RW_192M", 192, 192), ("MIX_128_64", 128, 64), ("MIX_64_128", 64, 128))
_REPEATS, _WARMUPS = 15, 6


class TeardownWipeError(RuntimeError):
    """A device span could not be proven zero before release."""


@lru_cache(maxsize=1)
def mi300x_table_profile() -> TargetProfile:
    table = json.loads((Path(__file__).parents[2] / "tables/amd_gfx942_mi300x.json").read_text())
    p = table["profiles"]["mi300x_gfx942"]
    device = DeviceKey("rocm_hip", "table-mi300x", "mi300x_gfx942", table["arch"], p["cores"],
        p["dies"], p["partition"], "table", "table", "table", "table", "hipcc",
        ("--offload-arch=gfx942", "-O3", "-std=c++17"), 1, 2)
    return TargetProfile(key=device, ram_bytes=round(p["ram_gib"] * (1 << 30)),
        cache_bytes=p["l2_mib"] * _MIB, cache_gbs=p["l2_gbs"],
        cache_sweep=((2 * _MIB, p["l2_gbs"]), (1 << 30, p["dram_read_gbs"])),
        matrix_tops=tuple(p["matrix_tops"].items()), scope_us=0., enc_switch_us=None, has_graph=True,
        residency=(), joins=(),
        **{k: table[k] for k in ("warp_size", "max_threads", "shared_bytes", "max_vgprs", "max_bindings", "has_pdl")},
        **{k: p[k] for k in ("dram_read_gbs", "dram_write_gbs", "dram_rw_gbs", "alu_f32_tops",
                              "bw_coh_1tg_gbs", "issue_us", "serial_drain_us", "graph_us", "event_us")})


def rocm_identity_from_profile(profile):
    device = profile.key
    if device.backend != "rocm_hip" or device.device_uuid in ("synthetic", "table-mi300x"):
        raise ValueError("expected a live HIP profile")
    sku = SkuFingerprint.from_target_profile(profile, vendor="amd")
    try:
        release = version("selkie-ml")
    except PackageNotFoundError:
        release = "0.5.1"
    key = LearnKey.from_live(sku, device, selkie_version=release, driver_version=device.driver,
        toolchain_digest=digest_json((device.compiler, device.arch)), ram_bytes=profile.ram_bytes,
        topology_digest=v2_topology_digest(profile), estimator_revision="wave67b.v2",
        probe_source_digest=rocm_probe_source_digest())
    return LiveIdentity(key, profile, sku)


def _identity(info):
    p = mi300x_table_profile()
    arch, cores = info["gcnArchName"].split(":")[0], info["multiProcessorCount"]
    if arch != "gfx942" or info["warpSize"] != 64 or type(cores) is not int or cores <= 0:
        raise ValueError("unsupported HIP geometry")
    name = (info.get("name") or "").lower()
    partition = info.get("partition") or None
    ram = info.get("totalGlobalMem")
    l2 = info.get("l2CacheSize")
    # A conflicting explicit partition always takes precedence over the name.
    full_vf = ("mi300x" in name and cores == 304 and type(ram) is int and ram >= 180 << 30
               and (partition == "VF" or partition is None and "vf" in name)
               # HIP can report a single XCD's L2 on a full eight-XCD VF.
               and l2 in (None, p.cache_bytes, p.cache_bytes // p.key.dies))
    uuid = info.get("device_uuid") or info.get("uuid") or info.get("pci_bus_id")
    if not uuid or uuid == "synthetic":
        raise ValueError("missing HIP device UUID or PCI bus ID")
    device = replace(p.key, device_uuid=uuid, cores=cores, os_build=platform.release(),
        sku=p.key.sku if full_vf else "gfx942_unverified_" + "_".join(name.split()),
        partition="VF" if full_vf else partition or "unknown", dies=8 if full_vf else 1,
        driver=str(info["driver_version"]), runtime=str(info["runtime_version"]),
        compiler=info.get("compiler", "hipcc"), sdk=str(info["runtime_version"]))
    return rocm_identity_from_profile(replace(p, key=device, ram_bytes=ram or p.ram_bytes,
                                              cache_bytes=p.cache_bytes if full_vf else l2 or None))


def _telemetry(driver, info):
    if hasattr(driver, "sample_telemetry"):
        return driver.sample_telemetry()
    # Sysfs clocks are current readings. Device properties only report nominal rates.
    if not info.get("pci_bus_id"):
        return {}
    pci = Path("/sys/bus/pci/devices") / info["pci_bus_id"].lower()
    hwmon = next((pci / "hwmon").glob("hwmon*"), None)

    def read(path):
        try:
            return int(path.read_text().strip(), 0)
        except (OSError, ValueError):
            return None

    def scaled(name, scale):
        value = read(hwmon / name) if hwmon else None
        return value / scale if value else None

    status = read(pci / "throttle_status")
    return dict(clock_core_mhz=scaled("freq1_input", 1e6), clock_memory_mhz=scaled("freq2_input", 1e6),
                temperature_c=scaled("temp1_input", 1000), power_limit_w=scaled("power1_cap", 1e6),
                throttle_status=status, throttled=bool(status))


def _bind(lib):
    if isinstance(lib, ct.CDLL):
        ptr, n, size, times = ct.c_void_p, ct.c_int, ct.c_size_t, ct.POINTER(ct.c_double)
        lib.selkie_hip_init.argtypes = [ptr, ptr, ptr, n, size]
        lib.selkie_hip_graph_sweep.argtypes = [ptr, ptr, ptr, n, n, n, n, n, times, times]
        lib.selkie_hip_direct_launch.argtypes = [ptr, ptr, ptr, n, n, n, n, times]
        sweep = [ptr, ptr, ptr, ptr, n, size, size, size, size, n, n]
        lib.selkie_hip_bw_sweep.argtypes = [*sweep, times]
        for fn in (lib.selkie_hip_init, lib.selkie_hip_graph_sweep, lib.selkie_hip_direct_launch,
                   lib.selkie_hip_bw_sweep):
            fn.restype = n
        if hasattr(lib, "selkie_hip_bw_sweep_rotating"):
            lib.selkie_hip_bw_sweep_rotating.argtypes = [*sweep, n, times]
            lib.selkie_hip_bw_sweep_rotating.restype = n
    return lib


def _diagnostics(training):
    centers = {s.candidate_id: median(r.duration_us for r in training if r.candidate_id == s.candidate_id)
               for s in training if not s.static_attrs["read_bytes"] and not s.static_attrs["write_bytes"]}

    def slope(kind):
        if kind + "_64" in centers:
            value = (centers[kind + "_256"] - centers[kind + "_64"]) / 192
            return value if value > 0 else None

    direct, issue, step = map(slope, (_DIRECT, _FORK, _SERIAL))
    drain = step - issue if issue and step and step > issue else None
    intercept = centers[_FORK + "_64"] - 64 * issue if issue else None
    return LaunchDiagnosticsV1(direct, issue, step, drain, intercept if intercept and intercept > 0 else None,
                               None, "incremental")


class RocmLearningBackend(BoundLearningBackend):
    """An injected collector implements the same allocation, readback and probe ABI as the live driver."""
    backend = "rocm_hip"
    format_name = "hip_so"
    cold_proof = "rotating_arena"
    arena_bytes = 768 * _MIB
    rotation_slots = None
    device_ceilings = None

    def __init__(self, *, driver_factory=None, collector=None, **bindings):
        _require_platform()
        super().__init__(**bindings)
        self._factory, self._driver = driver_factory, collector
        self._owned = collector is None
        self.last_kernel_attrs = {}

    @property
    def probe_source_digest(self):
        return rocm_probe_source_digest()

    @property
    def driver(self):
        if self._closed:
            raise RuntimeError("closed HIP learning backend")
        if self._driver is None:
            if self._factory is None:
                from .graph_runner import LiveHipGraphDriver
                self._driver = LiveHipGraphDriver(calibration_only=True)
            else:
                self._driver = self._factory()
        return self._driver

    def close(self):
        if self._closed:
            return
        self._closed = True
        primary = None
        if self._owned and self._driver is not None:
            try:
                self._driver.close()
            except BaseException as exc:
                primary = exc
        if self._close is not None:
            try:
                self._close()
            except BaseException as exc:
                if primary is None:
                    primary = exc
                else:
                    primary.add_note(f"HIP close_fn also failed: {exc!r}")
        if primary is not None:
            raise primary

    def capabilities(self) -> LearningCapabilities:
        return LearningCapabilities(frozenset(CHANNELS), self._compile is not None, self._verify is not None,
            self._measure is not None, self._activate is not None, self._restore is not None, True, True)

    def _info(self):
        d = self.driver
        return d.calibration_info() if hasattr(d, "calibration_info") else d.info()

    def identity(self) -> LiveIdentity:
        live = None
        if self._identity is None:
            live = _identity(self._info())
            self._identity = live
        if self.device_ceilings is None and not self._closed:
            p = self._identity.profile
            if p.key.sku == "mi300x_gfx942":
                if live is None:
                    live = _identity(self._info())
                if live == self._identity:
                    self.device_ceilings = PhysicalCeilings(5300., 5300., "device", v2_topology_digest(p),
                        digest_json(("MI300X-VF", 5300., 304, 8)))
        return super().identity()

    def kernel_attrs(self, op, variant, dims, block_threads, dynamic_smem_bytes=0, **options) -> KernelAttrsV1:
        return self.driver.query_kernel_attrs(op, variant, dims, block_threads, dynamic_smem_bytes, **options)

    def roof_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket:
        return self.calibration_packet(request, deadline_ns=deadline_ns)

    def calibration_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket:
        if self._roof is not None:
            return super().roof_packet(request, deadline_ns=deadline_ns)
        _deadline(deadline_ns, self._clock)
        identity = self.identity()
        info = self._info()
        regime = calibration_regime(identity, self.probe_source_digest, device_ceilings=self.device_ceilings)
        if (request.key_digest != identity.key.digest or request.implementation_digest != self.probe_source_digest
                or request.regime_digest not in (None, regime) or identity != _identity(info)):
            raise ValueError("HIP device or calibration identity changed")
        channels = request.channels or CHANNELS
        d = self.driver
        lib = _bind(d.learn_probes)
        resources = {}
        for op in ("chain_noop", "stream_read", "stream_write", "stream_copy", "stream_mixed", "init_pattern"):
            attrs = self.kernel_attrs("selkie_hip_" + op, 0, (), 1 if op == "chain_noop" else 256)
            if attrs.local_bytes != 0 or not attrs.occupancy_blocks_per_sm:
                raise RuntimeError(f"invalid HIP probe resources for {op}")
            resources[op] = attrs
        self.last_kernel_attrs = resources
        grid = identity.sku.n_cores * 8
        buffers = []
        cursor = 0
        rows = []

        def call(fn, *args):
            _deadline(deadline_ns, self._clock)
            status = fn(d.stream, *args)
            if status:
                raise RuntimeError(f"HIP calibration probe or verification failed ({status})")

        def graph(k, serial, control=None):
            times = (ct.c_double * _REPEATS)()
            call(lib.selkie_hip_graph_sweep, chain_in, chain_out, k, int(serial), _WARMUPS, _REPEATS,
                 16, times, control)
            return tuple(times)

        try:
            for size in (self.arena_bytes, self.arena_bytes, grid * 4 * 8, 260 * 8, 260 * 8):
                _deadline(deadline_ns, self._clock)
                buffers.append((d.alloc(size), size))
            src, dst, sink, chain_in, chain_out = (p for p, _ in buffers)
            call(lib.selkie_hip_init, src, dst, grid, self.arena_bytes)
            control = (ct.c_double * 18)()
            graph(128, True, control)
            timing_quality(control)
            perturbation = 100 * (median(control[1::2]) / median(control[::2]) - 1)
            before = median(graph(128, True))
            telemetry = [_telemetry(d, info)]
            rotating = hasattr(lib, "selkie_hip_bw_sweep_rotating")
            inner = ROCM_BW_ROTATING_INNER if rotating else 1
            for b in range(3):
                if "bw" in channels:
                    for index, (name, r, w) in enumerate(_STREAMS):
                        rb, wb = r * _MIB, w * _MIB
                        op = ("stream_write" if not r else "stream_read" if not w else
                              "stream_copy" if r == w else "stream_mixed")
                        slots = self.arena_bytes // max(rb, wb)
                        if slots < inner or (slots - 1) * max(rb, wb) < 512 * _MIB:
                            raise ValueError("insufficient MALL reuse distance")
                        times = (ct.c_double * _REPEATS)()
                        # Re-prime the ring on stride changes before the first timed slot.
                        warmups = max(_WARMUPS, slots)
                        args = (src, dst, sink, grid, self.arena_bytes, rb, wb, cursor, warmups, _REPEATS)
                        if rotating:
                            call(lib.selkie_hip_bw_sweep_rotating, *args, inner, times)
                        else:
                            call(lib.selkie_hip_bw_sweep, *args, times)
                        cursor += warmups + _REPEATS * inner
                        attrs = dict(dispatch_mode="direct", read_bytes=rb, write_bytes=wb, launches=1,
                            barriers=0, streaming_proof=True, arena_bytes=self.arena_bytes, rotation_slots=slots)
                        rows.append((b, name, index >= 6, op, attrs, tuple(times), inner))
                for k in (64, 128, 256):
                    if "graphed_issue" in channels or "drain" in channels:
                        for kind, lanes in ((_FORK, 4), (_SERIAL, 1)):
                            serial = lanes == 1
                            attrs = dict(dispatch_mode="graphed", graph_kind=kind, lanes=lanes, launches=k,
                                nodes=k, edges=k-lanes, anchor_id="1x1", barriers=k-1 if serial else 0,
                                read_bytes=0, write_bytes=0)
                            if serial:
                                attrs["drain_kind"] = "incremental"
                            rows.append((b, f"{kind}_{k}", k == 128, "chain_noop", attrs, graph(k, serial), 16))
                    if "direct_launch" in channels:
                        times = (ct.c_double * _REPEATS)()
                        call(lib.selkie_hip_direct_launch, chain_in, chain_out, k, _WARMUPS, _REPEATS, 4, times)
                        attrs = dict(dispatch_mode="direct", read_bytes=0, write_bytes=0, barriers=0, launches=k)
                        rows.append((b, f"{_DIRECT}_{k}", k == 128, "chain_noop", attrs, tuple(times), 4))
                telemetry.append(_telemetry(d, info))
            drift = 100 * (median(graph(128, True)) / before - 1)
        finally:
            wipe_exc = None
            try:
                for ptr, size in buffers:
                    d.fill(ptr, size)
                d.sync()
                for ptr, size in buffers:
                    for offset in range(0, size, 4 * _MIB):
                        if np.any(d.download(ptr+offset, min(size-offset, 4 * _MIB), np.uint8)):
                            raise TeardownWipeError("nonzero HIP scratch")
            except TeardownWipeError as exc:
                wipe_exc = exc
                raise
            except Exception as exc:
                wipe_exc = TeardownWipeError("HIP calibration wipe failed")
                raise wipe_exc from exc
            finally:
                primary = wipe_exc
                for ptr, _ in buffers:
                    try:
                        d.free(ptr)
                    except BaseException as cleanup:
                        if primary is None:
                            primary = cleanup
                        else:
                            primary.add_note(f"HIP free also failed: {cleanup!r}")
                if wipe_exc is not None:
                    # Close owned resources here so session.close cannot mask the wipe failure.
                    try:
                        self.close()
                    except BaseException as cleanup:
                        wipe_exc.add_note(f"HIP backend close also failed: {cleanup!r}")
                elif primary is not None:
                    raise primary
        _deadline(deadline_ns, self._clock)
        if _identity(self._info()) != identity:
            raise RuntimeError("HIP device changed during calibration")
        training, validation = [], []
        for b, name, held, op, attrs, batch, inner in rows:
            raw = tuple(t / inner for t in batch)
            attrs.update(block_id=str(b), regime_digest=regime, pure=True, synthetic=True, flush_ok=True,
                         timer_domain="device", rocm=telemetry[b+1], kernel_attrs=resources[op].to_dict(),
                         inner_rows=inner, batch_us=batch)
            if attrs["dispatch_mode"] == "graphed":
                mode = "graph_chain" if attrs["barriers"] else "graph_parallel"
                attrs["batch_timing"] = BatchTimingV1("hip_event", mode, inner, attrs["launches"],
                    batch, raw, perturbation, drift).to_dict()
            sample = CounterSample("tier0_calibration", identity.sku, "stream", f"b{b}-{name}", name,
                median(raw), perturbation, drift, **timing_quality(raw), raw_us=raw, parity_ok=True, static_attrs=attrs)
            (validation if held else training).append(sample)
        proof = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, request.key_digest)
        return RoofPacket(request.key_digest, request.design_digest, request.implementation_digest,
            tuple(training), tuple(validation), proof, request.schema, channels, regime,
            ceilings=self.device_ceilings, launch_diagnostics=_diagnostics(training),
            throttled=any(t.get("throttled") or t.get("throttle_status") for t in telemetry),
            **{k: telemetry[-1].get(k) for k in ("clock_core_mhz", "clock_memory_mhz", "temperature_c", "power_limit_w")})


def open_calibration_backend(target="auto", **bindings) -> RocmLearningBackend | None:
    if sys.platform == "win32":
        return None
    if isinstance(target, TargetProfile):
        if target.key.backend not in ("rocm_hip", "synthetic") or target.key.arch != "gfx942":
            return None
    elif target not in ("auto", "rocm_hip"):
        return None
    if bindings.get("collector") is None and bindings.get("driver_factory") is None:
        if not Path("/dev/kfd").exists() or not Path("/usr/bin/hipcc").is_file():
            return None
    return RocmLearningBackend(**bindings)


open_learning_backend = open_calibration_backend
