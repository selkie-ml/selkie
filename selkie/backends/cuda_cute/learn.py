"""CUDA learning probes. All device work is explicit and uses driver handles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from dataclasses import asdict, replace
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from itertools import cycle
from pathlib import Path
import platform
from statistics import median
import struct
import sys
import time
from typing import Sequence

from ...counters import timing_quality
from ...learn_math import digest_json
from ...runtime.learn_artifacts import (BoundLearningBackend, RoofProbeRow, _deadline,
                                        artifact_key, physical_roof_plan)
from ...runtime.learn_calibration import calibration_regime, v2_topology_digest
from ...runtime.learn_contracts import (CHANNELS, LaunchDiagnosticsV1, LearningCapabilities,
                                       CandidateRef, CompileRequest, Experiment, LiveIdentity,
                                       RoofPacket, RoofRequest, SafetyProof)
from ...runtime.learn_registry import translation_hooks
from ...target import LearnKey, SkuFingerprint, TargetProfile, replace_profile_consistent
from . import counter_driver as driver

discover_translation_provider, attach_translation_sidecar = translation_hooks(__package__)


_KERNELS = ("launch_noop", "raw_barrier", "stream_rw", "flush")
_THREADS = 256
_MARKER = 0x13579BDF


class TeardownWipeError(RuntimeError):
    """Raised when device scratch buffers fail byte-exact wipe verification."""


@contextmanager
def _sweep_collector(ordinal):
    collector = driver.CudaTier0Collector(ordinal).__enter__()
    wipe_exc = None
    try:
        yield collector
    except TeardownWipeError as exc:
        wipe_exc = exc
        raise
    finally:
        try:
            collector.close()
        except BaseException as cleanup:
            if wipe_exc is None:
                raise
            wipe_exc.add_note(f"CUDA collector close also failed: {cleanup!r}")
            for note in getattr(cleanup, "__notes__", ()):
                wipe_exc.add_note(note)


def build_cuda_roof_plan(l2_bytes: int) -> tuple[RoofProbeRow, ...]:
    return physical_roof_plan(l2_bytes)


def load_roof_probe_source() -> str:
    return Path(__file__).with_name("learn_probes.cu").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def roof_probe_source_digest() -> str:
    return sha256(load_roof_probe_source().encode()).hexdigest()


def _live_identity(ordinal: int, options: tuple[str, ...]) -> LiveIdentity:
    from .sku import sku_profile

    info = driver.query_device_identity(ordinal)
    sku = info["sku"]
    arch = info["arch_target"].replace("_", "").removesuffix("a")
    profile = sku_profile(arch, "" if info["mig"] and arch == "sm103" else info["device_name"])
    sku.verify_profile(profile)
    for name in ("libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"):
        try:
            rtc = driver._library(name, driver._NVRTC)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("NVRTC unavailable")
    major, minor = ct.c_int(), ct.c_int()
    driver._call(rtc.nvrtcVersion, ct.byref(major), ct.byref(minor))
    compiler = f"nvrtc-{major.value}.{minor.value}"
    driver_version = str(info["cuda_driver_version"])
    device = replace(profile.key, backend="cuda_cute", driver=driver_version, compiler=compiler,
                     device_uuid=info.get("device_uuid") or info["pci_bus_id"], os_build=platform.release(),
                     runtime=driver_version, sdk=compiler, flags=options)
    profile = replace_profile_consistent(profile, ram_bytes=info["ram_bytes"], projection_fixture=None)
    return cuda_identity_from_profile(replace(profile, key=device))


def cuda_identity_from_profile(profile: TargetProfile) -> LiveIdentity:
    """Reconstruct the live namespace on serve startup without opening a context."""
    device = profile.key
    if device.backend != "cuda_cute" or device.device_uuid == "synthetic":
        raise ValueError("expected a live CUDA profile")
    sku = SkuFingerprint.from_target_profile(profile)
    try:
        release = version("selkie-ml")
    except PackageNotFoundError:
        release = "0.4.0"
    key = LearnKey.from_live(sku, device, selkie_version=release, driver_version=device.driver,
                             toolchain_digest=digest_json((device.compiler, device.arch)), ram_bytes=profile.ram_bytes,
                             topology_digest=v2_topology_digest(profile), estimator_revision="wave67b.v2",
                             probe_source_digest=roof_probe_source_digest())
    return LiveIdentity(key, profile, sku)


def compile_batch_nvrtc(sources: Sequence[tuple[str, str]], arch_target: str, *,
                        options=(), max_workers=4, compile_fn=None) -> list[tuple[bytes, str]]:
    """Compile (filename, source) pairs concurrently and preserve input order."""
    compile_one = compile_fn or driver.compile_cubin_nvrtc

    def build(item):
        name, source = item
        return compile_one(source, arch_target, name=name, options=options)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(build, sources))


def _launch(collector, fn, grid, *args, threads=_THREADS):
    # Materialize ABI storage before the event interval and keep it alive through dispatch.
    storage = [ct.c_uint64(x) if isinstance(x, int) else x for x in args]
    params = (ct.c_void_p * len(storage))(*(ct.addressof(x) for x in storage))

    launch = collector.cu.cuLaunchKernel

    def enqueue(lane=None, stream=collector.stream):
        driver._call(launch, fn, grid, 1, 1, threads, 1, 1, 0, stream, params, None)
        return storage
    return enqueue


def _run_roof(device_ordinal, repeats, warmups, deadline_ns, clock_ns):
    if repeats < 1 or warmups < 0:
        raise ValueError("invalid repeat counts")
    start = clock_ns()
    _deadline(deadline_ns, clock_ns)
    wipe_exc = None
    c = driver.CudaTier0Collector(device_ordinal).__enter__()
    try:
        arch, l2 = c.identity["arch_target"], c.identity["l2_bytes"]
        plan = build_cuda_roof_plan(l2)
        compile_start = clock_ns()
        image, version = driver.compile_cubin_nvrtc(load_roof_probe_source(), arch, name="learn_probes.cu")
        compile_ms = (clock_ns() - compile_start) / 1e6
        _deadline(deadline_ns, clock_ns)
        module = c.load_module_data(image)
        resources = {k: c.query_kernel_resources(module, "selkie_roof_" + k, _THREADS) for k in _KERNELS}
        max_local = max(r["local_bytes"] for r in resources.values())
        if max_local or any(r["occupancy_blocks_per_sm"] < 1 for r in resources.values()):
            raise RuntimeError("invalid roof kernel resources")
        grid = 8 * c.identity["sm_count"]
        q = plan[-1].read_bytes
        sizes = (q, q, q//4, 4, 4)
        buffers = tuple(c.alloc(n) for n in sizes)
        src, dst, flush_buf, checksum, sink = buffers

        def launch(kernel, blocks, *args):
            return _launch(c, resources[kernel]["fn"], blocks, *args)

        def word(ptr):
            return int.from_bytes(c.memcpy_dtoh(ptr, 4), "little")

        flush = launch("flush", grid, flush_buf, q//64, sink)

        def measure(row):
            calls = []
            expected = 0
            if row.read_bytes:
                # Two disjoint half ranges, including the fully doubled P6.
                nr, nw = row.read_bytes//32, row.write_bytes//32
                expected = _MARKER
                for j in range(2):
                    seed = 101 + j
                    expected ^= seed
                    calls.append(launch("stream_rw", grid, src + 16*nr*j, dst + 16*nw*j,
                                        nr, nw, checksum, ct.c_uint(seed)))
            else:
                for i in range(1, row.launches + 1):
                    if row.barriers and i == row.launches:
                        acc = 1 + (32 * row.barriers) % _THREADS
                        for _ in range(row.barriers):
                            acc = (acc * 1664525 + 1013904223) & 0xffffffff
                        expected ^= acc
                        calls.append(launch("raw_barrier", 1, checksum, ct.c_uint(row.barriers)))
                    else:
                        expected ^= i
                        calls.append(launch("launch_noop", 1, checksum, ct.c_uint(i)))

            def enqueue():
                for call in calls:
                    call()

            raw = []
            for i in range(-warmups, repeats):
                _deadline(deadline_ns, clock_ns)
                c.memset_d8_async(checksum, 0, 4)
                if row.read_bytes:
                    c.memset_d8_async(sink, 0, 4)
                    flush()
                elapsed = c._time(enqueue, 0, 1)["median_us"]
                if word(checksum) != expected:
                    raise RuntimeError("roof checksum mismatch")
                if row.read_bytes and (word(sink) != _MARKER or word(dst) != 101
                                       or word(dst + row.write_bytes - 16) != (102 ^ (nw - 1))):
                    raise RuntimeError("roof flush or write mismatch")
                if i >= 0:
                    raw.append(elapsed)
            return dict(**asdict(row), checksum=expected, raw_us=tuple(raw), median_us=median(raw),
                        **timing_quality(raw))

        def warmup_gpu():
            # memcpy_dtoh drains this stream. Use identical queues before both anchors.
            _deadline(deadline_ns, clock_ns)
            c.memcpy_dtoh(checksum, 4)
            c.memset_d8_async(checksum, 0, 4)
            c.memset_d8_async(sink, 0, 4)
            flush()
            noop = launch("launch_noop", 1, checksum, ct.c_uint(1))
            for _ in range(max(32, warmups * 8)):
                noop()
            c.memset_d8_async(checksum, 0, 4)
            c.memset_d8_async(sink, 0, 4)
            # Synchronize stream without polluting the measured P0 timer.
            c.memcpy_dtoh(checksum, 4)

        roof_start = clock_ns()
        try:
            for ptr, nbytes in zip(buffers, sizes):
                c.memset_d8_async(ptr, 0, nbytes)
            for ptr in (src, flush_buf):
                c.memcpy_htod(ptr, struct.pack("<I", _MARKER))
            warmup_gpu()
            rows = [measure(row) for row in plan]
            warmup_gpu()
            anchor = measure(plan[0])
            drift = 100 * (anchor["median_us"] / rows[0]["median_us"] - 1)
            samples = tuple(c.build_tier0_sample(
                kernel_class="stream", group_id=row.name, candidate_id=row.name, timing=timing,
                static_attrs=dict(**asdict(row), pure=True, synthetic=True, flush_ok=True,
                                  flush_bytes=q//4 if row.read_bytes else 0),
                anchor_drift_pct=drift, parity_ok=True) for row, timing in zip(plan, rows))
        finally:
            roof_ms = (clock_ns() - roof_start) / 1e6
            try:
                for ptr, nbytes in zip(buffers, sizes):
                    c.memset_d8_async(ptr, 0, nbytes)
                zeros = bytes(min(q, 4 << 20))
                for ptr, nbytes in zip(buffers, sizes):
                    for offset in range(0, nbytes, len(zeros)):
                        size = min(nbytes - offset, len(zeros))
                        if c.memcpy_dtoh(ptr + offset, size) != zeros[:size]:
                            raise TeardownWipeError("roof wipe failed")
            except TeardownWipeError as exc:
                wipe_exc = exc
                raise
            except Exception as exc:
                wipe_exc = TeardownWipeError("CUDA roof wipe readback failed")
                wipe_exc.__cause__ = exc
                raise wipe_exc from exc
    finally:
        try:
            if wipe_exc is not None:
                c.__exit__(type(wipe_exc), wipe_exc, wipe_exc.__traceback__)
            else:
                c.__exit__(*sys.exc_info())
        except Exception as cleanup:
            if wipe_exc is None:
                raise
            wipe_exc.add_note(f"CUDA collector close also failed: {cleanup!r}")
        if wipe_exc is not None:
            raise wipe_exc
    _deadline(deadline_ns, clock_ns)
    return samples, dict(arch=arch, l2_bytes=l2, nvrtc_version=version, compile_ms=compile_ms,
                         roof_ms=roof_ms, total_ms=(clock_ns() - start)/1e6, max_local_bytes=max_local,
                         rows=rows[:5], validation=rows[5:], anchor_drift_pct=drift,
                         torch_loaded="torch" in sys.modules)


def run_live_roof_smoke(device_ordinal: int = 0, *, repeats: int = 21, warmups: int = 8) -> dict:
    """Exercise graph and stream probes without opening or writing a learning store."""
    if repeats < 1 or warmups < 0:
        raise ValueError("invalid repeat counts")
    if not hasattr(driver.CudaTier0Collector, "capture_graph"):
        return _run_roof(device_ordinal, repeats, warmups, 2**63 - 1, time.monotonic_ns)[1]
    from ...learn_math import Design
    from ...runtime.learn_fit import physical_priors

    start = time.monotonic_ns()
    backend = CudaLearningBackend(device_ordinal)
    try:
        identity = backend.identity()
        design = Design(key_digest=identity.key.digest, physical_priors=physical_priors(identity.profile))
        request = RoofRequest(identity.key.digest, design.design_digest, backend.probe_source_digest,
                              "selkie.learn.roof.v2", cold_proof=backend.cold_proof, arena_bytes=backend.arena_bytes)
        with _sweep_collector(device_ordinal) as collector:
            sweep = _CudaSweep(backend, collector, request, 2**63 - 1, repeats=repeats, warmups=warmups)
            packet = sweep.run()
        return dict(arch=collector.identity["arch_target"], l2_bytes=identity.sku.l2_bytes,
                    nvrtc_version=sweep.version, total_ms=(time.monotonic_ns() - start)/1e6,
                    max_local_bytes=max(a.local_bytes for a in sweep.attrs.values()),
                    rows=[s.to_dict() for s in packet.training], validation=[s.to_dict() for s in packet.validation],
                    launch_diagnostics=packet.launch_diagnostics.to_dict(), anchor_drift_pct=packet.training[0].anchor_drift_pct)
    finally:
        backend.close()


_STREAMS = (("R_64M", 64, 0), ("R_128M", 128, 0), ("R_192M", 192, 0),
            ("RW_64M", 64, 64), ("RW_128M", 128, 128), ("RW_192M", 192, 192),
            ("W_64M", 0, 64), ("W_128M", 0, 128), ("W_192M", 0, 192),
            ("R_96M", 96, 0), ("W_96M", 0, 96), ("RW_96M", 96, 96),
            ("MIX_64_32", 64, 32), ("MIX_32_64", 32, 64))
_STREAM_TRAIN_COUNT = 9
_COUNTS = (48, 96, 128)
_FORK, _SERIAL, _DIRECT = "forkjoin_4lane", "serial_1x1_cap", "direct_launch"


def _diagnostics(samples):
    def center(kind, k):
        return median(s.duration_us for s in samples if s.candidate_id == f"{kind}_{k}")

    def slope(kind):
        if not any(s.candidate_id == f"{kind}_48" for s in samples):
            return None
        value = (center(kind, 128) - center(kind, 48)) / 80
        return value if value > 0 else None

    direct, issue, step = map(slope, (_DIRECT, _FORK, _SERIAL))
    drain = step - issue if issue and step and step > issue else None
    intercept = center(_FORK, 48) - 48 * issue if issue else None
    return LaunchDiagnosticsV1(direct, issue, step, drain, intercept if intercept and intercept > 0 else None,
                               None, "incremental")


def _first_warp_checksum(offset, size, grid):
    """Recompute sink[0] from init_pattern(11) and fold_vec, outside the event pair."""
    first = offset // 16
    end = first + size // 16
    result = 0
    for base in range(first, end, grid * _THREADS):
        for i in range(base, min(base + 32, end)):
            x = 11 ^ (i * 2654435761 & 0xffffffff)
            xy = x | ((x ^ 0x9e3779b9) << 32)
            result ^= xy + ((x + 0x85ebca6b) & 0xffffffff) + (x ^ 0xc2b2ae35)
    return result & 0xffffffffffffffff


class _CudaSweep:
    """A single device, image and isolated scratch lifetime for all three blocks."""

    def __init__(self, backend, collector, request, deadline_ns, *, warmups=8, repeats=21):
        self.c, self.request = collector, request
        self.clock, self.deadline = backend._clock, deadline_ns
        self.timing = dict(warmups=warmups, repeats=repeats, deadline_ns=deadline_ns, clock_ns=self.clock)
        self.arena = backend.arena_bytes
        self.cursor = 0
        self.channels = request.channels or CHANNELS
        identity = backend.identity()
        self.regime = calibration_regime(identity, request.implementation_digest)
        if request.regime_digest not in (None, self.regime):
            raise ValueError("invalid CUDA regime")
        info = collector.identity
        info["sku"].verify_profile(identity.profile)
        if (info.get("device_uuid") or info["pci_bus_id"]) != identity.profile.key.device_uuid:
            raise RuntimeError("CUDA device changed")
        collector.sku = identity.sku
        self.grid = 8 * info["sm_count"]
        image, self.version = driver.compile_cubin_nvrtc(load_roof_probe_source(), info["arch_target"],
                                                         name="learn_probes.cu", options=backend.options)
        module = collector.load_module_data(image)
        digest = sha256(image).hexdigest()
        self.resources, self.attrs = {}, {}
        for name in (*_KERNELS, "chain_noop", "stream_read", "stream_write", "stream_copy",
                     "stream_mixed", "init_pattern"):
            threads = 1 if name == "chain_noop" else _THREADS
            resource = collector.query_kernel_resources(module, "selkie_roof_" + name, threads)
            attrs = collector.kernel_attrs_v1(resource, image_digest=digest)
            if attrs.local_bytes != 0 or not attrs.occupancy_blocks_per_sm:
                raise RuntimeError(f"invalid CUDA probe resources for {name}")
            self.resources[name], self.attrs[name] = resource, attrs

    def launch(self, name, *args):
        chain = name == "chain_noop"
        return _launch(self.c, self.resources[name]["fn"], 1 if chain else self.grid,
                       *args, threads=1 if chain else _THREADS)

    def _chain(self, k, serial):
        return [self.launch("chain_noop", self.chain_in + 8*i,
                            self.chain_in + 8*(i+1) if serial else self.chain_out + 8*i, i+1)
                for i in range(k)]

    def _reset(self):
        for ptr in (self.chain_in, self.chain_out):
            self.c.memset_d8_async(ptr, 0, self.chain_size)

    def _check(self, k, serial):
        if serial:
            actual, = struct.unpack("<Q", self.c.memcpy_dtoh(self.chain_in + 8*k, 8))
            if actual != k * (k+1) // 2:
                raise RuntimeError("serial CUDA chain checksum failed")
        elif struct.unpack(f"<{k}Q", self.c.memcpy_dtoh(self.chain_out, 8*k)) != tuple(range(1, k+1)):
            raise RuntimeError("independent CUDA launch checksum failed")

    def _serial_graph(self, k):
        calls = self._chain(k, True)

        def enqueue():
            for call in calls:
                call()
        return self.c.capture_graph(enqueue)

    def _latency(self, kind, k):
        serial = kind == _SERIAL
        self._reset()
        attrs = dict(read_bytes=0, write_bytes=0, launches=k, barriers=k-1 if serial else 0,
                     dispatch_mode="direct" if kind == _DIRECT else "graphed")
        if kind == _DIRECT:
            calls = cycle(self._chain(k, False))
            timing = self.c.measure_direct_launch(lambda: next(calls)(), launches=k, inner_reps=3, **self.timing)
        else:
            lanes = 1 if serial else 4
            capture = (self._serial_graph(k) if serial else
                       self.c.capture_forkjoin_graph(lanes, self._chain(k, False)))
            with capture as graph:
                if (graph.nodes, graph.edges) != (k, k-lanes):
                    raise RuntimeError("unexpected CUDA graph geometry")
                attrs.update(graph_kind=kind, lanes=lanes, nodes=graph.nodes, edges=graph.edges, anchor_id="1x1")
                if serial:
                    attrs["drain_kind"] = "incremental"
                timing = self.c.time_graph(graph.replay, inner_rows=16 if serial else 24, **self.timing)
        self._check(k, serial)
        attrs.update(inner_rows=timing["inner_rows"], batch_us=timing["batch_us"])
        return f"{kind}_{k}", k == 96, "chain_noop", attrs, timing

    def _bandwidth(self, name, rb, wb, held):
        stride = max(rb, wb)
        slots = self.arena // stride
        calls = []
        for _ in range(self.timing["warmups"] + self.timing["repeats"]):
            offset = self.cursor % slots * stride
            self.cursor += 1
            src, dst = self.src + offset, self.dst + offset
            seed = ct.c_uint(self.cursor)
            if not wb:
                op, args = "stream_read", (src, self.sink, rb//16)
            elif not rb:
                op, args = "stream_write", (dst, seed, wb//16)
            elif rb == wb:
                op, args = "stream_copy", (src, dst, rb//16)
            else:
                op, args = "stream_mixed", (src, dst, self.sink, rb//16, wb//16, seed)
            calls.append(self.launch(op, *args))
        it = iter(calls)
        for _ in range(self.timing["warmups"]):
            _deadline(self.deadline, self.clock)
            next(it)()
        repeats = self.timing["repeats"]
        if repeats > 1:
            head = self.c._time(lambda: next(it)(), **dict(self.timing, warmups=0, repeats=repeats - 1))["raw_us"]
        else:
            head = ()
        # Earlier timed launches can wrap the ring and populate the final slot.
        # Invalidate the final destination immediately before its final timed dispatch.
        if wb:
            self.c.memset_d8_async(dst, 0, 16)
        if wb > rb > 0:
            self.c.memset_d8_async(dst + rb, 0, 16)
        if rb > wb:
            self.c.memset_d8_async(self.sink, 0, self.sink_size)
        tail = self.c._time(lambda: next(it)(), **dict(self.timing, warmups=0, repeats=1))["raw_us"]
        timing = driver._statistics((*head, *tail))
        if rb > wb:
            expected = _first_warp_checksum(offset + wb, rb - wb, self.grid)
            if not expected or self.c.memcpy_dtoh(self.sink, 8) != struct.pack("<Q", expected):
                raise RuntimeError("CUDA read checksum failed")
        if wb:
            if rb:
                expected = self.c.memcpy_dtoh(src, 16)
                if not any(expected) or self.c.memcpy_dtoh(dst, 16) != expected:
                    raise RuntimeError("CUDA stream output mismatch")
            if wb > rb and self.c.memcpy_dtoh(dst + rb, 16) != struct.pack("<4I", *range(seed.value, seed.value+4)):
                raise RuntimeError("CUDA excess store mismatch")
        attrs = dict(launches=1, barriers=0, dispatch_mode="direct", read_bytes=rb, write_bytes=wb,
                     arena_bytes=self.arena, rotation_slots=slots, streaming_proof=True)
        return name, held, op, attrs, timing

    def _measure(self):
        c = self.c
        for ptr, seed in ((self.src, 11), (self.dst, 22)):
            self.launch("init_pattern", ptr, self.arena//16, ct.c_uint(seed))()
        self._reset()
        self._chain(1, True)[0]()
        burn = self.launch("stream_read", self.src, self.sink, (192 << 20)//16)

        def load():
            for _ in range(4):
                burn()

        rows = []
        with self._serial_graph(128) as anchor:
            if (anchor.nodes, anchor.edges) != (128, 127):
                raise RuntimeError("invalid anchor graph")

            def measure_anchor():
                return c.time_graph(anchor.replay, **self.timing)["median_us"]

            env = c.stabilize_clocks(load, measure_anchor, deadline_ns=self.deadline, clock_ns=self.clock)
            if not env["stable"]:
                raise RuntimeError("CUDA clocks failed to stabilize")
            perturbation = c.measure_perturbation_pct(lambda: anchor.replay(16))
            before = measure_anchor()
            self._check(128, True)
            for b in range(3):
                block = []
                if "bw" in self.channels:
                    for i, (name, r, w) in enumerate(_STREAMS):
                        block.append(self._bandwidth(name, r << 20, w << 20, i >= _STREAM_TRAIN_COUNT))
                for k in _COUNTS:
                    if "graphed_issue" in self.channels or "drain" in self.channels:
                        block.extend(self._latency(kind, k) for kind in (_FORK, _SERIAL))
                    if "direct_launch" in self.channels:
                        block.append(self._latency(_DIRECT, k))
                nvml = driver.sample_nvml_telemetry(c.identity["pci_bus_id"])
                core, memory = nvml.get("sm_clock_mhz"), nvml.get("mem_clock_mhz")
                power_cap = (nvml.get("raw_throttle_reasons") or 0) & 0x04
                if (nvml.get("throttle_reasons") or
                        core is not None and env["clock_core_mhz"] and
                        100 * core < (97 if power_cap else 95) * env["clock_core_mhz"] or
                        memory is not None and env["clock_memory_mhz"] and
                        100 * memory < 95 * env["clock_memory_mhz"]):
                    nvml["throttled"] = env["throttled"] = True
                rows.extend((b, nvml, *row) for row in block)
            after = measure_anchor()
            self._check(128, True)
        drift = 100 * (after / before - 1)
        training, validation = [], []
        for b, nvml, name, held, op, attrs, timing in rows:
            attrs.update(block_id=str(b), regime_digest=self.regime, timer_domain="device", pure=True,
                         synthetic=True, flush_ok=True, nvml=nvml)
            if "batch_timing" in timing:
                attrs["batch_timing"] = replace(timing["batch_timing"], perturbation_pct=perturbation,
                                                anchor_drift_pct=drift).to_dict()
            sample = c.build_tier0_sample(kernel_class="stream", group_id=f"b{b}-{name}", candidate_id=name,
                timing=timing, resources=self.resources[op], kernel_attrs=self.attrs[op], static_attrs=attrs,
                perturbation_pct=perturbation, anchor_drift_pct=drift, parity_ok=True)
            (validation if held else training).append(sample)
        return tuple(training), tuple(validation), env

    def run(self):
        buffers = []
        self.chain_size = (max(_COUNTS) + 4) * 8
        self.sink_size = self.grid * (_THREADS // 32) * 8
        try:
            for size in (self.arena, self.arena, self.sink_size, self.chain_size, self.chain_size):
                _deadline(self.deadline, self.clock)
                buffers.append((self.c.alloc(size), size))
            self.src, self.dst, self.sink, self.chain_in, self.chain_out = (ptr for ptr, _ in buffers)
            training, validation, env = self._measure()
        finally:
            try:
                for ptr, size in buffers:
                    self.c.memset_d8_async(ptr, 0, size)
                zeros = bytes(4 << 20)
                for ptr, size in buffers:
                    for offset in range(0, size, len(zeros)):
                        n = min(len(zeros), size-offset)
                        if self.c.memcpy_dtoh(ptr+offset, n) != zeros[:n]:
                            raise TeardownWipeError("CUDA roof wipe failed")
            except TeardownWipeError:
                raise
            except Exception as exc:
                raise TeardownWipeError("CUDA roof wipe readback failed") from exc
        r = self.request
        proof = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, r.key_digest)
        return RoofPacket(r.key_digest, r.design_digest, r.implementation_digest, training, validation, proof,
                          r.schema, self.channels, self.regime, launch_diagnostics=_diagnostics(training),
                          **{k: env[k] for k in ("clock_core_mhz", "clock_memory_mhz", "temperature_c",
                                                 "power_limit_w", "throttled")})


class CudaLearningBackend(BoundLearningBackend):
    backend = "cuda_cute"
    format_name = "cubin"
    cold_proof = "rotating_arena"
    arena_bytes = 576 << 20
    rotation_slots = None

    def capabilities(self) -> LearningCapabilities:
        return LearningCapabilities(frozenset(CHANNELS), self._compile is not None and self.source_fn is not None,
            self._verify is not None, self._measure is not None, self._activate is not None,
            self._restore is not None, True, True)

    def kernel_attrs(self, symbol=None):
        if symbol is None:
            return self.last_kernel_attrs.copy()
        return self.last_kernel_attrs[symbol.removeprefix("selkie_roof_")]

    @property
    def probe_source_digest(self) -> str:
        return roof_probe_source_digest()

    def __init__(self, device_ordinal: int = 0, *, source_fn=None, options=(), **bindings):
        self.device_ordinal = device_ordinal
        self.source_fn, self.options = source_fn, tuple(options)
        self._sources = {}
        self.last_kernel_attrs = {}
        bindings.setdefault("compile_fn", self._compile_cubin)
        super().__init__(**bindings)

    def identity(self) -> LiveIdentity:
        if self._identity is None and not self._closed:
            self._identity = _live_identity(self.device_ordinal, self.options)
        return super().identity()

    def source_digest_for(self, ref: CandidateRef, experiment: Experiment) -> str:
        if self.source_fn is None:
            raise RuntimeError("cuda_cute source generator unavailable")
        key = self.identity().key
        # The generator sees a pre-hash request, with no circular dependency on its output.
        draft = CompileRequest(key, ref.schedule_digest, "", key.compiler_hash, self.backend, (experiment,))
        if draft not in self._sources:
            if len(self._sources) >= 8:
                self._sources.pop(next(iter(self._sources)))
            self._sources[draft] = self._require(self.source_fn)(draft)
        return sha256(self._sources[draft].encode("utf-8")).hexdigest()

    def _compile_cubin(self, request: CompileRequest, *, deadline_ns: int):
        source = self._sources.pop(replace(request, source_digest=""), None)
        if source is None:
            source = self._require(self.source_fn)(request)
        if sha256(source.encode()).hexdigest() != request.source_digest:
            raise ValueError("source digest mismatch")
        arch = driver.query_device_identity(self.device_ordinal)["arch_target"]
        _deadline(deadline_ns, self._clock)
        payload, _ = driver.compile_cubin_nvrtc(source, arch, options=self.options)
        digest = artifact_key(request.key, schedule_digest=request.schedule_digest, backend=request.backend,
                              source_digest=request.source_digest, abi_digest=request.abi_digest)
        return payload, tuple(CandidateRef(e.context_digest, e.schedule_digest, digest, e.legal)
                              for e in request.experiments)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._close is not None:
            self._close()

    def roof_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket:
        return self.calibration_packet(request, deadline_ns=deadline_ns)

    def calibration_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket:
        if self._roof is not None:
            return super().roof_packet(request, deadline_ns=deadline_ns)
        _deadline(deadline_ns, self._clock)
        identity = self.identity()
        if request.key_digest != identity.key.digest or request.implementation_digest != self.probe_source_digest:
            raise ValueError("invalid roof identity")
        try:
            if request.schema.endswith(".v1"):
                samples, _ = _run_roof(self.device_ordinal, 15, 6, deadline_ns, self._clock)
                samples[0].sku.verify_profile(identity.profile)
                samples = tuple(replace(s, sku=identity.sku) for s in samples)
                proof = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, request.key_digest)
                return RoofPacket(request.key_digest, request.design_digest, request.implementation_digest,
                                  samples[:5], samples[5:], proof)
            with _sweep_collector(self.device_ordinal) as collector:
                sweep = _CudaSweep(self, collector, request, deadline_ns)
                self.last_kernel_attrs = sweep.attrs
                packet = sweep.run()
        except TeardownWipeError as exc:
            try:
                self.close()
            except BaseException as cleanup:
                exc.add_note(f"CUDA backend close also failed: {cleanup!r}")
            raise
        _deadline(deadline_ns, self._clock)
        return packet


def open_calibration_backend(target="auto", **bindings) -> CudaLearningBackend | None:
    if isinstance(target, TargetProfile):
        if target.key.backend not in ("synthetic", "cuda_cute") or not target.key.arch.startswith("sm"):
            return None
    elif target not in ("auto", "cuda_cute"):
        return None
    if not driver.cuda_driver_available():
        return None
    return CudaLearningBackend(**bindings)


open_learning_backend = open_calibration_backend
