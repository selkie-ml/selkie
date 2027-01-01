"""CUDA learning probes. All device work is explicit and uses driver handles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import asdict, replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
import struct
import sys
import time
from typing import Sequence

from ...counters import timing_quality
from ...learn_math import digest_json
from ...runtime.learn_artifacts import (BoundLearningBackend, RoofProbeRow, _deadline,
                                        artifact_key, physical_roof_plan)
from ...runtime.learn_contracts import (CandidateRef, CompileRequest, Experiment, LiveIdentity,
                                       RoofPacket, RoofRequest, SafetyProof)
from ...target import LearnKey
from . import counter_driver as driver

_KERNELS = ("launch_noop", "raw_barrier", "stream_rw", "flush")
_THREADS = 256
_MARKER = 0x13579BDF


class TeardownWipeError(RuntimeError):
    """Raised when device scratch buffers fail byte-exact wipe verification."""


def build_cuda_roof_plan(l2_bytes: int) -> tuple[RoofProbeRow, ...]:
    return physical_roof_plan(l2_bytes)


def load_roof_probe_source() -> str:
    return Path(__file__).with_name("learn_probes.cu").read_text(encoding="utf-8")


def roof_probe_source_digest() -> str:
    return sha256(load_roof_probe_source().encode()).hexdigest()


def _live_identity(ordinal: int, options: tuple[str, ...]) -> LiveIdentity:
    from .cert_probe import sku_profile

    info = driver.query_device_identity(ordinal)
    sku = info["sku"]
    arch = info["arch_target"].replace("_", "").removesuffix("a")
    profile = sku_profile(arch, "" if info["mig"] and arch == "sm103" else info["device_name"])
    sku.verify_profile(profile)
    cu = driver._library("libcuda.so.1", {"cuDeviceTotalMem_v2": (ct.POINTER(ct.c_size_t), ct.c_int)})
    ram = ct.c_size_t()
    driver._call(cu.cuDeviceTotalMem_v2, ct.byref(ram), info["device"])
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
    device = replace(profile.key, backend="cuda_cute", driver=driver_version, compiler=compiler, flags=options)
    try:
        release = version("selkie-ml")
    except PackageNotFoundError:
        release = "0.3.1"
    key = LearnKey.from_live(sku, device, selkie_version=release, driver_version=driver_version,
                             toolchain_digest=digest_json((compiler, info["arch_target"])), ram_bytes=ram.value,
                             topology_digest=digest_json((info["mig"], device.dies, device.partition)),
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


def _launch(collector, fn, grid, *args):
    # Materialize ABI storage before the event interval and keep it alive through dispatch.
    storage = [ct.c_uint64(x) if isinstance(x, int) else x for x in args]
    params = (ct.c_void_p * len(storage))(*(ct.addressof(x) for x in storage))

    def enqueue():
        driver._call(collector.cu.cuLaunchKernel, fn, grid, 1, 1, _THREADS, 1, 1,
                     0, collector.stream, params, None)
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
        except Exception:
            if wipe_exc is None:
                raise
        if wipe_exc is not None:
            raise wipe_exc
    _deadline(deadline_ns, clock_ns)
    return samples, dict(arch=arch, l2_bytes=l2, nvrtc_version=version, compile_ms=compile_ms,
                         roof_ms=roof_ms, total_ms=(clock_ns() - start)/1e6, max_local_bytes=max_local,
                         rows=rows[:5], validation=rows[5:], anchor_drift_pct=drift,
                         torch_loaded="torch" in sys.modules)


def run_live_roof_smoke(device_ordinal: int = 0, *, repeats: int = 5, warmups: int = 2) -> dict:
    return _run_roof(device_ordinal, repeats, warmups, 2**63 - 1, time.monotonic_ns)[1]


class CudaLearningBackend(BoundLearningBackend):
    backend = "cuda_cute"
    format_name = "cubin"

    @property
    def probe_source_digest(self) -> str:
        return roof_probe_source_digest()

    def __init__(self, device_ordinal: int = 0, *, source_fn=None, options=(), **bindings):
        self.device_ordinal = device_ordinal
        self.source_fn, self.options = source_fn, tuple(options)
        self._sources = {}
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

    def roof_packet(self, request: RoofRequest, *, deadline_ns: int) -> RoofPacket:
        if self._roof is not None:
            return super().roof_packet(request, deadline_ns=deadline_ns)
        _deadline(deadline_ns, self._clock)
        identity = self.identity()
        if request.key_digest != identity.key.digest or request.implementation_digest != roof_probe_source_digest():
            raise ValueError("invalid roof identity")
        samples, _ = _run_roof(self.device_ordinal, 9, 6, deadline_ns, self._clock)
        if samples[0].sku != identity.sku:
            raise ValueError("device changed")
        proof = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, request.key_digest)
        return RoofPacket(request.key_digest, request.design_digest, request.implementation_digest,
                          samples[:5], samples[5:], proof)


def open_learning_backend(target="auto", **bindings) -> CudaLearningBackend | None:
    """Return a live CUDA learning backend without importing torch, or None if unavailable."""
    try:
        if not driver.cuda_driver_available():
            return None
        return CudaLearningBackend(**bindings)
    except (ImportError, OSError, RuntimeError):
        return None
