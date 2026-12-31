"""Live end-to-end FP16 measurements for Apple Neural Engine programs.

The private interface provides wall time only. ProbeMeasurement.gpu_ns contains
the native wall clock for compatibility. Logical bytes count the input, weight
payload and output once per request, independent of cache hits. The portable
profile requires positive GPU fields even on an ANE. Its bandwidth fields use
logical GB/s, its ALU field uses the slowest measured FP16 matrix rate, and
issue/drain use observed per-request times. These proxies do not measure DRAM
traffic, FP32 execution, GPU counters or the physical placement of requests.
"""
from contextlib import contextmanager
from math import sqrt
import os
import platform
from statistics import median
from time import perf_counter_ns
from zlib import crc32

import numpy as np

from ...target import DeviceKey, ProbeMeasurement, TargetProfile
from .mil_emit import emit_linear_chain
from .mil_verify import eval_mil_numpy
from .runner import AppleAneRunner, _matches_reference, available


class AppleAneProbeDriver:
    """Retain scalar diagnostics only. Latency is amortized wall time per request."""
    available = staticmethod(available)

    def __init__(self, *, channels=256, spatial=32, blocks=3, batch_size=8, ext=None):
        if (not all(type(n) is int and n > 0 for n in (channels, spatial, blocks, batch_size))
                or batch_size < 4):
            raise ValueError("expected positive dimensions and at least four requests")
        self.channels = channels
        self.spatial = spatial
        self.blocks = blocks
        self.batch_size = batch_size
        self.runner = AppleAneRunner(depth=4, ext=ext)
        self.summary = {}

    def device_key(self) -> DeviceKey:
        info = self.runner.ext.device_info()
        if not info["has_ane"] or info["quarantined"] or self.runner.quarantined:
            raise RuntimeError("Apple Neural Engine unavailable or quarantined")
        arch = str(info["arch_type"])
        engines, cores = int(info["num_anes"]), int(info["num_ane_cores"])
        sku = f"ane-{arch}-{engines}engines-{cores}cores"
        flags = ("fp16", "wall_time", "logical_bytes", f"channels={self.channels}",
                 f"spatial={self.spatial}", f"blocks={self.blocks}", f"batch={self.batch_size}")
        return DeviceKey("apple_ane", sku, sku, arch, cores, engines, "unbound",
                         platform.release(), "AppleNeuralEngine", "ANEInMemoryModel",
                         platform.mac_ver()[0] or platform.system(), "MIL", flags, 1, 1)

    @contextmanager
    def _measure(self, artifact, lanes):
        compiled = self.runner.compile_artifact(artifact, lanes=lanes)
        try:
            with self.runner.open_episode(compiled) as session:
                yield session
        finally:
            counts = self.runner.unload(compiled)
        self.summary.update(verify_zero=session.receipt.verify_zero_status,
                            live_models=counts["live_models"],
                            live_iosurfaces=counts["live_iosurfaces"])

    def _sample(self, session, artifact, inputs, references, layers, depth=0):
        n = len(inputs)
        native, wall = [], []
        checksum = 0
        for block in range(self.blocks + 1):
            start = perf_counter_ns()
            if depth:
                outputs, stats = self.runner.eval_async_batch(session, inputs, depth=depth)
                elapsed = perf_counter_ns() - start
                device = round(stats["wall_us"] * 1000)
            else:
                outputs = [self.runner.eval_sync(session, inputs[0])]
                elapsed = device = perf_counter_ns() - start
            for out, expected in zip(outputs, references, strict=True):
                if not _matches_reference(out, expected):
                    raise RuntimeError("ANE probe output disagrees with the MIL reference")
                checksum = crc32(memoryview(out).cast("B"), checksum)
            if block:
                native.append(device)
                wall.append(elapsed)
        c, s = self.channels, self.spatial
        variant = f"dual_unbound_D{depth}" if depth else f"single_L{layers}"
        return ProbeMeasurement(
            "ane_pipeline" if depth else "ane_linear", (c, c, s), variant,
            self.blocks, n, layers, n * (inputs[0].nbytes + sum(t.data_bytes for t in artifact.chunks)),
            n * outputs[0].nbytes, n * 2 * c * c * s * layers,
            tuple(native), tuple(wall), checksum, True, False)

    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]:
        self.summary = {}
        key = self.device_key()
        self.summary.update(arch_type=key.arch, num_anes=key.dies, num_ane_cores=key.cores)
        rng = np.random.default_rng(0)
        c, s = self.channels, self.spatial
        weights = [(rng.standard_normal((c, c), dtype=np.float32) / sqrt(c)).astype(np.float16)
                   for _ in range(4)]
        linear, pipeline = {}, {}
        with self.runner.episode(np) as owned:
            xs = [(rng.standard_normal((1, c, 1, s), dtype=np.float32) * .25).astype(np.float16)
                  for _ in range(self.batch_size)]
            owned.append(xs)
            for layers in (1, 4):
                artifact = emit_linear_chain(weights[:layers], spatial=s)
                refs = [eval_mil_numpy(artifact, x) for x in (xs if layers == 1 else xs[:1])]
                owned.append(refs)
                with self._measure(artifact, 1) as session:
                    linear[layers] = self._sample(session, artifact, xs[:1], refs[:1], layers)
                if layers == 1:
                    with self._measure(artifact, 2) as session:
                        for d in (1, 2, 4):
                            pipeline[d] = self._sample(session, artifact, xs, refs, layers, d)

        tflops = {n: r.ops / (1000 * median(r.gpu_ns)) for n, r in linear.items()}
        batch_us = {d: median(r.gpu_ns) / 1000 for d, r in pipeline.items()}
        latency = {d: batch_us[d] / r.dispatches for d, r in pipeline.items()}
        rates = {d: (r.read_bytes + r.write_bytes) / median(r.gpu_ns) for d, r in pipeline.items()}
        self.summary.update(placement="dual_unbound", tflops=tflops, latency_us=latency,
                            batch_latency_us=batch_us, logical_gbs=rates)
        bw = max(rates.values())
        profile = TargetProfile(
            key=key, warp_size=1, max_threads=1, shared_bytes=30 << 20, max_vgprs=1,
            max_bindings=2, ram_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
            has_pdl=False, dram_read_gbs=bw, dram_write_gbs=bw, dram_rw_gbs=bw,
            cache_bytes=None, cache_gbs=None, cache_sweep=(), alu_f32_tops=min(tflops.values()),
            matrix_tops=tuple((f"fp16_L{n}", t) for n, t in tflops.items()),
            bw_coh_1tg_gbs=bw, issue_us=min(latency.values()), serial_drain_us=latency[1],
            scope_us=0., enc_switch_us=None, graph_us=0., event_us=0., residency=(), joins=())
        return profile, (*linear.values(), *pipeline.values())
