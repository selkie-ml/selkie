"""One Metal library for all physical learning probes."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import ctypes as ct
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

from ...counters import timing_quality
from ...runtime.learn_artifacts import BoundLearningBackend, RoofProbeRow, physical_roof_plan


_THREADS = 256
_MARKER = 0x13579BDF


class TeardownWipeError(RuntimeError):
    """Raised when Metal scratch buffers fail byte-exact wipe verification."""


_METAL_ROOF_HOST_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static id<MTLDevice> g_dev = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_noop = nil;
static id<MTLComputePipelineState> g_barrier = nil;
static id<MTLComputePipelineState> g_stream = nil;
static id<MTLComputePipelineState> g_flush = nil;
static id<MTLBuffer> g_src = nil;
static id<MTLBuffer> g_dst = nil;
static id<MTLBuffer> g_flush_buf = nil;
static id<MTLBuffer> g_checksum = nil;
static id<MTLBuffer> g_sink = nil;

static id<MTLComputePipelineState> make_pso(NSString *name, char *err_buf, size_t err_cap) {
    id<MTLFunction> fn = [g_lib newFunctionWithName:name];
    if (!fn) {
        snprintf(err_buf, err_cap, "missing Metal function %s", name.UTF8String);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        snprintf(err_buf, err_cap, "pipeline %s failed: %s",
                 name.UTF8String, err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    return pso;
}

extern "C" int selkie_metal_roof_init(const char *source, uint64_t q_bytes,
                                        uint64_t *out_rec_mem, int *out_sm_like,
                                        char *err_buf, size_t err_cap) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            snprintf(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil");
            return -1;
        }
        if (![g_dev supportsFamily:MTLGPUFamilyMetal4]) {
            snprintf(err_buf, err_cap, "Metal device %s does not support Metal 4",
                     g_dev.name.UTF8String);
            g_dev = nil;
            return -6;
        }
        g_queue = [g_dev newCommandQueue];
        if (!g_queue) {
            snprintf(err_buf, err_cap, "newCommandQueue returned nil");
            return -2;
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:source];
        g_lib = [g_dev newLibraryWithSource:src options:nil error:&err];
        if (!g_lib) {
            snprintf(err_buf, err_cap, "newLibraryWithSource failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
            return -3;
        }
        g_noop = make_pso(@"selkie_roof_launch_noop", err_buf, err_cap);
        g_barrier = make_pso(@"selkie_roof_raw_barrier", err_buf, err_cap);
        g_stream = make_pso(@"selkie_roof_stream_rw", err_buf, err_cap);
        g_flush = make_pso(@"selkie_roof_flush", err_buf, err_cap);
        if (!g_noop || !g_barrier || !g_stream || !g_flush) return -4;

        g_src = [g_dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        g_dst = [g_dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        g_flush_buf = [g_dev newBufferWithLength:q_bytes / 4 options:MTLResourceStorageModeShared];
        g_checksum = [g_dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        g_sink = [g_dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        if (!g_src || !g_dst || !g_flush_buf || !g_checksum || !g_sink) {
            snprintf(err_buf, err_cap, "buffer allocation failed");
            return -5;
        }
        memset(g_src.contents, 0, q_bytes);
        memset(g_dst.contents, 0, q_bytes);
        memset(g_flush_buf.contents, 0, q_bytes / 4);
        memset(g_checksum.contents, 0, 4);
        memset(g_sink.contents, 0, 4);
        const uint32_t marker = 0x13579BDFu;
        memcpy(g_src.contents, &marker, 4);
        memcpy(g_flush_buf.contents, &marker, 4);
        if (out_rec_mem) *out_rec_mem = (uint64_t)g_dev.recommendedMaxWorkingSetSize;
        if (out_sm_like) *out_sm_like = 64;
        return 0;
    }
}

extern "C" int selkie_metal_roof_device_name(char *buf, size_t cap) {
    @autoreleasepool {
        if (!g_dev) return -1;
        snprintf(buf, cap, "%s", g_dev.name.UTF8String);
        return 0;
    }
}

static double encode_elapsed_us(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1.0;
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
}

extern "C" int selkie_metal_roof_warmup(uint32_t noop_iters, uint32_t grid_groups) {
    @autoreleasepool {
        uint64_t n_flush = (uint64_t)(g_flush_buf.length / 16);
        uint32_t one = 1;
        *(uint32_t *)g_sink.contents = 0;
        *(uint32_t *)g_checksum.contents = 0;
        // Stabilize GPU clocks across both memory-heavy and tiny single-TG launch paths.
        for (int r = 0; r < 6; ++r) {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_flush];
            [enc setBuffer:g_flush_buf offset:0 atIndex:0];
            [enc setBytes:&n_flush length:sizeof(n_flush) atIndex:1];
            [enc setBuffer:g_sink offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(grid_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            if (encode_elapsed_us(cb) < 0.0) return -1;
        }
        for (uint32_t r = 0; r < noop_iters; ++r) {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            for (uint32_t k = 1; k <= 8; ++k) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:g_noop];
                [enc setBuffer:g_checksum offset:0 atIndex:0];
                [enc setBytes:&k length:sizeof(k) atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            if (encode_elapsed_us(cb) < 0.0) return -2;
        }
        *(uint32_t *)g_sink.contents = 0;
        *(uint32_t *)g_checksum.contents = 0;
        return 0;
    }
}

extern "C" int selkie_metal_roof_run_row(uint32_t launches, uint32_t barriers,
                                           uint64_t read_bytes, uint64_t write_bytes,
                                           uint32_t grid_groups, double *out_us,
                                           uint32_t *out_checksum, uint32_t *out_sink,
                                           uint32_t *out_dst_first, uint32_t *out_dst_last) {
    @autoreleasepool {
        *(uint32_t *)g_checksum.contents = 0;
        if (read_bytes) {
            *(uint32_t *)g_sink.contents = 0;
            uint64_t n_flush = (uint64_t)(g_flush_buf.length / 16);
            id<MTLCommandBuffer> fcb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> fenc = [fcb computeCommandEncoder];
            [fenc setComputePipelineState:g_flush];
            [fenc setBuffer:g_flush_buf offset:0 atIndex:0];
            [fenc setBytes:&n_flush length:sizeof(n_flush) atIndex:1];
            [fenc setBuffer:g_sink offset:0 atIndex:2];
            [fenc dispatchThreadgroups:MTLSizeMake(grid_groups, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [fenc endEncoding];
            if (encode_elapsed_us(fcb) < 0.0) return -1;
        }
        double total_us = 0.0;
        if (read_bytes) {
            uint64_t nr = read_bytes / 32;
            uint64_t nw = write_bytes / 32;
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            for (uint32_t j = 0; j < 2; ++j) {
                uint32_t seed = 101u + j;
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:g_stream];
                [enc setBuffer:g_src offset:16ull * nr * j atIndex:0];
                [enc setBuffer:g_dst offset:16ull * nw * j atIndex:1];
                [enc setBytes:&nr length:sizeof(nr) atIndex:2];
                [enc setBytes:&nw length:sizeof(nw) atIndex:3];
                [enc setBuffer:g_checksum offset:0 atIndex:4];
                [enc setBytes:&seed length:sizeof(seed) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(grid_groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            total_us = encode_elapsed_us(cb);
            if (total_us < 0.0) return -2;
            if (out_dst_first) *out_dst_first = *(uint32_t *)g_dst.contents;
            if (out_dst_last) *out_dst_last = *(uint32_t *)((uint8_t *)g_dst.contents + write_bytes - 16);
        } else {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            for (uint32_t i = 1; i <= launches; ++i) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (barriers && i == launches) {
                    [enc setComputePipelineState:g_barrier];
                    [enc setBuffer:g_checksum offset:0 atIndex:0];
                    [enc setBytes:&barriers length:sizeof(barriers) atIndex:1];
                } else {
                    [enc setComputePipelineState:g_noop];
                    [enc setBuffer:g_checksum offset:0 atIndex:0];
                    [enc setBytes:&i length:sizeof(i) atIndex:1];
                }
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            total_us = encode_elapsed_us(cb);
            if (total_us < 0.0) return -3;
        }
        if (out_us) *out_us = total_us;
        if (out_checksum) *out_checksum = *(uint32_t *)g_checksum.contents;
        if (out_sink) *out_sink = *(uint32_t *)g_sink.contents;
        return 0;
    }
}

extern "C" int selkie_metal_roof_wipe_and_verify(void) {
    @autoreleasepool {
        id<MTLBuffer> bufs[] = {g_src, g_dst, g_flush_buf, g_checksum, g_sink};
        int ok = 1;
        for (int i = 0; i < 5; ++i) {
            if (!bufs[i]) continue;
            uint8_t *p = (uint8_t *)bufs[i].contents;
            size_t n = bufs[i].length;
            memset(p, 0, n);
            for (size_t k = 0; k < n; ++k) {
                if (p[k] != 0) {
                    ok = 0;
                    break;
                }
            }
        }
        g_src = nil; g_dst = nil; g_flush_buf = nil; g_checksum = nil; g_sink = nil;
        g_noop = nil; g_barrier = nil; g_stream = nil; g_flush = nil;
        g_lib = nil; g_queue = nil; g_dev = nil;
        return ok ? 0 : -1;
    }
}
"""


def _build_metal_roof_lib(tmpdir: Path):
    src = tmpdir / "roof_host.mm"
    out = tmpdir / "libroof_host.dylib"
    src.write_text(_METAL_ROOF_HOST_MM, encoding="utf-8")
    cmd = ["xcrun", "clang++", "-std=c++17", "-O3", "-fobjc-arc", "-shared",
           "-mmacosx-version-min=26.0", str(src), "-framework", "Metal",
           "-framework", "Foundation", "-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"Metal roof host build failed: {res.stderr[-2000:]}")
    return ct.CDLL(str(out))


def run_live_roof_smoke(*, l2_bytes: int = 32 << 20, repeats: int = 9, warmups: int = 6,
                        grid_groups: int = 320) -> dict:
    """Compile and run Metal 4 physical roof probes with pre-P0 warmup and wipe verification."""
    if sys.platform != "darwin":
        raise RuntimeError("live Metal 4 learning requires a Metal device on macOS")
    if repeats < 1 or warmups < 0 or grid_groups < 1:
        raise ValueError("invalid Metal roof parameters")
    plan = build_metal_roof_plan(l2_bytes)
    q = plan[-1].read_bytes
    start = time.monotonic_ns()
    with tempfile.TemporaryDirectory(prefix="selkie_m4_roof_") as td:
        compile_start = time.monotonic_ns()
        lib = _build_metal_roof_lib(Path(td))
        err = ct.create_string_buffer(2048)
        rec_mem = ct.c_uint64(0)
        sm_like = ct.c_int(0)
        wipe_rc = 0
        try:
            rc = lib.selkie_metal_roof_init(load_roof_probe_source().encode("utf-8"),
                                            ct.c_uint64(q), ct.byref(rec_mem),
                                            ct.byref(sm_like), err, len(err))
            if rc != 0:
                raise RuntimeError(f"Metal roof init failed ({rc}): {err.value.decode(errors='replace')}")
            compile_ms = (time.monotonic_ns() - compile_start) / 1e6
            name_buf = ct.create_string_buffer(256)
            lib.selkie_metal_roof_device_name(name_buf, len(name_buf))
            dev_name = name_buf.value.decode(errors="replace")
            # Stabilize GPU clocks and Metal command submission before measuring P0.
            if lib.selkie_metal_roof_warmup(ct.c_uint32(max(32, warmups * 6)), ct.c_uint32(grid_groups)) != 0:
                raise RuntimeError("Metal roof warmup failed")

            def expected_for(row: RoofProbeRow) -> int:
                if row.read_bytes:
                    return _MARKER ^ 101 ^ 102
                expected = 0
                for i in range(1, row.launches + 1):
                    if row.barriers and i == row.launches:
                        acc = 1 + (32 * row.barriers) % _THREADS
                        for _ in range(row.barriers):
                            acc = (acc * 1664525 + 1013904223) & 0xffffffff
                        expected ^= acc
                    else:
                        expected ^= i
                return expected

            def measure(row: RoofProbeRow) -> dict:
                expected = expected_for(row)
                nw = row.write_bytes // 32
                raw = []
                for i in range(-warmups, repeats):
                    out_us = ct.c_double(0.0)
                    chk = ct.c_uint32(0)
                    sink = ct.c_uint32(0)
                    dst_first = ct.c_uint32(0)
                    dst_last = ct.c_uint32(0)
                    rc = lib.selkie_metal_roof_run_row(
                        ct.c_uint32(row.launches), ct.c_uint32(row.barriers),
                        ct.c_uint64(row.read_bytes), ct.c_uint64(row.write_bytes),
                        ct.c_uint32(grid_groups), ct.byref(out_us), ct.byref(chk),
                        ct.byref(sink), ct.byref(dst_first), ct.byref(dst_last))
                    if rc != 0:
                        raise RuntimeError(f"Metal roof row {row.name} failed ({rc})")
                    if chk.value != expected:
                        raise RuntimeError(f"Metal roof {row.name} checksum mismatch: {chk.value:#x} != {expected:#x}")
                    if row.read_bytes and (sink.value != _MARKER or dst_first.value != 101
                                           or dst_last.value != (102 ^ (nw - 1))):
                        raise RuntimeError(f"Metal roof {row.name} flush or write mismatch")
                    if i >= 0:
                        raw.append(float(out_us.value))
                return dict(name=row.name, launches=row.launches, barriers=row.barriers,
                            read_bytes=row.read_bytes, write_bytes=row.write_bytes,
                            validation=row.validation, checksum=expected,
                            raw_us=tuple(raw), median_us=median(raw), **timing_quality(raw))

            roof_start = time.monotonic_ns()
            rows = [measure(row) for row in plan]
            # Re-prime the single-TG launch path after memory sweeps before anchor check.
            if lib.selkie_metal_roof_warmup(ct.c_uint32(max(32, warmups * 6)), ct.c_uint32(grid_groups)) != 0:
                raise RuntimeError("Metal roof anchor re-warmup failed")
            anchor = measure(plan[0])
            drift = 100.0 * (anchor["median_us"] / rows[0]["median_us"] - 1.0)
            roof_ms = (time.monotonic_ns() - roof_start) / 1e6
        finally:
            if lib.selkie_metal_roof_wipe_and_verify() != 0:
                raise TeardownWipeError("Metal roof byte-exact wipe verification failed")
    return dict(device=dev_name, recommended_max_working_set_bytes=int(rec_mem.value),
                l2_bytes=l2_bytes, compile_ms=compile_ms, roof_ms=roof_ms,
                total_ms=(time.monotonic_ns() - start) / 1e6,
                rows=rows[:5], validation=rows[5:], anchor_drift_pct=drift,
                wipe_verified=True, torch_loaded="torch" in sys.modules,
                mlx_loaded="mlx" in sys.modules)


def build_metal_roof_plan(l2_bytes: int) -> tuple[RoofProbeRow, ...]:
    return physical_roof_plan(l2_bytes)


def load_roof_probe_source() -> str:
    return Path(__file__).with_name("learn_probes.metal").read_text(encoding="utf-8")


def roof_probe_source_digest() -> str:
    return sha256(load_roof_probe_source().encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Metal4LibraryBundle:
    source_digest: str
    functions: tuple[str, ...] = ("selkie_roof_launch_noop", "selkie_roof_raw_barrier",
                                  "selkie_roof_stream_rw", "selkie_roof_flush")
    threads_per_threadgroup: int = 256

    @classmethod
    def roof(cls) -> Metal4LibraryBundle:
        return cls(roof_probe_source_digest())


class Metal4LearningBackend(BoundLearningBackend):
    backend = "metal4"
    format_name = "metallib"

    @property
    def probe_source_digest(self) -> str:
        return roof_probe_source_digest()

    def _require(self, binding):
        if binding is None and sys.platform != "darwin":
            raise RuntimeError("live Metal 4 learning requires a Metal device on macOS")
        return super()._require(binding)

    def compile_roof_library(self, device=None):
        """Build all pipelines from the same MTLLibrary on the caller's device."""
        library, error = self._require(device).newLibraryWithSource_options_error_(
            load_roof_probe_source(), None, None)
        if library is None:
            raise RuntimeError(f"Metal roof compilation failed: {error}")
        pipelines = {}
        for name in Metal4LibraryBundle.roof().functions:
            fn = library.newFunctionWithName_(name)
            pipeline, error = device.newComputePipelineStateWithFunction_error_(fn, None)
            if pipeline is None:
                raise RuntimeError(f"Metal pipeline {name} failed: {error}")
            pipelines[name] = pipeline
        return library, pipelines


def open_learning_backend(target="auto", **bindings) -> Metal4LearningBackend | None:
    """Return a Metal 4 learning backend on macOS without importing MLX, or None otherwise."""
    if sys.platform != "darwin":
        return None
    try:
        from .build_ext import metal4_ext_available
        if not metal4_ext_available():
            return None
        return Metal4LearningBackend(**bindings)
    except (ImportError, OSError, RuntimeError):
        return None
