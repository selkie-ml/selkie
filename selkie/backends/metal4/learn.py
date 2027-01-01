"""One Metal library for all physical learning probes."""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import ctypes as ct
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

from ...counters import timing_quality
from ...learn_math import digest_json
from ...runtime.learn_artifacts import BoundLearningBackend, RoofProbeRow, physical_roof_plan
from ...runtime.learn_contracts import LiveIdentity
from ...target import HARDWARE_PROFILES, LearnKey, SkuFingerprint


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
#include <dispatch/dispatch.h>

static id<MTLDevice> g_dev = nil;
static id<MTL4Compiler> g_compiler = nil;
static id<MTL4CommandQueue> g_queue = nil;
static id<MTL4CommandAllocator> g_alloc = nil;
static id<MTL4CommandBuffer> g_cb = nil;
static id<MTL4CounterHeap> g_heap = nil;
static id<MTL4ArgumentTable> g_tables[32];
static id<MTLResidencySet> g_res = nil;
static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_noop, g_barrier, g_stream, g_flush;
static id<MTLBuffer> g_src, g_dst, g_flush_buf, g_checksum, g_sink, g_params;
static dispatch_semaphore_t g_pending;
static bool g_attached = false;

static id<MTLComputePipelineState> make_pso(NSString *name, char *err_buf, size_t err_cap) {
    auto fn = [MTL4LibraryFunctionDescriptor new];
    fn.library = g_lib;
    fn.name = name;
    auto desc = [MTL4ComputePipelineDescriptor new];
    desc.computeFunctionDescriptor = fn;
    desc.requiredThreadsPerThreadgroup = MTLSizeMake(256, 1, 1);
    desc.supportIndirectCommandBuffers = MTL4IndirectCommandBufferSupportStateDisabled;
    NSError *err = nil;
    auto pso = [g_compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&err];
    if (!pso) snprintf(err_buf, err_cap, "pipeline %s failed: %s", name.UTF8String,
                       err ? err.localizedDescription.UTF8String : "unknown");
    return pso;
}

extern "C" int selkie_metal_roof_init(const char *source, uint64_t q_bytes,
                                      uint64_t *out_rec_mem, int *out_sm_like,
                                      char *err_buf, size_t err_cap) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev || ![g_dev supportsFamily:MTLGPUFamilyMetal4]) {
            snprintf(err_buf, err_cap, "Metal 4 device unavailable");
            return -1;
        }
        NSError *err = nil;
        g_queue = [g_dev newMTL4CommandQueue];
        g_alloc = [g_dev newCommandAllocator];
        g_cb = [g_dev newCommandBuffer];
        g_compiler = [g_dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        auto hd = [MTL4CounterHeapDescriptor new];
        hd.type = MTL4CounterHeapTypeTimestamp;
        hd.count = 2;
        g_heap = [g_dev newCounterHeapWithDescriptor:hd error:&err];
        g_res = [g_dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        if (!g_queue || !g_alloc || !g_cb || !g_compiler || !g_heap || !g_res ||
            !([g_dev queryTimestampFrequency] > 0)) {
            snprintf(err_buf, err_cap, "Metal 4 queue, compiler or timestamp heap unavailable");
            return -2;
        }
        auto ld = [MTL4LibraryDescriptor new];
        ld.source = [NSString stringWithUTF8String:source];
        auto options = [MTLCompileOptions new];
        options.languageVersion = static_cast<MTLLanguageVersion>(4u << 16);
        options.mathMode = MTLMathModeSafe;
        ld.options = options;
        g_lib = [g_compiler newLibraryWithDescriptor:ld error:&err];
        if (!g_lib) {
            snprintf(err_buf, err_cap, "Metal 4 library failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
            return -3;
        }
        g_noop = make_pso(@"selkie_roof_launch_noop", err_buf, err_cap);
        g_barrier = make_pso(@"selkie_roof_raw_barrier", err_buf, err_cap);
        g_stream = make_pso(@"selkie_roof_stream_rw", err_buf, err_cap);
        g_flush = make_pso(@"selkie_roof_flush", err_buf, err_cap);
        if (!g_noop || !g_barrier || !g_stream || !g_flush) return -4;
        [g_res addAllocation:g_noop];
        [g_res addAllocation:g_barrier];
        [g_res addAllocation:g_stream];
        [g_res addAllocation:g_flush];

        g_src = [g_dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        g_dst = [g_dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        g_flush_buf = [g_dev newBufferWithLength:q_bytes / 4 options:MTLResourceStorageModeShared];
        g_checksum = [g_dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        g_sink = [g_dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
        g_params = [g_dev newBufferWithLength:32 * 3 * 256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufs[] = {g_src, g_dst, g_flush_buf, g_checksum, g_sink, g_params};
        for (auto buf : bufs) {
            if (!buf || !buf.contents || !buf.gpuAddress) return -5;
            memset(buf.contents, 0, buf.length);
            [g_res addAllocation:buf];
        }
        auto td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 6;
        td.initializeBindings = YES;
        for (int i = 0; i < 32; ++i) {
            g_tables[i] = [g_dev newArgumentTableWithDescriptor:td error:&err];
            if (!g_tables[i]) return -6;
        }
        [g_res commit];
        [g_res requestResidency];
        [g_queue addResidencySet:g_res];
        g_attached = true;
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

// Each dispatch owns a table and aligned constant slots until commit feedback.
template<class T>
static uint64_t scalar(unsigned dispatch, unsigned slot, T value) {
    size_t offset = (3 * dispatch + slot) * 256;
    memcpy((uint8_t *)g_params.contents + offset, &value, sizeof(T));
    return g_params.gpuAddress + offset;
}

static bool drain() {
    if (!g_pending) return true;
    if (dispatch_semaphore_wait(g_pending, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) return false;
    g_pending = nil;
    return true;
}

static double run(uint32_t count, uint32_t barriers, uint64_t nr, uint64_t nw,
                  uint32_t groups, bool flush) {
    if (!count || count > 32 || g_pending) return -1.;
    [g_alloc reset];
    [g_cb beginCommandBufferWithAllocator:g_alloc];
    [g_cb writeTimestampIntoHeap:g_heap atIndex:0];
    id<MTL4ComputeCommandEncoder> enc = [g_cb computeCommandEncoder];
    if (!enc) { [g_cb endCommandBuffer]; return -1.; }
    for (uint32_t i = 0; i < count; ++i) {
        auto table = g_tables[i];
        if (flush) {
            [enc setComputePipelineState:g_flush];
            [table setAddress:g_flush_buf.gpuAddress atIndex:0];
            [table setAddress:scalar(i, 0, uint64_t(g_flush_buf.length / 16)) atIndex:1];
            [table setAddress:g_sink.gpuAddress atIndex:2];
        } else if (nr) {
            [enc setComputePipelineState:g_stream];
            [table setAddress:g_src.gpuAddress + 16 * nr * i atIndex:0];
            [table setAddress:g_dst.gpuAddress + 16 * nw * i atIndex:1];
            [table setAddress:scalar(i, 0, nr) atIndex:2];
            [table setAddress:scalar(i, 1, nw) atIndex:3];
            [table setAddress:g_checksum.gpuAddress atIndex:4];
            [table setAddress:scalar(i, 2, 101u + i) atIndex:5];
        } else {
            bool last = barriers && i + 1 == count;
            [enc setComputePipelineState:(last ? g_barrier : g_noop)];
            [table setAddress:g_checksum.gpuAddress atIndex:0];
            [table setAddress:scalar(i, 0, last ? barriers : i + 1) atIndex:1];
        }
        [enc setArgumentTable:table];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [enc endEncoding];
    [g_cb writeTimestampIntoHeap:g_heap atIndex:1];
    [g_cb endCommandBuffer];
    auto done = dispatch_semaphore_create(0);
    auto options = [MTL4CommitOptions new];
    if (!done || !options) return -1.;
    __block BOOL failed = YES;
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
        failed = info.error != nil;
        dispatch_semaphore_signal(done);
    }];
    g_pending = done;
    id<MTL4CommandBuffer> __unsafe_unretained submitted = g_cb;
    [g_queue commit:&submitted count:1 options:options];
    if (!drain() || failed) return -1.;
    auto raw = [g_heap resolveCounterRange:NSMakeRange(0, 2)];
    auto pair = static_cast<const MTL4TimestampHeapEntry *>(raw.bytes);
    if (raw.length < 2 * sizeof(*pair) || pair[1].timestamp == UINT64_MAX ||
        pair[1].timestamp <= pair[0].timestamp) return -1.;
    return 1e6 * (pair[1].timestamp - pair[0].timestamp) / [g_dev queryTimestampFrequency];
}

extern "C" int selkie_metal_roof_warmup(uint32_t noop_iters, uint32_t grid_groups) {
    @autoreleasepool {
        *(uint32_t *)g_sink.contents = 0;
        *(uint32_t *)g_checksum.contents = 0;
        // Saturate the full grid, then switch to the exact P0 dispatch pattern.
        for (int i = 0; i < 8; ++i)
            if (run(16, 0, 0, 0, grid_groups, true) < 0.) return -1;
        for (uint32_t i = 0; i < noop_iters; ++i)
            if (run(8, 0, 0, 0, 1, false) < 0.) return -2;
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
            if (run(1, 0, 0, 0, grid_groups, true) < 0.) return -1;
        }
        *out_us = run(launches, barriers, read_bytes / 32, write_bytes / 32,
                      read_bytes ? grid_groups : 1, false);
        if (*out_us < 0.) return -2;
        if (read_bytes) {
            *out_dst_first = *(uint32_t *)g_dst.contents;
            *out_dst_last = *(uint32_t *)((uint8_t *)g_dst.contents + write_bytes - 16);
        }
        *out_checksum = *(uint32_t *)g_checksum.contents;
        *out_sink = *(uint32_t *)g_sink.contents;
        return 0;
    }
}

extern "C" int selkie_metal_roof_wipe_and_verify(void) {
    @autoreleasepool {
        @try {
            if (!drain()) return -2;
            id<MTLBuffer> bufs[] = {g_src, g_dst, g_flush_buf, g_checksum, g_sink, g_params};
            int ok = 1;
            for (auto buf : bufs) {
                if (!buf) continue;
                if (!buf.contents) { ok = 0; continue; }
                const size_t length = buf.length;
                memset(buf.contents, 0, length);
                volatile const uint8_t *p = (volatile const uint8_t *)buf.contents;
                for (size_t k = 0; k < length; ++k) {
                    if (p[k]) { ok = 0; break; }
                }
            }
            if (g_attached) {
                [g_queue removeResidencySet:g_res];
                [g_res endResidency];
                [g_res removeAllAllocations];
                [g_res commit];
                g_attached = false;
            }
            for (int i = 0; i < 32; ++i) g_tables[i] = nil;
            g_src = nil; g_dst = nil; g_flush_buf = nil; g_checksum = nil; g_sink = nil; g_params = nil;
            g_noop = nil; g_barrier = nil; g_stream = nil; g_flush = nil;
            g_heap = nil; g_alloc = nil; g_cb = nil; g_res = nil; g_compiler = nil;
            g_lib = nil; g_queue = nil; g_dev = nil;
            return ok ? 0 : -1;
        } @catch (NSException *exc) {
            return -3;
        }
    }
}
"""


def _build_metal_roof_lib(tmpdir: Path):
    src = tmpdir / "roof_host.mm"
    out = tmpdir / "libroof_host.dylib"
    src.write_text(_METAL_ROOF_HOST_MM, encoding="utf-8")
    cmd = ["xcrun", "clang++", "-std=c++17", "-O3", "-fobjc-arc", "-fblocks", "-fobjc-arc-exceptions", "-shared",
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
            try:
                wipe_rc = lib.selkie_metal_roof_wipe_and_verify()
            except Exception as exc:
                raise TeardownWipeError("Metal roof wipe readback failed") from exc
            if wipe_rc != 0:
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


def _live_identity(info) -> LiveIdentity:
    """Bind a unique Apple GPU catalog geometry to the local registry and toolchain."""
    from ...hw_detect import detect_hardware

    if not info["supports_metal4"] or not info["registry_id"] or info.get("quarantined"):
        raise ValueError("no available Metal 4 device")
    cores, ram = info.get("gpu_core_count"), info.get("ram_bytes")
    if not cores or not ram:
        host = detect_hardware("apple_silicon")
        if host.detection_failed or not host.memory_gib or host.raw_name != info["name"]:
            raise ValueError("unverified Apple device geometry")
        cores, ram = host.compute_units, round(host.memory_gib * (1 << 30))
    name = info["name"].lower().removeprefix("apple ").replace(" ", "_")
    profile = HARDWARE_PROFILES[f"{name}_{cores}c"]
    if (profile.key.arch == "apple10") != bool(info["supports_apple10"]):
        raise ValueError("Metal architecture mismatch")

    def query(*args):
        return subprocess.check_output(args, text=True, timeout=5).strip()

    build = query("/usr/bin/sw_vers", "-buildVersion")
    sdk = query("xcrun", "--show-sdk-version")
    compiler = query("xcrun", "clang++", "--version").splitlines()[0]
    device = replace(profile.key, backend="metal4", device_uuid=str(info["registry_id"]),
                     os_build=build, driver="Metal-" + build, runtime="Metal4", sdk=sdk,
                     compiler=compiler, flags=("metal4.0", "math-safe", "-O3"))
    profile = replace(profile, key=device, ram_bytes=ram)
    sku = SkuFingerprint.from_target_profile(profile)
    try:
        release = version("selkie-ml")
    except PackageNotFoundError:
        release = "0.3.1"
    key = LearnKey.from_live(sku, device, selkie_version=release, driver_version=device.driver,
                             toolchain_digest=digest_json((compiler, sdk)), ram_bytes=ram,
                             topology_digest=digest_json((device.device_uuid, device.dies, device.partition)),
                             probe_source_digest=roof_probe_source_digest())
    return LiveIdentity(key, profile, sku)


def open_learning_backend(target="auto", **bindings) -> Metal4LearningBackend | None:
    """Return a Metal 4 learning backend on macOS without importing MLX, or None otherwise."""
    if sys.platform != "darwin":
        return None
    try:
        from .build_ext import load_metal4_ext, metal4_ext_available
        if not metal4_ext_available():
            return None
        if bindings.get("identity") is None:
            bindings["identity"] = _live_identity(load_metal4_ext().device_info())
        if not isinstance(bindings["identity"], LiveIdentity):
            return None
        return Metal4LearningBackend(**bindings)
    except (ImportError, OSError, RuntimeError, ValueError, LookupError, subprocess.SubprocessError):
        return None
