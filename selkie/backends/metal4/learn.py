"""One Metal library for all physical learning probes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from dataclasses import dataclass, replace
from functools import cached_property
from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import threading
import time

from ...counters import timing_quality
from ...learn_math import digest_json
from ...runtime.learn_artifacts import BoundLearningBackend, RoofProbeRow, physical_roof_plan
from ...runtime.learn_contracts import (CHANNELS, BatchTimingV1, LaunchDiagnosticsV1, LearningCapabilities,
                                       LiveIdentity, RoofPacket, SafetyProof)
from ...runtime.learn_registry import translation_hooks
from ...target import HARDWARE_PROFILES, CounterSample, LearnKey, SkuFingerprint, TargetProfile
from .counter_capture import (process_usage_interval, process_usage_v6,
                              sample_apple_silicon_telemetry, timestamp_us)


discover_translation_provider, attach_translation_sidecar = translation_hooks(__package__)


_MARKER = 0x13579BDF


class TeardownWipeError(RuntimeError):
    """Raised when Metal scratch buffers fail byte-exact wipe verification."""


_HOST_SRC = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cmath>
#include <time.h>
#include <unistd.h>
#include <libproc.h>
#include <sys/resource.h>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>

static id<MTLDevice> g_dev = nil;
static id<MTL4Compiler> g_compiler = nil;
static id<MTL4CommandQueue> g_queue = nil;
static id<MTL4CommandAllocator> g_alloc = nil;
static id<MTL4CommandBuffer> g_cb = nil;
static id<MTL4CounterHeap> g_heap = nil;
static NSMutableArray<id<MTL4ArgumentTable>> *g_tables;
static uint64_t g_last_end;

extern "C" int selkie_process_usage_v6(uint64_t *instructions, uint64_t *cycles, uint64_t *energy_nj) {
    struct rusage_info_v6 info = {};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V6, reinterpret_cast<rusage_info_t *>(&info))) return -1;
    *instructions = info.ri_instructions;
    *cycles = info.ri_cycles;
    *energy_nj = info.ri_energy_nj;
    return 0;
}
static id<MTLResidencySet> g_res = nil;
static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_noop, g_stream, g_flush;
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
                                      uint64_t flush_bytes, uint32_t dispatch_capacity,
                                      uint64_t registry_id, uint64_t *out_rec_mem,
                                      char *err_buf, size_t err_cap) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!dispatch_capacity || !g_dev || g_dev.registryID != registry_id || ![g_dev supportsFamily:MTLGPUFamilyMetal4]) {
            snprintf(err_buf, err_cap, "Metal 4 device unavailable");
            return -1;
        }
        NSError *err = nil;
        g_queue = [g_dev newMTL4CommandQueue];
        g_alloc = [g_dev newCommandAllocator];
        g_cb = [g_dev newCommandBuffer];
        g_compiler = [g_dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        g_res = [g_dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        if (!g_queue || !g_alloc || !g_cb || !g_compiler || !g_res ||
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
        g_stream = make_pso(@"selkie_roof_stream_rw", err_buf, err_cap);
        g_flush = make_pso(@"selkie_roof_flush", err_buf, err_cap);
        if (!g_noop || !g_stream || !g_flush) return -4;
        [g_res addAllocation:g_noop];
        [g_res addAllocation:g_stream];
        [g_res addAllocation:g_flush];

        g_src = [g_dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        g_dst = [g_dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
        g_flush_buf = [g_dev newBufferWithLength:flush_bytes options:MTLResourceStorageModeShared];
        g_checksum = [g_dev newBufferWithLength:4ull * dispatch_capacity options:MTLResourceStorageModeShared];
        g_sink = [g_dev newBufferWithLength:4ull * dispatch_capacity options:MTLResourceStorageModeShared];
        g_params = [g_dev newBufferWithLength:dispatch_capacity * 3ull * 256 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufs[] = {g_src, g_dst, g_flush_buf, g_checksum, g_sink, g_params};
        for (auto buf : bufs) {
            if (!buf || !buf.contents || !buf.gpuAddress) return -5;
            memset(buf.contents, 0, buf.length);
            [g_res addAllocation:buf];
        }
        auto td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 6;
        td.initializeBindings = YES;
        g_tables = [NSMutableArray arrayWithCapacity:dispatch_capacity];
        for (unsigned i = 0; i < dispatch_capacity; ++i) {
            auto table = [g_dev newArgumentTableWithDescriptor:td error:&err];
            if (!table) return -6;
            [g_tables addObject:table];
        }
        [g_res commit];
        [g_res requestResidency];
        [g_queue addResidencySet:g_res];
        g_attached = true;
        const uint32_t marker = 0x13579BDFu;
        memcpy(g_src.contents, &marker, 4);
        memcpy(g_flush_buf.contents, &marker, 4);
        if (out_rec_mem) *out_rec_mem = (uint64_t)g_dev.recommendedMaxWorkingSetSize;
        g_last_end = 0;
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
    size_t offset = (3ull * dispatch + slot) * 256;
    memcpy((uint8_t *)g_params.contents + offset, &value, sizeof(T));
    return g_params.gpuAddress + offset;
}

// Python holds the exclusive lease from initialization through verified teardown.
// A timeout leaves the full lease quarantined until the feedback handler signals.
static bool drain(dispatch_time_t deadline) {
    if (!g_pending) return true;
    if (dispatch_semaphore_wait(g_pending, deadline)) return false;
    g_pending = nil;
    return true;
}

static int submit(uint64_t deadline_ns, uint64_t *commit_ns = nullptr) {
    [g_cb endCommandBuffer];
    auto done = dispatch_semaphore_create(0);
    auto options = [MTL4CommitOptions new];
    if (!done || !options) return -1;
    __block BOOL failed = YES;
    [options addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
        failed = !info || info.error != nil;
        dispatch_semaphore_signal(done);
    }];
    id<MTL4CommandBuffer> __unsafe_unretained submitted = g_cb;
    uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    if (now >= deadline_ns) return -10;
    auto deadline = dispatch_time(DISPATCH_TIME_NOW, deadline_ns - now);
    g_pending = done;
    uint64_t start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    [g_queue commit:&submitted count:1 options:options];
    uint64_t end = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    if (!drain(deadline) || clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) >= deadline_ns) return -10;
    if (failed || end <= start) return -2;
    if (commit_ns) *commit_ns = end - start;
    return 0;
}

struct Window {
    uint32_t launches, barriers, inner_rows, split;
    uint64_t read_bytes, write_bytes, start_ticks, end_ticks;
};

static bool encode(const Window &w, unsigned groups, unsigned first_word,
                   unsigned &dispatch, bool flush = false) {
    auto enc = [g_cb computeCommandEncoder];
    if (!enc) return false;
    [enc barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageDispatch
               visibilityOptions:MTL4VisibilityOptionDevice];
    for (unsigned row = 0; row < w.inner_rows; ++row) {
        if (row && row == w.split) {
            [enc endEncoding];
            enc = [g_cb computeCommandEncoder];
            if (!enc) return false;
            [enc barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
        }
        for (unsigned i = 0; i < w.launches; ++i, ++dispatch) {
            const uint64_t offset = 4ull * (first_word + row * w.launches + i);
            auto table = g_tables[dispatch];
            if (flush) {
                [enc setComputePipelineState:g_flush];
                [table setAddress:g_flush_buf.gpuAddress atIndex:0];
                [table setAddress:scalar(dispatch, 0, uint64_t(g_flush_buf.length / 16)) atIndex:1];
                [table setAddress:g_sink.gpuAddress + offset atIndex:2];
            } else if (w.read_bytes) {
                const uint64_t nr = w.read_bytes / 32, nw = w.write_bytes / 32;
                [enc setComputePipelineState:g_stream];
                [table setAddress:g_src.gpuAddress + 16 * nr * i atIndex:0];
                [table setAddress:g_dst.gpuAddress + 16 * nw * i atIndex:1];
                [table setAddress:scalar(dispatch, 0, nr) atIndex:2];
                [table setAddress:scalar(dispatch, 1, nw) atIndex:3];
                [table setAddress:g_checksum.gpuAddress + offset atIndex:4];
                [table setAddress:scalar(dispatch, 2, 101u + i) atIndex:5];
            } else {
                const auto output = g_checksum.gpuAddress + offset;
                auto input = g_src.gpuAddress;
                if (w.barriers && i) {
                    [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
                    input = output - sizeof(uint32_t);
                }
                [enc setComputePipelineState:g_noop];
                [table setAddress:output atIndex:0];
                [table setAddress:scalar(dispatch, 0, i + 1) atIndex:1];
                [table setAddress:input atIndex:2];
            }
            [enc setArgumentTable:table];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                  threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    [enc endEncoding];
    return true;
}

extern "C" int selkie_metal_roof_run_batch(Window *windows, uint32_t measured_windows,
        uint32_t groups, uint64_t budget_ns, uint32_t *checksums, uint32_t *sinks,
        uint32_t *dst_first, uint32_t *dst_last, double *frequency_hz) {
    @autoreleasepool {
        const auto deadline_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) + budget_ns;
        if (g_pending || !windows || !measured_windows || !groups) return -1;
        // One cold row per submission so the host can verify both endpoints before reuse.
        uint64_t count = 1, bytes = 0;
        for (unsigned j = 0; j < measured_windows; ++j) {
            auto &w = windows[j];
            if (!w.inner_rows || !w.launches || (w.barriers && w.barriers != w.launches - 1)) return -2;
            if (w.read_bytes || w.write_bytes) {
                if (bytes || w.inner_rows != 1 || w.launches != 2 || w.barriers ||
                    !w.read_bytes || !w.write_bytes || w.read_bytes % 32 || w.write_bytes % 32 ||
                    w.read_bytes > g_src.length || w.write_bytes > g_dst.length) return -2;
                bytes = w.write_bytes;
                ++count;
            }
            count += uint64_t(w.launches) * w.inner_rows;
            if (count > g_tables.count) return -2;
        }
        *frequency_hz = [g_dev queryTimestampFrequency];
        if (!std::isfinite(*frequency_hz) || *frequency_hz <= 0) return -3;
        // Fresh storage prevents an unwritten entry from resolving to an old timestamp.
        auto hd = [MTL4CounterHeapDescriptor new];
        hd.type = MTL4CounterHeapTypeTimestamp;
        hd.count = 2 * measured_windows;
        NSError *error = nil;
        g_heap = [g_dev newCounterHeapWithDescriptor:hd error:&error];
        if (!g_heap) return -3;
        memset(g_checksum.contents, 0, g_checksum.length);
        memset(g_sink.contents, 0, g_sink.length);
        if (bytes) {
            memset(g_dst.contents, 0, 4);
            memset((uint8_t *)g_dst.contents + bytes - 16, 0, 4);
        }
        [g_alloc reset];
        [g_cb beginCommandBufferWithAllocator:g_alloc];
        unsigned dispatch = 0, word = 0;
        Window warm = {1, 0, 1, 0, 0, 0, 0, 0};
        // Separate full-grid GPU prelude and cold eviction, both outside the markers.
        if (!encode(warm, groups, count - 1, dispatch, true)) return -4;
        for (unsigned j = 0; j < measured_windows; ++j) {
            auto &w = windows[j];
            if (w.read_bytes && !encode(warm, groups, word, dispatch, true)) return -4;
            [g_cb writeTimestampIntoHeap:g_heap atIndex:2*j];
            if (!encode(w, w.read_bytes ? groups : 1, word, dispatch)) return -4;
            [g_cb writeTimestampIntoHeap:g_heap atIndex:2*j+1];
            word += w.inner_rows * w.launches;
        }
        int rc = submit(deadline_ns);
        if (rc) return rc;
        auto raw = [g_heap resolveCounterRange:NSMakeRange(0, hd.count)];
        auto ticks = static_cast<const MTL4TimestampHeapEntry *>(raw.bytes);
        if (!ticks || raw.length < hd.count * sizeof(*ticks)) return -5;
        for (unsigned j = 0; j < measured_windows; ++j) {
            auto &w = windows[j];
            w.start_ticks = ticks[2*j].timestamp;
            w.end_ticks = ticks[2*j+1].timestamp;
            if (w.start_ticks <= g_last_end || w.end_ticks == UINT64_MAX ||
                w.end_ticks <= w.start_ticks) return -6;
            g_last_end = w.end_ticks;
        }
        if (((uint32_t *)g_sink.contents)[count-1] != 0x13579BDFu) return -7;
        if (checksums) memcpy(checksums, g_checksum.contents, 4ull * word);
        if (sinks) memcpy(sinks, g_sink.contents, 4ull * word);
        if (bytes) {
            memcpy(dst_first, g_dst.contents, 4);
            memcpy(dst_last, (uint8_t *)g_dst.contents + bytes - 16, 4);
        }
        return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) < deadline_ns ? 0 : -10;
    }
}

extern "C" int selkie_metal_direct_launch(uint32_t launches, uint64_t budget_ns,
                                          uint64_t *total_ns, uint64_t *timer_ns) {
    @autoreleasepool {
        const auto deadline_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) + budget_ns;
        if (!launches || g_pending) return -1;
        *total_ns = *timer_ns = 0;
        for (unsigned i = 0; i < launches; ++i) {
            [g_alloc reset];
            [g_cb beginCommandBufferWithAllocator:g_alloc];
            *(uint32_t *)g_checksum.contents = 0;
            unsigned dispatch = 0;
            Window one = {1, 0, 1, 0, 0, 0, 0, 0};
            if (!encode(one, 1, 0, dispatch)) return -4;
            uint64_t ns;
            int rc = submit(deadline_ns, &ns);
            if (rc) return rc;
            if (*(uint32_t *)g_checksum.contents != 0x13579BDFu + 1) return -7;
            *total_ns += ns;
            auto start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            *timer_ns += clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
        }
        return 0;
    }
}

extern "C" int selkie_metal_roof_run_row(uint32_t launches, uint32_t barriers,
        uint64_t read_bytes, uint64_t write_bytes, uint32_t groups, double *us,
        uint32_t *checksum, uint32_t *sink, uint32_t *first, uint32_t *last) {
    Window w = {launches, barriers, 1, 0, read_bytes, write_bytes, 0, 0};
    double hz;
    int rc = selkie_metal_roof_run_batch(&w, 1, groups, NSEC_PER_SEC, nullptr, nullptr, first, last, &hz);
    if (rc) return rc;
    // Preserve the single-word ABI for callers outside the batch runner.
    *checksum = 0;
    for (unsigned i = 0; i < launches; ++i)
        *checksum ^= static_cast<const uint32_t *>(g_checksum.contents)[i];
    *sink = *static_cast<const uint32_t *>(g_sink.contents);
    *us = (w.end_ticks - w.start_ticks) * 1e6 / hz;
    return 0;
}

extern "C" int selkie_metal_roof_run(uint32_t launches, uint32_t barriers,
        uint64_t read_bytes, uint64_t write_bytes, uint32_t groups, double *us,
        uint32_t *checksum, uint32_t *sink, uint32_t *first, uint32_t *last) {
    return selkie_metal_roof_run_row(launches, barriers, read_bytes, write_bytes, groups,
                                     us, checksum, sink, first, last);
}

extern "C" int selkie_metal_roof_wipe_and_verify(void) {
    @autoreleasepool {
        @try {
            if (!drain(DISPATCH_TIME_NOW)) return -2;
            id<MTLBuffer> bufs[] = {g_src, g_dst, g_flush_buf, g_checksum, g_sink, g_params};
            int ok = 1;
            for (auto buf : bufs) {
                if (!buf) continue;
                if (!buf.contents) { ok = 0; continue; }
                const size_t length = buf.length;
                memset(buf.contents, 0, length);
                volatile const uint64_t *words = (volatile const uint64_t *)buf.contents;
                for (size_t k = 0; k < length / 8; ++k)
                    if (words[k]) { ok = 0; break; }
                volatile const uint8_t *p = (volatile const uint8_t *)buf.contents;
                for (size_t k = length - length % 8; k < length; ++k)
                    if (p[k]) { ok = 0; break; }
            }
            if (g_attached) {
                [g_queue removeResidencySet:g_res];
                [g_res endResidency];
                [g_res removeAllAllocations];
                [g_res commit];
                g_attached = false;
            }
            g_tables = nil;
            g_src = nil; g_dst = nil; g_flush_buf = nil; g_checksum = nil; g_sink = nil; g_params = nil;
            g_noop = nil; g_stream = nil; g_flush = nil;
            g_heap = nil; g_alloc = nil; g_cb = nil; g_res = nil; g_compiler = nil;
            g_lib = nil; g_queue = nil; g_dev = nil;
            return ok ? 0 : -1;
        } @catch (NSException *exc) {
            return -3;
        }
    }
}
"""


_METAL_ROOF_HOST_MM = _HOST_SRC


def _build_metal_roof_lib(tmpdir: Path, timeout=120.):
    src = tmpdir / "roof_host.mm"
    out = tmpdir / "libroof_host.dylib"
    src.write_text(_HOST_SRC, encoding="utf-8")
    cmd = ["xcrun", "clang++", "-std=c++17", "-O3", "-fobjc-arc", "-fblocks", "-fobjc-arc-exceptions",
           "-dynamiclib", "-Wall", "-Wextra", "-Werror",
           "-mmacosx-version-min=26.0", str(src), "-framework", "Metal",
           "-framework", "Foundation", "-o", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"Metal roof host build failed: {res.stderr[-2000:]}")
    return ct.CDLL(str(out))


_INNER_ROWS = 64
_LIVE_INNER_ROWS = 192
_MAX_CONVERGENCE_PCT = 3.
_MAX_SLOPE_IQR = .05
_HOLDOUT_LAUNCHES = 24
_WARMUPS = 3
_REPEATS = 15
_BLOCKS = 3
_LEASE = threading.Lock()
_QUARANTINE = []


@dataclass(frozen=True)
class BatchWindow:
    row: RoofProbeRow
    inner_rows: int
    split: int = 0


@dataclass(frozen=True)
class WindowResult:
    start_ticks: int
    end_ticks: int
    frequency_hz: float
    checksums: tuple[int, ...]
    sinks: tuple[int, ...]
    dst_first: int = 0
    dst_last: int = 0


class _NativeWindow(ct.Structure):
    _fields_ = [(k, ct.c_uint32) for k in ("launches", "barriers", "inner_rows", "split")] + [
        (k, ct.c_uint64) for k in ("read_bytes", "write_bytes", "start_ticks", "end_ticks")]


def batch_storage(windows):
    # One full-grid prelude, plus a disjoint eviction for each cold sample.
    dispatch_capacity = 1 + sum(w.inner_rows * (w.row.launches + bool(w.row.read_bytes)) for w in windows)
    return dict(timestamp_entries=2 * len(windows), dispatch_capacity=dispatch_capacity,
                parameter_bytes=dispatch_capacity * 3 * 256)


def _remaining(deadline_ns, clock):
    remaining = deadline_ns - clock()
    if remaining <= 0:
        raise TimeoutError("Metal calibration deadline expired")
    return remaining


def _check_native(rc):
    if rc == -10:
        raise TimeoutError("Metal command deadline expired")
    if rc:
        raise RuntimeError(f"Metal measurement failed ({rc})")


class _NativeRunner:
    def __init__(self, lib, groups, clock):
        self.lib, self.groups, self.clock = lib, groups, clock

    def batch(self, windows, *, deadline_ns):
        native = (_NativeWindow * len(windows))(*(
            _NativeWindow(w.row.launches, w.row.barriers, w.inner_rows, w.split,
                          w.row.read_bytes, w.row.write_bytes) for w in windows))
        words = ct.c_uint32 * sum(w.inner_rows * w.row.launches for w in windows)
        checksums, sinks = words(), words()
        first, last, hz = ct.c_uint32(), ct.c_uint32(), ct.c_double()
        _check_native(self.lib.selkie_metal_roof_run_batch(
            native, len(windows), self.groups, ct.c_uint64(_remaining(deadline_ns, self.clock)),
            checksums, sinks, ct.byref(first), ct.byref(last), ct.byref(hz)))
        results, offset = [], 0
        for w in native:
            stop = offset + w.inner_rows * w.launches
            results.append(WindowResult(w.start_ticks, w.end_ticks, hz.value,
                                        tuple(checksums[offset:stop]), tuple(sinks[offset:stop]),
                                        first.value, last.value))
            offset = stop
        return results

    def direct(self, launches, *, deadline_ns):
        elapsed, overhead = ct.c_uint64(), ct.c_uint64()
        _check_native(self.lib.selkie_metal_direct_launch(
            launches, ct.c_uint64(_remaining(deadline_ns, self.clock)), ct.byref(elapsed), ct.byref(overhead)))
        return elapsed.value / 1000., overhead.value / 1000.


def _finish_pending_wipe(lib):
    """Reap timed-out work only after feedback, retaining failed resources in quarantine."""
    while True:
        with _LEASE:
            rc = lib.selkie_metal_roof_wipe_and_verify()
            if rc != -2:
                if rc == 0:
                    _QUARANTINE.remove(lib)
                return
        time.sleep(.05)


def _wipe(lib):
    try:
        rc = lib.selkie_metal_roof_wipe_and_verify()
    except Exception as exc:
        _QUARANTINE.append(lib)
        raise TeardownWipeError("Metal roof wipe readback failed") from exc
    if rc:
        # Keep the library, allocator and residency set alive while feedback is outstanding.
        _QUARANTINE.append(lib)
        if rc == -2:
            threading.Thread(target=_finish_pending_wipe, args=(lib,), daemon=True).start()
            raise TimeoutError("Metal feedback pending, resources quarantined")
        raise TeardownWipeError(f"Metal roof byte-exact wipe failed ({rc})")


@contextmanager
def _native_runner(identity, plan, capacity, groups, clock, deadline_ns, report):
    if sys.platform != "darwin":
        raise RuntimeError("live Metal 4 learning requires a Metal device on macOS")
    if not _LEASE.acquire(timeout=_remaining(deadline_ns, clock) / 1e9):
        raise TimeoutError("Metal measurement lease busy")
    try:
        if _QUARANTINE:
            raise TeardownWipeError("Metal measurement resources quarantined")
        with tempfile.TemporaryDirectory(prefix="selkie_m4_roof_") as td:
            start = clock()
            try:
                lib = _build_metal_roof_lib(Path(td), _remaining(deadline_ns, clock) / 1e9)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Metal compiler deadline expired") from exc
            except subprocess.SubprocessError as exc:
                raise RuntimeError("Metal compiler failed") from exc
            _remaining(deadline_ns, clock)
            err, name, memory = ct.create_string_buffer(2048), ct.create_string_buffer(256), ct.c_uint64()
            try:
                rc = lib.selkie_metal_roof_init(
                    load_roof_probe_source().encode(), ct.c_uint64(plan[-1].read_bytes),
                    ct.c_uint64(report["flush_bytes"]), ct.c_uint32(capacity),
                    ct.c_uint64(int(identity.profile.key.device_uuid)), ct.byref(memory), err, ct.c_size_t(len(err)))
                if rc:
                    raise RuntimeError(f"Metal roof init failed ({rc}) {err.value.decode(errors='replace')}")
                _check_native(lib.selkie_metal_roof_device_name(name, ct.c_size_t(len(name))))
                report.update(device=name.value.decode(), recommended_max_working_set_bytes=memory.value,
                              compile_ms=(clock() - start) / 1e6)
                _remaining(deadline_ns, clock)
                before = process_usage_v6(lib)
                yield _NativeRunner(lib, groups, clock)
                report["process_telemetry"] = process_usage_interval(before, process_usage_v6(lib))
            finally:
                _wipe(lib)
    finally:
        _LEASE.release()


def _checksums(row):
    if row.read_bytes:
        return (_MARKER ^ 101, 102)
    return tuple(_MARKER + (i * (i + 1) // 2 if row.barriers else i)
                 for i in range(1, row.launches + 1))


def _verify(window, result):
    row, k = window.row, window.inner_rows
    if result.checksums != _checksums(row) * k:
        raise RuntimeError(f"Metal roof {row.name} checksum mismatch")
    if result.sinks != ((_MARKER, 0) if row.read_bytes else (0,) * row.launches) * k:
        raise RuntimeError(f"Metal roof {row.name} flush mismatch")
    if row.read_bytes and (k != 1 or result.dst_first != 101 or
                           result.dst_last != (102 ^ (row.write_bytes // 32 - 1))):
        raise RuntimeError(f"Metal roof {row.name} destination mismatch")


def _windows(plan, k):
    # The two training controls must remain exactly P0/P1 for the v2 stream anchor.
    control = RoofProbeRow("issue_holdout", _HOLDOUT_LAUNCHES, 0, 0, 0, True)
    barrier = replace(control, name="barrier_holdout", barriers=control.launches - 1)
    graph = tuple(BatchWindow(row, k) for row in (*plan[:3], control, barrier))
    doubled = tuple(replace(w, inner_rows=2*k) for w in graph)
    cold = tuple(BatchWindow(row, 1) for row in plan[3:])
    # Same two encoders on the non-quantized serial chain (P2, ~3 ms/batch),
    # with and without an extra pair of timestamp boundaries.
    anchors = tuple(BatchWindow(replace(plan[2], name=name), k) for name in ("left", "right"))
    plain = BatchWindow(replace(plan[2], name="plain"), 2*k, split=k)
    direct = tuple(replace(row, name=row.name + "_direct") for row in (*plan[:2], control))
    return graph, doubled, cold, anchors, plain, direct


def _measure(runner, layout, *, blocks, repeats, warmups, clock, deadline_ns):
    graph, doubled, cold, anchors, plain, direct = layout
    previous_end = 0

    def batch(windows):
        nonlocal previous_end
        _remaining(deadline_ns, clock)
        results = runner.batch(windows, deadline_ns=deadline_ns)
        durations = {}
        for window, result in zip(windows, results, strict=True):
            _verify(window, result)
            durations[window.row.name] = timestamp_us(result.start_ticks, result.end_ticks,
                                                       result.frequency_hz, previous_end=previous_end)
            previous_end = result.end_ticks
        return durations, results

    for _ in range(warmups):
        for w in cold:
            batch((w,))
        batch(graph)
        batch(doubled)
    # On live Apple Silicon (e.g. M5 Ultra), sustain GPU load until P-state
    # boost settles (~200 ms) so Block 0 and Block 2 share the same clock.
    if isinstance(runner, _NativeRunner):
        spin_until = clock() + 200_000_000
        while clock() < spin_until and (deadline_ns - clock()) > 5_000_000_000:
            batch((cold[0],))
            batch(graph)
    measurements = []
    # Run all GPU-timed windows back-to-back first so Apple Silicon stays at
    # sustained P13 boost without idle gaps from host-side direct commit loops.
    gpu_blocks = []
    for block in range(blocks):
        times = {w.row.name: [] for w in graph + cold}
        times.update({w.row.name + "_2K": [] for w in doubled})
        times.update({r.name: [] for r in direct})
        perturbations = []
        for i in range(repeats):
            reverse = (i + block) % 2
            windows = ((plain, *anchors, *reversed(graph)) if reverse else (*graph, *anchors, plain))
            if reverse:
                longer, _ = batch(tuple(reversed(doubled)))
            durations, results = batch(windows)
            if not reverse:
                longer, _ = batch(doubled)
            a, b = results[1:3] if reverse else results[-3:-1]
            marked = timestamp_us(a.start_ticks, b.end_ticks, a.frequency_hz)
            perturbations.append(100. * (marked / durations["plain"] - 1.))
            for w in graph:
                times[w.row.name].append(durations[w.row.name])
                times[w.row.name + "_2K"].append(longer[w.row.name])
        # Run cold streaming rows contiguously with a short stream prelude so
        # Apple Silicon DVFS stays pinned at P13 without low-power noop gaps.
        if cold:
            batch((cold[0],))
            batch((cold[0],))
        for i in range(repeats):
            reverse = (i + block) % 2
            for w in reversed(cold) if reverse else cold:
                durations, _ = batch((w,))
                times[w.row.name].append(durations[w.row.name])
        gpu_blocks.append((times, median(perturbations)))
    for block, (times, pert) in enumerate(gpu_blocks):
        timer_costs = []
        for i in range(repeats):
            reverse = (i + block) % 2
            for row in reversed(direct) if reverse else direct:
                _remaining(deadline_ns, clock)
                elapsed, overhead = runner.direct(row.launches, deadline_ns=deadline_ns)
                if elapsed <= 0 or overhead < 0:
                    raise ValueError("invalid commit timing")
                times[row.name].append(elapsed)
                timer_costs.append(100. * overhead / elapsed)
        measurements.append((times, pert, median(timer_costs)))
    # Compare independent early and late GPU-clock-sensitive serial chain (P2)
    # windows (~10 ms/batch, immune to 1-tick quantization and brief host DRAM bursts).
    anchor_key = "P2" if any("P2" in times and times["P2"] for times, _, _ in measurements) else "P0"
    anchor_vals = [t for times, _, _ in measurements for t in times[anchor_key]]
    width = max(1, len(anchor_vals) // 3)
    end = median(anchor_vals[-width:]) if len(anchor_vals) > 1 else batch(graph)[0]["P0"]
    return measurements, 100. * (end / median(anchor_vals[:width]) - 1.)


def _launch_quality(graph, measurements):
    """Gate on the worst block so a stable median cannot hide a noisy difference."""
    def convergence(serial):
        return max(100. * abs(median(t[w.row.name + "_2K"]) / (2 * median(t[w.row.name])) - 1)
                   for t, _, _ in measurements for w in graph if bool(w.row.barriers) == serial)

    def dispersion(low, high, steps, sizes):
        worst = 0.
        for times, _, _ in measurements:
            for suffix, rows in sizes:
                pairs = zip(times[low + suffix], times[high + suffix], strict=True)
                slopes = [(b - a) / (rows * steps) for a, b in pairs]
                if min(slopes) <= 0:
                    return None
                worst = max(worst, timing_quality(slopes)["iqr_over_median"])
        return worst

    k = graph[0].inner_rows
    device_sizes = (("", k), ("_2K", 2*k))
    delta = graph[1].row.launches - graph[0].row.launches
    issue = dispersion("P0", "P1", delta, device_sizes)
    direct = dispersion("P0", "P1", delta, (("_direct", 1),))
    drain = dispersion("P1", "P2", graph[2].row.barriers, device_sizes)
    change, serial_change = convergence(False), convergence(True)
    issue_ok = change <= _MAX_CONVERGENCE_PCT and issue is not None and issue <= _MAX_SLOPE_IQR
    return dict(K=k, K_2K_convergence_pct=change, slope_iqr_over_median=issue,
                drain_K_2K_convergence_pct=serial_change, drain_slope_iqr_over_median=drain,
                direct_slope_iqr_over_median=direct, graphed_issue_accepted=issue_ok,
                direct_launch_accepted=direct is not None and direct <= _MAX_SLOPE_IQR,
                drain_accepted=issue_ok and serial_change <= _MAX_CONVERGENCE_PCT
                               and drain is not None and drain <= _MAX_SLOPE_IQR)


@contextmanager
def _injected_runner(runner):
    try:
        yield runner
    finally:
        try:
            verified = runner.wipe_and_verify()
        except Exception as exc:
            raise TeardownWipeError("Metal measurement runner wipe failed") from exc
        if verified is not True:
            raise TeardownWipeError("Metal measurement runner wipe failed")


def _acquire(identity, *, deadline_ns, clock, runner=None, blocks=_BLOCKS, repeats=_REPEATS,
             warmups=_WARMUPS, inner_rows=_INNER_ROWS, grid_groups=None, l2_bytes=None):
    start = clock()
    _remaining(deadline_ns, clock)
    cache = identity.sku.l2_bytes
    groups = identity.sku.n_cores * 5 if grid_groups is None else grid_groups
    if (l2_bytes is not None and l2_bytes != cache or warmups < 0 or cache % 16
            or any(type(n) is not int or not 1 <= n < 2**32 for n in (cache, groups, repeats, blocks, inner_rows))):
        raise ValueError("invalid Metal geometry or measurement parameters")
    plan = build_metal_roof_plan(cache)
    layout = _windows(plan, inner_rows)
    graph, doubled, cold, anchors, plain, direct = layout
    capacity = max(batch_storage(windows)["dispatch_capacity"] for windows in ((*graph, *anchors, plain), doubled))
    if capacity >= 2**32:
        raise ValueError("Metal dispatch count overflow")
    flush_bytes = max(2 * cache, 256 << 20) if identity.profile.ram_bytes >= (64 << 30) else 2 * cache
    report = dict(l2_bytes=cache, flush_bytes=flush_bytes, gpu_core_count=identity.sku.n_cores, grid_groups=groups,
                  dispatch_capacity=capacity, process_telemetry=None)
    context = (_native_runner(identity, plan, capacity, groups, clock, deadline_ns, report)
               if runner is None else _injected_runner(runner))
    # Sample under load, outside the GPU markers and host commit timers. Leave
    # time for admission and persistence even if the optional helper times out.
    with ThreadPoolExecutor(max_workers=1) as pool, context as device:
        timeout = min(3., (deadline_ns - clock()) / 1e9 - .1)
        sample = None
        if timeout > 0:
            try:
                sample = pool.submit(sample_apple_silicon_telemetry, timeout_s=timeout)
            except RuntimeError:
                pass  # A worker thread is optional too.
        roof_start = clock()
        measurements, drift = _measure(device, layout, blocks=blocks, repeats=repeats,
                                       warmups=warmups, clock=clock, deadline_ns=deadline_ns)
        report.update(roof_ms=(clock() - roof_start) / 1e6, anchor_drift_pct=drift)
    report["apple_silicon_telemetry"] = sample.result() if sample is not None else None
    _remaining(deadline_ns, clock)
    report.update(total_ms=(clock() - start) / 1e6, wipe_verified=True,
                  launch_quality=_launch_quality(graph, measurements),
                  torch_loaded="torch" in sys.modules, mlx_loaded="mlx" in sys.modules)
    rows = []
    for block, (times, perturbation, timer_cost) in enumerate(measurements):
        for window in (*graph, *cold, *(BatchWindow(r, 1) for r in direct)):
            row, k = window.row, window.inner_rows
            host = row in direct
            values = tuple(times[row.name])
            raw = tuple(t / k for t in values)
            timing = None if host else BatchTimingV1("metal4_timestamp", "metal_batch", k, row.launches,
                                                     values, raw, perturbation, drift)
            attrs = dict(block_id=str(block), launches=row.launches, barriers=row.barriers,
                         read_bytes=row.read_bytes, write_bytes=row.write_bytes,
                         flush_bytes=flush_bytes if row.read_bytes else 0,
                         pure=True, synthetic=True, flush_ok=True,
                         dispatch_mode="direct" if host else "graphed",
                         timer_domain="host_wall" if host else "device",
                         anchor_id=f"{block}-{row.launches}")
            if timing:
                attrs["batch_timing"] = timing.to_dict()
            if window in graph:
                attrs["batch_2K_us"] = tuple(times[row.name + "_2K"])
            if row.name == "P0":
                attrs["launch_quality"] = report["launch_quality"]
            if row.barriers:
                attrs["drain_kind"] = "incremental"
            rows.append(dict(name=row.name, validation=row.validation,
                             checksum=_MARKER + 1 if host else _checksums(row)[-1],
                             raw_us=raw, median_us=median(raw), perturbation_pct=timer_cost if host else perturbation,
                             **timing_quality(raw), **attrs))
    return report, rows


def _launch_diagnostics(rows):
    slopes, costs, drains = [], [], []
    for block in sorted({r["block_id"] for r in rows}):
        by_name = {r["name"]: r for r in rows if r["block_id"] == block}
        for suffix, values in (("", slopes), ("_direct", costs)):
            a, b = by_name["P0" + suffix], by_name["P1" + suffix]
            values.append((b["median_us"] - a["median_us"]) / (b["launches"] - a["launches"]))
        p2 = by_name["P2"]
        drains.append((p2["median_us"] - by_name["P1"]["median_us"]) / p2["barriers"])
    issue, direct, drain = map(median, (slopes, costs, drains))
    return LaunchDiagnosticsV1(direct if direct > 0 else None, issue if issue > 0 else None,
                               issue + drain if issue > 0 and drain > 0 else None,
                               drain if drain > 0 else None, None, None, "incremental")


def run_live_roof_smoke(*, l2_bytes=None, repeats=9, warmups=6, grid_groups=None, inner_rows=_INNER_ROWS,
                        deadline_ns=None, identity=None, runner=None) -> dict:
    """Run the physical plan once, retaining the original smoke report split."""
    backend = open_calibration_backend("auto", identity=identity, runner=runner)
    if backend is None:
        raise RuntimeError("live Metal 4 learning requires a Metal device on macOS")
    try:
        report, rows = _acquire(backend.identity(), clock=time.monotonic_ns, blocks=1,
                                deadline_ns=time.monotonic_ns() + 120_000_000_000 if deadline_ns is None else deadline_ns,
                                runner=runner, repeats=repeats, warmups=warmups, inner_rows=inner_rows,
                                grid_groups=grid_groups, l2_bytes=l2_bytes)
        plan = [r for r in rows if r["name"].startswith("P") and r["name"][1:].isdigit()]
        return dict(report, rows=plan[:5], validation=plan[5:],
                    launch_diagnostics=_launch_diagnostics(rows).to_dict())
    finally:
        backend.close()


def build_metal_roof_plan(l2_bytes: int) -> tuple[RoofProbeRow, ...]:
    return physical_roof_plan(l2_bytes)


def load_roof_probe_source() -> str:
    return Path(__file__).with_name("learn_probes.metal").read_text(encoding="utf-8")


def roof_probe_source_digest() -> str:
    return digest_json(dict(shader=load_roof_probe_source(), host=_HOST_SRC, batch="metal4.v3",
                            convergence_pct=_MAX_CONVERGENCE_PCT, slope_iqr=_MAX_SLOPE_IQR,
                            holdout_launches=_HOLDOUT_LAUNCHES, warmups=_WARMUPS,
                            inner_rows=_INNER_ROWS, live_inner_rows=_LIVE_INNER_ROWS,
                            repeats=_REPEATS, blocks=_BLOCKS))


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

    def __init__(self, *, runner=None, **bindings):
        super().__init__(**bindings)
        self.runner = runner
        self.process_telemetry = None
        self.apple_silicon_telemetry = None
        self.sustained_clock_core_mhz = None

    @property
    def capabilities(self):
        return LearningCapabilities(frozenset(CHANNELS), self._compile is not None and self._source is not None,
                                    self._verify is not None, self._measure is not None,
                                    self._activate is not None, self._restore is not None, False, True)

    def calibration_packet(self, request, *, deadline_ns):
        return self.roof_packet(request, deadline_ns=deadline_ns)

    def fit_calibration(self, packet, *, records=(), anchors=()):
        diagnostics = super().fit_calibration(packet, records=records, anchors=anchors)
        for sample in packet.training:
            if "launch_quality" in sample.static_attrs:
                diagnostics.update(sample.static_attrs["launch_quality"])
                break
        if self.apple_silicon_telemetry is not None:
            diagnostics["apple_silicon_telemetry"] = self.apple_silicon_telemetry
        return diagnostics

    def roof_packet(self, request, *, deadline_ns):
        from ...runtime.learn_calibration import calibration_regime

        if self._roof is not None:
            return super().roof_packet(request, deadline_ns=deadline_ns)
        identity = self.identity()
        if self._closed or request.key_digest != identity.key.digest or request.cold_proof != "flush":
            return None
        if request.implementation_digest != self.probe_source_digest:
            return None
        if self.runner is None and sys.platform != "darwin":
            return None
        regime = calibration_regime(identity, self.probe_source_digest)
        if request.regime_digest not in (None, regime):
            return None
        self.process_telemetry = None
        self.apple_silicon_telemetry = None
        self.sustained_clock_core_mhz = None
        live_k = _LIVE_INNER_ROWS if self.runner is None else _INNER_ROWS
        report, rows = _acquire(identity, deadline_ns=deadline_ns, clock=self._clock,
                                runner=self.runner, inner_rows=live_k)
        self.process_telemetry = report["process_telemetry"]
        self.apple_silicon_telemetry = report["apple_silicon_telemetry"]
        telemetry = self.apple_silicon_telemetry or {}
        throttled = telemetry.get("thermal_pressure", "Nominal") != "Nominal"
        mhz = telemetry.get("gpu_freq_mhz")
        if type(mhz) not in (float, int) or not math.isfinite(mhz) or mhz <= 0:
            mhz = None
        if not throttled:
            self.sustained_clock_core_mhz = mhz
        diagnostics = _launch_diagnostics(rows)
        # Advertise the requested channels so provider-vetoed channels record
        # PROVIDER_REJECTED (not NOT_REQUESTED) and never trigger warm re-probes.
        channels = request.channels or CHANNELS
        training, validation = [], []
        for row in rows:
            attrs = row.copy()
            name = attrs.pop("name")
            target = validation if attrs.pop("validation") else training
            raw = attrs.pop("raw_us")
            duration = attrs.pop("median_us")
            perturbation = attrs.pop("perturbation_pct")
            quality = {k: attrs.pop(k) for k in ("iqr_over_median", "p95_over_median")}
            attrs["regime_digest"] = regime
            target.append(CounterSample("tier0_calibration", identity.sku, "stream",
                          f"{attrs['block_id']}-{name}", name, duration, perturbation,
                          report["anchor_drift_pct"], **quality, raw_us=raw, static_attrs=attrs,
                          parity_ok=True, diagnostic_only=False))
        proof = SafetyProof(True, True, 0, None, report["wipe_verified"], 0,
                            True, True, True, True, request.key_digest)
        _remaining(deadline_ns, self._clock)
        return RoofPacket(request.key_digest, request.design_digest, self.probe_source_digest,
                          tuple(training), tuple(validation), proof, "selkie.learn.roof.v2",
                          channels, regime, launch_diagnostics=diagnostics,
                          clock_core_mhz=mhz, throttled=throttled)

    @cached_property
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


def _live_identity(info, *, backend="metal4") -> LiveIdentity:
    """Bind a unique Apple GPU catalog geometry to the local registry and toolchain."""
    from ...hw_detect import detect_hardware

    if not info["supports_metal4"] or not info["registry_id"] or info.get("quarantined"):
        raise ValueError("no available Metal 4 device")
    cores, ram = info.get("gpu_core_count"), info.get("ram_bytes")
    if not cores or not ram:
        host = detect_hardware("apple_silicon")
        if host.detection_failed or not host.memory_gib or host.raw_name != info["name"]:
            raise ValueError("unverified Apple device geometry")
        cores = cores or host.compute_units
        ram = ram or round(host.memory_gib * (1 << 30))
    name = info["name"].lower().removeprefix("apple ").replace(" ", "_")
    profile = HARDWARE_PROFILES[f"{name}_{cores}c"]
    if (profile.key.arch == "apple10") != bool(info["supports_apple10"]):
        raise ValueError("Metal architecture mismatch")

    def query(*args):
        return subprocess.check_output(args, text=True, timeout=5).strip()

    build = query("/usr/bin/sw_vers", "-buildVersion")
    sdk = query("xcrun", "--show-sdk-version")
    compiler = query("xcrun", "clang++", "--version").splitlines()[0]
    device = replace(profile.key, backend=backend, device_uuid=str(info["registry_id"]),
                     os_build=build, driver="Metal-" + build, runtime="Metal4", sdk=sdk,
                     compiler=compiler, flags=("metal4.0", "math-safe", "-O3"))
    cache = info.get("l2_bytes") or info.get("cache_bytes") or profile.cache_bytes
    profile = replace(profile, key=device, ram_bytes=ram, cache_bytes=cache, projection_fixture=None)
    sku = SkuFingerprint.from_target_profile(profile)
    try:
        release = version("selkie-ml")
    except PackageNotFoundError:
        release = "0.4.2"
    key = LearnKey.from_live(sku, device, selkie_version=release, driver_version=device.driver,
                             toolchain_digest=digest_json((compiler, sdk)), ram_bytes=ram,
                             topology_digest=digest_json((device.device_uuid, device.dies, device.partition, cores, cache)),
                             probe_source_digest=roof_probe_source_digest())
    return LiveIdentity(key, profile, sku)


_TARGETS = ("auto", "metal4", "metal4_nax", "metal3_simdgroup")


def open_calibration_backend(target="auto", *, identity=None, clock_ns=None, runner=None, **bindings):
    """Resolve an actual Metal device or an explicitly supplied offline fixture."""
    name = target.key.backend if isinstance(target, TargetProfile) else target
    if name not in _TARGETS:
        return None
    try:
        if identity is None and runner is not None:
            identity = runner.identity()
        if identity is None:
            if sys.platform != "darwin":
                return None
            from .build_ext import load_metal4_ext, metal4_ext_available
            if not metal4_ext_available():
                return None
            info = load_metal4_ext().device_info()
            identity = (_live_identity(info, backend=name) if isinstance(target, TargetProfile)
                        and name != "auto" else _live_identity(info))
        if not isinstance(identity, LiveIdentity):
            return None
        profile, sku = identity.profile, identity.sku
        if (profile.key.backend not in _TARGETS[1:] or sku.vendor != "apple" or not sku.l2_bytes
                or sku.n_cores != profile.key.cores or sku.l2_bytes != (profile.cache_bytes or 0)
                or isinstance(target, TargetProfile) and profile.key != target.key):
            return None
        return Metal4LearningBackend(identity=identity, clock_ns=clock_ns or time.monotonic_ns,
                                     runner=runner, **bindings)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError, LookupError, subprocess.SubprocessError):
        return None


def open_learning_backend(target="auto", **bindings) -> Metal4LearningBackend | None:
    return open_calibration_backend(target, **bindings)


def serving_profile(calibration, ext):
    """Resolve the optional serving override against this device's stock profile."""
    from ...runtime.learn_calibration import apply_calibration

    live = _live_identity(ext.device_info())
    if isinstance(calibration, TargetProfile):
        if calibration.key != live.profile.key:
            raise ValueError("Metal serving device mismatch")
        return calibration
    if calibration.key_digest != live.key.digest:
        raise ValueError("Metal calibration key mismatch")
    return apply_calibration(live.profile, calibration)


def serving_prefill_chunk(profile, config, max_model_len):
    """Pick the smallest Q4 prefill bucket amortizing a commit and first issue
    over a read of the chunk's BF16 hidden states. Keep native defaults for
    short contexts and uncalibrated engines.
    """
    if profile is None or max_model_len < 256:
        return None
    from .hf_q4_kernels import MAX_PREFILL_CHUNK

    launch_us = profile.knowledge.sync.eager_dispatch_us + profile.graphed_issue_us
    rows = math.ceil(launch_us * profile.dram_read_gbs * 1000 / (2 * config.hidden_size))
    return min(MAX_PREFILL_CHUNK, max_model_len, 1 << (max(64, rows) - 1).bit_length())
