"""Native BF16 Linear backward ABBA and an independent CUPTI activity capture."""
import ctypes as ct
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import traceback

import numpy as np

from ...autodiff import RematPlan, ShardingPlan, build_training_graph
from ...counters import (KernelCounterRecord, ResidualCalibrator, _capture_coverage,
                         validate_counter_records)
from ...lower.counter_guided import _fits_capture_window
from ...models.llama import decoder_fixture
from ...ops import OpKind
from . import cuda_libs
from .cert_parity import _bind, _call, device_arrays
from .sku import sku_profile
from .graph_runner import compile_cuda_library
from .train_emit import emit_cuda_training_plan, emit_cuda_training_source


def _plan():
    spec = decoder_fixture(width=384, max_batch=4, tie_layers=True)
    graph = build_training_graph(spec, batch_size=4, seq_len=2048)
    proj = next(op for op in graph.forward_ops if op.op is OpKind.Linear)
    remat = RematPlan("selective", (), (proj.op_id,), 0, 0, 0, 0.)
    return emit_cuda_training_plan(graph, remat, ShardingPlan(fsdp=2), arch="sm89", pdl=False)


def _audit(plan, source):
    desc = plan.descriptors
    ids = {d.op_id: i for i, d in enumerate(desc)}
    forks = {d.op_id for d in desc if d.dw_fork}
    scattered = [f for f in plan.fsdp_events if f.kind == "ReduceScatter"]
    tied = [d for d in desc if d.dw_fork and d.accum_dw]
    replay = [d for d in desc if d.phase == "remat"]
    return dict(
        linear_forks=len(forks), tied_accumulations=len(tied), remat_dispatches=len(replay),
        auxiliary_reduce_scatters=sum(f.op_id in forks for f in scattered),
        ready_before_dx=source.index("cudaEventRecord(inputs_ready.handle") < source.index("run(i, launch)"),
        reduce_scatter_on_writer=("cudaEventRecord(produced.handle, writer_stream)" in source and
                                  "cudaStreamWaitEvent(comm_stream, produced.handle" in source),
        join_before_validation=(source.index("if (pending_dw)") < source.index("if (i == first_opt)")
                                < source.index("Transfer vote")),
        error_drain="check(cudaStreamSynchronize(dw_stream))" in source,
        remat_order_ok=all(ids[d.op_id] < ids["bwd." + d.op_id.removeprefix("remat.")] for d in replay),
        tied_order_ok=all(
            [d.accum_dw for d in visits] == [False] + [True] * (len(visits)-1)
            and visits[-1].op_id == f.op_id
            for f in scattered
            if (visits := [d for d in desc if d.phase == "dw" and d.op_id.endswith(".dw." + f.weight)])))


# The same two emitted kernels and identical buffers in both arms. Only the
# readiness and join edges and dW's stream change. The default stream owns all
# uploads/downloads. The other stream is non-blocking, including on errors.
_HOST = r"""
#ifndef __CUDACC_RTC__
extern "C" int overlap_trial(const Input* dy, const Input* x, const Input* w,
        float* dx, float* dw, int m, int n, int k, int parallel, int pairs, float* ms) {
    cudaStream_t compute_stream = nullptr, dw_stream = nullptr;
    cudaEvent_t start{}, stop{}, inputs_ready{}, produced{};
    auto trial = [&]() -> cudaError_t {
#define TRY(call) do { auto e = (call); if (e != cudaSuccess) return e; } while (0)
        TRY(cudaStreamCreateWithFlags(&dw_stream, cudaStreamNonBlocking));
        TRY(cudaEventCreate(&start));
        TRY(cudaEventCreate(&stop));
        TRY(cudaEventCreateWithFlags(&inputs_ready, cudaEventDisableTiming));
        TRY(cudaEventCreateWithFlags(&produced, cudaEventDisableTiming));
        dim3 gx((k+TN-1)/TN, (m+TM-1)/TM), gw((k+TN-1)/TN, (n+TM-1)/TM);
        auto writer = parallel ? dw_stream : compute_stream;
        TRY(cudaEventRecord(start, compute_stream));
        for (int i = 0; i < pairs; ++i) {
            if (parallel) {
                TRY(cudaEventRecord(inputs_ready, compute_stream));
                TRY(cudaStreamWaitEvent(dw_stream, inputs_ready, 0));
            }
            selkie_train_dx<<<gx, THREADS, 0, compute_stream>>>(dy,w,dx,m,n,k,1.f,1.f,0);
            TRY(cudaGetLastError());
            selkie_train_dw<<<gw, THREADS, 0, writer>>>(dy,x,dw,m,n,k,1.f,1.f,0);
            TRY(cudaGetLastError());
            if (parallel) {
                TRY(cudaEventRecord(produced, writer));
                TRY(cudaStreamWaitEvent(compute_stream, produced, 0));
            }
        }
        TRY(cudaEventRecord(stop, compute_stream));
        TRY(cudaEventSynchronize(stop));
        return cudaEventElapsedTime(ms, start, stop);
#undef TRY
    };
    auto result = trial();
    auto check = [&](cudaError_t e) { if (result == cudaSuccess) result = e; };
    if (dw_stream) check(cudaStreamSynchronize(dw_stream));
    check(cudaStreamSynchronize(compute_stream));
    if (dw_stream) check(cudaStreamDestroy(dw_stream));
    if (start) check(cudaEventDestroy(start));
    if (stop) check(cudaEventDestroy(stop));
    if (inputs_ready) check(cudaEventDestroy(inputs_ready));
    if (produced) check(cudaEventDestroy(produced));
    return result;
}
#endif
"""


# CUPTI's callbacks are process-global. Keep them in a short-lived subprocess
# so the training/serving profiler cannot replace or inherit them. Compile
# against the toolkit's activity definitions rather than guessing ABI offsets.
_ACTIVITY = r"""
#if !defined(__CUDACC_RTC__) && __has_include(<cupti_activity.h>)
#include <cupti_activity.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
struct Interval {
    uint64_t start, end;
    uint32_t role, stream, gx, gy, threads, regs;
};
static std::mutex trace_lock;
static Interval trace_rows[256];
static int count_rows = 0;
static decltype(&cuptiActivityGetNextRecord) next_record;
extern "C" void trace_reset(decltype(&cuptiActivityGetNextRecord) fn) {
    std::lock_guard<std::mutex> guard(trace_lock);
    count_rows = 0;
    next_record = fn;
}
extern "C" void CUPTIAPI trace_request(uint8_t** buf, size_t* bytes, size_t* max_records) {
    *bytes = 1 << 20;
    *buf = static_cast<uint8_t*>(std::malloc(*bytes));
    *max_records = 0;
}
extern "C" void CUPTIAPI trace_complete(CUcontext, uint32_t, uint8_t* buf, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(trace_lock);
    CUpti_Activity* activity = nullptr;
    while (valid && next_record(buf,valid,&activity) == CUPTI_SUCCESS) {
        if (activity->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        // Version 9 through 11 share this prefix through name.
        auto* k = reinterpret_cast<CUpti_ActivityKernel9*>(activity);
        if (count_rows == 256 || !k->name) { count_rows = -1; break; }
        if (count_rows < 0) break;
        uint32_t role = !std::strcmp(k->name,"selkie_train_dx") ? 1u :
                        !std::strcmp(k->name,"selkie_train_dw") ? 2u : 0u;
        trace_rows[count_rows++] = {k->start, k->end, role, k->streamId,
            uint32_t(k->gridX), uint32_t(k->gridY), uint32_t(k->blockX), k->registersPerThread};
    }
    std::free(buf);
}
extern "C" int trace_read(Interval* out) {
    std::lock_guard<std::mutex> guard(trace_lock);
    if (count_rows > 0) std::memcpy(out, trace_rows, count_rows * sizeof(Interval));
    return count_rows;
}
#endif
"""


class _Interval(ct.Structure):
    _fields_ = [("start", ct.c_uint64), ("end", ct.c_uint64),
                *((name, ct.c_uint32) for name in ("role", "stream", "gx", "gy", "threads", "regs"))]


def _counters(rows, pairs, elapsed_us, baseline_us, shape, parallel=True):
    """Validate all dispatches, using the union of intervals for capture coverage."""
    if (len(rows) != pairs * 2 or any(r.role not in (1, 2) or not 0 < r.start < r.end for r in rows)
            or len({r.stream for r in rows}) != (2 if parallel else 1)):
        raise ValueError("incomplete concurrent-kernel activity capture")
    origin = min(r.start for r in rows)
    records = []
    m, n, k = shape
    perturbation = 100 * (elapsed_us / baseline_us - 1)
    for role, name in enumerate(("dx", "dw"), 1):
        kernels = sorted((r for r in rows if r.role == role), key=lambda r: r.start)
        if len(kernels) != pairs or len({r.stream for r in kernels}) != 1:
            raise ValueError(f"incomplete {name} activity capture")
        for index, r in enumerate(kernels):
            records.append(KernelCounterRecord(
                "selkie_train_" + name, "dense_gemm", "in_situ_whole_graph", (r.end-r.start)/1000,
                granularity="dispatch", vendor="nvidia", op_ids=(f"linear.{index}.{name}",),
                grid=(r.gx, r.gy, 1), threads=(r.threads, 1, 1), expected_ops=2*m*n*k,
                perturbation_pct=perturbation, start_us=(r.start-origin)/1000, end_us=(r.end-origin)/1000,
                extra_vendor_metrics=(("stream_id", r.stream), ("registers_per_thread", r.regs))))
    profile = sku_profile("sm89")
    valid, rejected = validate_counter_records(records, profile)
    report = ResidualCalibrator(profile).attribute(records, total_obs_us=elapsed_us)
    fits = _fits_capture_window(report, 2.)
    covered, overlap = _capture_coverage(report.records)
    total = sum(r.gpu_us for r in records)
    return dict(source="CUPTI concurrent kernel activity", capture_us=elapsed_us,
                baseline_us=baseline_us, perturbation_pct=perturbation,
                validated_records=len(valid), rejected_records=len(rejected),
                rejection_reasons=sorted({reason for _, check in rejected for reason in check.reasons}),
                fits_capture_window=fits, accepted=fits and not rejected, overlap_observed=overlap,
                union_us=covered, overlap_us=max(0., total-covered), sum_gpu_us=total,
                records=[r.to_dict() for r in records])


def _cupti(lib):
    try:
        cup = cuda_libs.load_cupti()
    except OSError as exc:
        raise RuntimeError("CUDA toolkit CUPTI library unavailable") from exc
    if not hasattr(lib, "trace_reset"):
        raise RuntimeError("CUDA toolkit CUPTI activity headers unavailable")
    lib.trace_request.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    lib.trace_request.restype = None
    lib.trace_complete.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_size_t, ct.c_size_t]
    lib.trace_complete.restype = None
    _bind(lib.trace_read, ct.POINTER(_Interval))
    lib.trace_reset.argtypes = [ct.c_void_p]
    lib.trace_reset.restype = None
    lib.trace_reset(cup.cuptiActivityGetNextRecord)
    _call(cup.cuptiActivityRegisterCallbacks, lib.trace_request, lib.trace_complete)
    return cup


def _capture(lib, cup, trial, pairs, baseline_ms, shape, parallel):
    kind = 10  # CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
    _call(cup.cuptiActivityEnable, kind)
    try:
        trial(parallel)  # prime activity buffer allocation
        _call(cup.cuptiActivityFlushAll, 0)
        lib.trace_reset(cup.cuptiActivityGetNextRecord)
        elapsed = trial(parallel)
    finally:
        _call(cup.cuptiActivityDisable, kind)
        _call(cup.cuptiActivityFlushAll, 0)
    rows = (_Interval * 256)()
    count = lib.trace_read(rows)
    if count != 2 * pairs:
        raise ValueError(f"expected {2*pairs} kernel activities, got {count}")
    return _counters(rows[:count], pairs, elapsed*1000, baseline_ms*pairs*1000, shape, parallel)


def _benchmark(lib, cup, shape, quick):
    m, n, k = shape
    rng = np.random.default_rng(371)
    def bf16(rows, cols):
        a = rng.integers(-8, 9, (rows, cols), dtype=np.int8).astype(np.float32) / 32
        return (a.view(np.uint32) >> 16).astype(np.uint16)
    dy, x, w = bf16(m, n), bf16(m, k), bf16(n, k)
    outs = [np.full((r, k), np.nan, np.float32) for r in (m, n, m, n)]
    pairs = 16
    row = dict(torch_ops_in_timed_step=0, cupti_requested=True, cupti_scope="dual-stream Linear backward",
               pairs_per_trial=pairs, safety_checked=False)
    with device_arrays("sm89", (dy, x, w, *outs)) as pointers:
        def trial(parallel):
            offset = 5 if parallel else 3
            ms = ct.c_float()
            _call(lib.overlap_trial, *pointers[:3], *pointers[offset:offset+2],
                  m, n, k, int(parallel), pairs, ct.byref(ms))
            return ms.value
        trial(False)
        trial(True)
        samples = [[trial(arm)/pairs for arm in (False, True, True, False)]
                   for _ in range(2 if quick else 5)]
        serial = median(s[i] for s in samples for i in (0, 3))
        overlap = median(s[i] for s in samples for i in (1, 2))
        row.update(abba_ms=samples, serial_ms=serial, overlap_ms=overlap, speedup=serial/overlap)
        try:
            if isinstance(cup, str):
                raise RuntimeError(cup)
            counters = _capture(lib, cup, trial, pairs, overlap, shape, True)
            times = {name: sum(r["gpu_us"] for r in counters["records"] if r["op_name"] == name)
                     for name in ("selkie_train_dx", "selkie_train_dw")}
            row.update(counters=counters, cupti_gpu_us=times, cupti_total_gpu_us=sum(times.values()))
            row["serial_counters"] = _capture(lib, cup, trial, pairs, serial, shape, False)
        except Exception:
            row["cupti_error"] = traceback.format_exc()
    # Successful device_arrays exit requires verified erasure and cudaFree of
    # the single private allocation, including the verification status word.
    dx0, dw0, dx, dw = outs
    nf = sum(int(np.count_nonzero(~np.isfinite(a))) for a in outs)
    error = None if nf else max(float(np.max(np.abs(dx0-dx))), float(np.max(np.abs(dw0-dw))))
    # Supplement full-array serial/parallel parity with an independent FP32
    # check on selected rows and columns, including both ends of each matrix.
    def fp32(a):
        return (a.astype(np.uint32) << 16).view(np.float32)
    ref_dx = fp32(dy[::m-1]) @ fp32(w[:, ::k-1])
    ref_dw = fp32(dy[:, ::n-1]).T @ fp32(x[:, ::k-1])
    ref_error = None if nf else max(float(np.max(np.abs(dx[::m-1, ::k-1] - ref_dx))),
                                    float(np.max(np.abs(dw[::n-1, ::k-1] - ref_dw))))
    row.update(max_abs_err=error, nonfinite_count=nf, nonfinite_checked=True, safety_checked=True,
               sampled_fp32_max_abs_err=ref_error,
               allocation_count=0, residency_detached=True, leaked_bytes=0, verify_zero_u64=0)
    return row


_SHAPES = ((256, 128, 384), (8192, 512, 512), (2048, 4096, 512))


def _worker(quick):
    from .certification import _validate_live_path
    from .cuda_driver import nvcc_path
    os.umask(0o077)
    stage = Path.cwd()
    marker = _validate_live_path(stage/".selkie_cuda_stage_marker")
    # The Windows path validator confines the stage to the private user cache.
    # Windows reports synthetic permission bits even for a private directory.
    if (not Path(__file__).resolve().is_relative_to(stage)
            or (sys.platform != "win32" and stage.stat().st_mode & 0o077)
            or marker.read_text().strip() != "selkie_cuda_cute_stage_v1"):
        raise RuntimeError("overlap worker requires a private marked stage")
    toolkit = Path(nvcc_path()).resolve().parent.parent
    extra = toolkit/"extras/CUPTI/include"
    if extra.is_dir():
        if sys.platform == "win32":
            os.environ["INCLUDE"] = os.pathsep.join(filter(None, (str(extra), os.getenv("INCLUDE"))))
        else:
            os.environ["CPLUS_INCLUDE_PATH"] = str(extra)
    lib = compile_cuda_library(emit_cuda_training_source(_plan()) + _HOST + _ACTIVITY, "sm89")
    _bind(lib.overlap_trial, *([ct.c_void_p]*5 + [ct.c_int]*5), ct.POINTER(ct.c_float))
    try:
        cup = _cupti(lib)
    except Exception:
        # Keep the paired measurements and teardown receipt on profiler errors.
        cup = traceback.format_exc()
    for shape in _SHAPES:
        try:
            row = _benchmark(lib, cup, shape, quick)
        except Exception:
            row = dict(worker_error=traceback.format_exc())
        print("RESULT " + json.dumps(row, allow_nan=False), flush=True)


def run(section, case, live, quick):
    plan = _plan()
    audit = _audit(plan, emit_cuda_training_source(plan))
    section.update(plan=audit, order="ABBA", codec="bf16", scope="Linear backward pairs")
    if not all(audit.values()):
        raise RuntimeError("emitted dX/dW plan failed audit")
    results = [{} for _ in _SHAPES]
    if live:
        proc = subprocess.run([sys.executable, "-B", "-m", "selkie.backends.cuda_cute.overlap_bench",
                               "quick" if quick else "full"], text=True, capture_output=True, timeout=420)
        if proc.stderr:
            section["worker_stderr"] = proc.stderr[-4000:]
        section["worker_returncode"] = proc.returncode
        results = [json.loads(line[7:]) for line in proc.stdout.splitlines() if line.startswith("RESULT ")]
    for i, shape in enumerate(_SHAPES):
        def execute(row):
            if live:
                if i >= len(results):
                    raise RuntimeError("overlap worker did not return this case")
                row.update(results[i])
                if (row.get("worker_error") or row.get("cupti_error") or row["nonfinite_count"]
                        or row["max_abs_err"] > 1.e-4 or row["sampled_fp32_max_abs_err"] > 1.e-4):
                    raise RuntimeError("Linear backward overlap capture or parity failed")
        case(section, dict(model=plan.model_name, shape_mnk=shape, codec="bf16"), execute)
    if live and (proc.returncode or len(results) != len(_SHAPES)):
        raise RuntimeError("incomplete overlap worker receipt")


if __name__ == "__main__":
    _worker(sys.argv[1] == "quick")
