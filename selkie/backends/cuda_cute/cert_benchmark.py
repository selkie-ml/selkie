"""Paired FP32 affine transforms with separate graph, kernel and profiler timings."""
import ctypes as ct
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Lock
from types import SimpleNamespace

import numpy as np

from selkie.schedule import schedule_arch
from selkie.target import TargetProfile
from .counter_capture import parse_cupti_records, parse_ncu_csv
from .graph_runner import (
    CudaGraphSession, CudaKernelBinding, LiveCudaGraphDriver, MockCudaGraphDriver,
    _native_api, build_cuda_graph_plan, compile_cuda_library, graph_cuda_source,
)
from .nvcc_probe import ram_cache_root, ram_cuda_env
from .ops_cuh import pack_round_control_block
from .runtime import CudaBackendRunner


_SCALAR = "affine_scalar"
_VECTOR = "affine_vector"
_PROBE_N = 1 << 20
_CUDA = r"""
extern "C" __global__ void affine_scalar(const float *x, float *y) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = fmaf(1.25f, x[i], 0.375f);
}
extern "C" __global__ void affine_vector(const float4 *x, float4 *y) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = x[i];
    y[i] = make_float4(fmaf(1.25f, v.x, 0.375f), fmaf(1.25f, v.y, 0.375f),
                       fmaf(1.25f, v.z, 0.375f), fmaf(1.25f, v.w, 0.375f));
}
extern "C" void *affine_address(int vectorized) {
    return vectorized ? reinterpret_cast<void *>(affine_vector)
                      : reinterpret_cast<void *>(affine_scalar);
}

// One final replay of a warmed, synchronized session. Reuse its events inside
// the DAG so the RCB copy is excluded. The session still owns every resource.
extern "C" int selkie_graph_affine_capture(Session *s, float *ms) {
    if (!s || !s->launched || s->nodes.size() != 2 ||
        s->nodes[0].handle != s->staging_copy || !s->nodes[1].kernel)
        return cudaErrorInvalidValue;
    CHECK(cudaGraphExecDestroy(s->exec));
    s->exec = nullptr;
    auto mark = [&](unsigned parent, cudaEvent_t event) {
        return s->append({}, [&](cudaGraphNode_t *out) {
            return cudaGraphAddEventRecordNode(out, s->graph, &s->nodes[parent].handle, 1, event);
        });
    };
    CHECK(mark(0, s->start));
    int rc = selkie_graph_add_dep(s, 2, 1, 0);
    if (rc) return rc;
    CHECK(mark(1, s->stop));
    rc = selkie_graph_instantiate(s);
    if (rc) return rc;
    CHECK(cudaGraphLaunch(s->exec, s->stream_main));
    CHECK(cudaStreamSynchronize(s->stream_main));
    return cudaEventElapsedTime(ms, s->start, s->stop);
}
"""


def _plan(arch, name, n):
    # Both launches cover exact blocks, including every lane of the float4.
    width = 4 if name == _VECTOR else 1
    if n <= 0 or n % (256 * width):
        raise ValueError("incomplete affine block")
    slots = tuple(SimpleNamespace(slot_id=key, storage="EPISODE_RW", nbytes=4 * n,
                                  wipe_on_exit=True) for key in ("x", "y"))
    op = SimpleNamespace(op_id=name, grid=(n // (256 * width), 1, 1), threads=(256, 1, 1))
    plan = SimpleNamespace(slots=slots, wipe_slots=("x", "y"), bucket_m=1,
                           epochs=(SimpleNamespace(concurrent=False, ops=(op,)),))
    return build_cuda_graph_plan(plan, arch=arch)


def _manifest(name, n):
    return {name: dict(compulsory_read_bytes=4 * n, compulsory_write_bytes=4 * n,
                       expected_ops=2 * n, dispatch_count=1, partials_bytes=0)}


class _AffineDriver(LiveCudaGraphDriver):
    """Link kernels and graph functions into the same CUDA runtime image."""

    def __init__(self, arch):
        self.arch = arch
        self.lease = Lock()
        self.active = self.quarantined = False
        self._handle = ct.c_void_p()
        self.lib = _native_api(compile_cuda_library(graph_cuda_source() + _CUDA, arch))
        self.lib.affine_address.argtypes = [ct.c_int]
        self.lib.affine_address.restype = ct.c_void_p
        self.lib.selkie_graph_affine_capture.argtypes = [ct.c_void_p, ct.POINTER(ct.c_float)]
        self.lib.selkie_graph_affine_capture.restype = ct.c_int

    def create(self, plan, buffers):
        size = next(size for slot, _, size in plan.wipe_spans if slot == "x")
        # Uncorrelated neighbors expose float4 lane swaps even at FP32 tolerances.
        # GraphSession adopts and scrubs this buffer even on partial creation.
        buffers["x"] = np.random.default_rng(0).random(size // 4, dtype=np.float32)
        buffers["x"] *= 2.0
        buffers["x"] -= 1.0
        super().create(plan, buffers)

    def bindings(self, graph):
        node = graph.nodes[-1]
        fn = self.lib.affine_address(node.kernel_name == _VECTOR)
        if not fn:
            raise RuntimeError("missing affine kernel")

        def bind(node, pointer):
            return fn, (pointer("x"), pointer("y"))

        def verify(node, session):
            result = session.read_slot("y").view(np.float32)
            # Compute the independent FP64 reference from the original host input.
            source = session.episode_buffers["x"].view(np.float32)
            for start in range(0, result.size, 1 << 20):
                part = slice(start, start + (1 << 20))
                expected = 1.25 * source[part].astype(np.float64) + 0.375
                np.testing.assert_allclose(result[part], expected, rtol=1e-5, atol=1e-5,
                                           equal_nan=False)
            return True

        return {node.op_id: CudaKernelBinding(node.grid, node.threads, 0, bind, verify)}

    def capture_us(self):
        ms = ct.c_float()
        self._call("affine_capture", self._handle, ct.byref(ms))
        return ms.value * 1000.


def _activity(graph, n, gpu_us):
    node = graph.nodes[-1]
    row = dict(name=node.kernel_name, op_id=node.op_id, grid=node.grid,
               threads=node.threads, gpu_us=gpu_us)
    record, = parse_cupti_records(
        [row], manifest=_manifest(node.kernel_name, n), capture_mode="in_situ_whole_graph",
        working_set_bytes=8 * n, graph_working_set_bytes=sum(size for _, _, size in graph.wipe_spans),
    )
    return record.to_dict()


def _probe(arch):
    """Standalone synthetic target for ncu. No application inputs or output files."""
    driver = _AffineDriver(arch)
    graph = _plan(arch, _VECTOR, _PROBE_N)
    bindings = driver.bindings(graph)
    with CudaGraphSession(graph, driver=driver, kernel_bindings=bindings) as session:
        session.launch_round(pack_round_control_block())
        bindings[_VECTOR].reference_check(graph.nodes[-1], session)


def _ncu(arch, profile):
    result = dict(ncu_status="unavailable", ncu_version=None, ncu_records=[],
                  ncu_scope="Separate synthetic float4 probe", ncu_elements=_PROBE_N)
    with tempfile.TemporaryDirectory(dir=ram_cache_root("ncu")) as tmp:
        env = ram_cuda_env(tmp)
        env.update(HOME=tmp, XDG_CACHE_HOME=tmp, XDG_CONFIG_HOME=tmp, XDG_DATA_HOME=tmp,
                   SELKIE_CUDA_CACHE_ROOT=tmp)

        def run(*args, timeout):
            return subprocess.run(["ncu", *args], cwd=tmp, env=env, timeout=timeout,
                                  capture_output=True, text=True, errors="replace")

        try:
            version = run("--version", timeout=10)
            if "ERR_NVGPUCTRPERM" in version.stdout + version.stderr:
                result["ncu_status"] = "restricted_permissions"
                return result
            if version.returncode:
                return result
            result["ncu_version"] = (version.stdout or version.stderr).strip()
            target = ("import sys; sys.path.insert(0, sys.argv[1]); "
                      "from selkie.backends.cuda_cute.cert_benchmark import _probe; "
                      "_probe(sys.argv[2])")
            probe = run(
                "--csv", "--page", "raw", "--print-units", "base", "--cache-control", "all",
                "--kernel-name-base", "function", "--print-kernel-base", "function",
                "--kernel-name", _VECTOR, "--launch-count", "1",
                "--metrics", "gpu__time_duration.sum,dram__bytes_read.sum.per_second,"
                "dram__bytes_write.sum.per_second",
                sys.executable, "-B", "-c", target, str(Path(__file__).resolve().parents[3]), arch,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired):
            return result
        output = probe.stdout + "\n" + probe.stderr
        if "ERR_NVGPUCTRPERM" in output:
            result["ncu_status"] = "restricted_permissions"
        elif "Traceback (most recent call last):" in output:
            raise RuntimeError("Nsight Compute synthetic target failed: " + output[-600:])
        elif not probe.returncode:
            records = parse_ncu_csv(
                output, manifest=_manifest(_VECTOR, _PROBE_N), hw_or_profile=profile,
                capture_mode="cold_flushed_micro", cache_control_all=True,
                working_set_bytes=8 * _PROBE_N,
            )
            if records:
                record, = records
                if record.op_name != _VECTOR:
                    raise RuntimeError("unexpected Nsight Compute probe kernel")
                if record.dram_rw_gbs is not None:
                    result.update(ncu_status="captured", ncu_records=[record.to_dict()])
        return result


def benchmark(arch: str, live: bool, blocks: int, profile: TargetProfile) -> dict:
    """Compare scalar and float4 dispatches. ABBA samples include the RCB copy."""
    if type(live) is not bool or type(blocks) is not int or blocks < 1:
        raise ValueError("expected a boolean live flag and positive ABBA block count")
    if arch != schedule_arch(profile):
        raise ValueError("benchmark architecture disagrees with target profile")
    n = 1 << (24 if live else 12)
    graphs = tuple(_plan(arch, name, n) for name in (_SCALAR, _VECTOR))
    driver = _AffineDriver(arch) if live else MockCudaGraphDriver()
    runner = CudaBackendRunner(profile, driver=driver, allow_mock=not live)
    bindings = tuple(driver.bindings(graph) for graph in graphs) if live else None
    times = runner.benchmark_abba(*graphs, blocks=blocks, bindings=bindings)
    if not all(math.isfinite(ms) and ms > 0 for ms in times):
        raise RuntimeError("invalid CUDA graph timing")
    result = dict(incumbent_ms=times[0], candidate_ms=times[1], blocks=blocks, elements=n,
                  workload="FP32 y = 1.25*x + 0.375, scalar vs float4",
                  timing_source="cuda_graph_events" if live else "synthetic_mock")
    if not live:
        # Exercise both ingestion paths with duration-only fixtures. Neither
        # the mock graph time nor fixture durations are hardware measurements.
        fixture = _activity(graphs[1], n, 1.)
        csv = f"Kernel Name,gpu_us\n{_VECTOR},1\n"
        record, = parse_ncu_csv(csv, manifest=_manifest(_VECTOR, n),
                                capture_mode="hot_isolated_invalid", cache_control_all=False)
        for key, expected in _manifest(_VECTOR, n)[_VECTOR].items():
            if fixture[key] != expected or getattr(record, key) != expected:
                raise RuntimeError(f"CUDA ingestion lost {key}")
        result.update(ncu_status="dry_run", ncu_version=None, ncu_records=[],
                      activities=[], dry_ingestion_verified=True)
        return result

    activities = []
    for graph, mapping in zip(graphs, bindings, strict=True):
        with runner.open_episode(graph, kernel_bindings=mapping) as session:
            session.launch_round(pack_round_control_block())
            us = driver.capture_us()
            node = graph.nodes[-1]
            mapping[node.op_id].reference_check(node, session)
            activities.append(_activity(graph, n, us))
    result.update(activities=activities, activity_source="cuda_event_nodes",
                  traffic_basis="Effective FP32 input + output bytes per ABBA graph time, "
                                "excluding control traffic. Physical HBM traffic may differ.",
                  flops_basis="One FP32 FMA counts as two FLOPs per element.")
    for arm, ms in zip(("incumbent", "candidate"), times, strict=True):
        gbs, tflops = 8 * n / (ms * 1e6), 2 * n / (ms * 1e9)
        if not (math.isfinite(gbs) and math.isfinite(tflops)):
            raise RuntimeError("nonfinite CUDA throughput")
        result[arm + "_effective_hbm_gbs"] = gbs
        result[arm + "_tflops"] = tflops
    result.update(_ncu(arch, profile))
    return result
