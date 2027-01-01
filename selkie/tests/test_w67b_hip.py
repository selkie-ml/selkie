"""Offline MI300X cert. Real profiler events and separately identified modeled event batches."""
from dataclasses import replace
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
from timeit import repeat
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.rocm_hip import counter_capture as capture, graph_runner, kernels, learn, learn_probes as probes
from selkie.backends.rocm_hip.serve_adapter import load_cached_rocm_calibration
from selkie.runtime.learn_calibration import resolve_physical_ceilings
from selkie.runtime.learn_contracts import CHANNELS, KernelAttrsV1, RoofPacket, RoofRequest
from selkie.runtime.learn_registry import inspect_capabilities, resolve_learning_backend
from selkie.runtime.learn_session import LearningSession

DATA = json.loads((Path(__file__).parent / "fixtures/w67b_mi300x.json").read_text())
DIGEST = "a" * 64


class Replay:
    stream = 7
    closed = dirty = False

    def __init__(self):
        self.device = DATA["device"].copy()
        self.learn_probes = self
        self.calls, self.allocations, self.wiped = {}, {}, set()

    def info(self):
        return self.device

    def close(self):
        self.closed = True

    def sample_telemetry(self):
        return DATA["telemetry"]

    def query_kernel_attrs(self, op, variant, dims, block_threads, dynamic_smem_bytes):
        return KernelAttrsV1("rocm_hip", op, DIGEST, block_threads, dynamic_smem_bytes,
                             20, 0, 0, 1024, 4, 2048, 64, "cu")

    def alloc(self, n):
        ptr = (len(self.allocations)+1) << 32
        self.allocations[ptr] = n
        return ptr

    def fill(self, ptr, n):
        assert self.allocations[ptr] == n
        self.wiped.add(ptr)

    def download(self, ptr, n, dtype):
        assert (ptr >> 32) << 32 in self.wiped
        return np.broadcast_to(np.uint8(self.dirty), n)

    def sync(self):
        pass

    def free(self, ptr):
        self.allocations.pop(ptr)

    def selkie_hip_init(self, s, src, dst, grid, arena):
        assert s == 7 and grid == self.device["multiProcessorCount"]*8 and arena == 768 << 20
        self.anchors = 0
        return 0

    def _emit(self, name, times, inner=1):
        b = self.calls.get(name, 0)
        self.calls[name] = b+1
        times[:] = [t*inner for t in DATA["blocks"][b][name]]
        return 0

    def selkie_hip_graph_sweep(self, s, pin, pout, k, serial, warmups, repeats, inner, times, control):
        assert inner == 16 and repeats == 15 and warmups == 6
        if control is not None:
            control[:] = [t for pair in DATA["perturbation_pairs"] for t in pair]
            times[:] = DATA["anchor_before"]
            return 0
        if serial and k == 128:
            self.anchors += 1
            if self.anchors in (1, 5):
                times[:] = [t*inner for t in DATA["anchor_before" if self.anchors == 1 else "anchor_after"]]
                return 0
        return self._emit(("serial_1x1_cap" if serial else "forkjoin_4lane") + f"_{k}", times, inner)

    def selkie_hip_direct_launch(self, s, pin, pout, k, warmups, repeats, inner, times):
        assert inner == 4
        return self._emit(f"direct_launch_{k}", times, inner)

    def selkie_hip_bw_sweep(self, s, src, dst, sink, grid, arena, rb, wb, cursor, warmups, repeats, times):
        assert (arena // max(rb, wb)-1)*max(rb, wb) >= 512 << 20
        return self._emit(f"bw_{rb >> 20}_{wb >> 20}", times)


def test_profile_and_discovery(monkeypatch):
    p = learn.mi300x_table_profile()
    assert (p.key.backend, p.key.arch, p.key.partition, p.key.cores, p.cache_bytes) == (
        "rocm_hip", "gfx942", "VF", 304, 32 << 20)
    assert (p.dram_read_gbs, p.dram_write_gbs, p.dram_rw_gbs, p.issue_us, p.serial_drain_us,
            p.graph_us) == pytest.approx((4524.87, 4788.59, 3698.23, 1.4987, 1.3919, 7.5847), rel=.0001)
    monkeypatch.setattr(Path, "exists", lambda self: False)
    assert learn.open_calibration_backend() is None
    assert learn.open_learning_backend("cuda_cute", collector=Replay()) is None
    d = Replay()
    d.device["multiProcessorCount"] = 152
    b = learn.open_calibration_backend(p, driver_factory=lambda: d)
    assert b.identity().sku.n_cores == 152 and b.device_ceilings is None
    assert b.identity().profile.key.dies == 1
    assert inspect_capabilities(b).roof_channels == frozenset(CHANNELS)
    b.close()
    assert d.closed
    for key, value in (("warpSize", 32), ("gcnArchName", "gfx950"), ("multiProcessorCount", 0)):
        d = Replay()
        d.device[key] = value
        with pytest.raises(ValueError):
            learn.RocmLearningBackend(collector=d).identity()


@pytest.mark.parametrize("changes", [
    dict(name="AMD Instinct MI300A", multiProcessorCount=228),
    dict(name="AMD Instinct MI300X"),
    dict(partition="CPX"),
    dict(totalGlobalMem=96 << 30),
    dict(multiProcessorCount=228),
])
def test_unverified_gfx942_has_no_bandwidth_ceiling(tmp_path, changes):
    d = Replay()
    del d.device["partition"]
    d.device.update(changes)
    backend = learn.RocmLearningBackend(collector=d)
    profile = backend.identity().profile
    assert profile.key.partition == changes.get("partition", "unknown") and profile.key.dies == 1
    assert profile.key.sku != "mi300x_gfx942" and backend.device_ceilings is None
    assert resolve_physical_ceilings(profile).source == "unknown"
    with LearningSession(root=tmp_path, backend=backend) as session:
        fit = session.calibrate()
        assert fit.bw_accepted is False and fit.ceilings.source == "unknown"


def test_hip_cert(tmp_path):
    d = Replay()
    backend = learn.open_calibration_backend("rocm_hip", collector=d)
    identity = backend.identity()
    assert identity.profile.key.device_uuid == "0000:fd:00.0" and identity.sku.vendor == "amd"
    packets = []
    backend.fit_calibration = lambda packet, **kw: packets.append(packet) or {}
    with LearningSession(root=tmp_path, backend=backend) as session:
        fit = session.calibrate()
        assert fit, session.calibration_provenance
        assert fit.channels == CHANNELS and fit.persistable, fit.decisions
        assert fit.provenance.state == "FULL_CALIBRATED"
        assert max(x.candidate_mape for x in fit.decisions) <= .015
        p = session._profile()
        assert (p.dram_read_gbs, p.dram_write_gbs, p.dram_rw_gbs) == pytest.approx((4525, 4789, 3698), rel=.01)
    packet, = packets
    assert not d.allocations and len(d.wiped) == 5 and set(d.calls.values()) == {3}
    assert RoofPacket.from_dict(packet.to_dict()) == packet
    assert packet.ceilings.dram_read_gbs == 5300 and packet.launch_diagnostics.drain_kind == "incremental"
    assert packet.clock_core_mhz == 2060 and packet.temperature_c == 57
    samples = packet.training + packet.validation
    assert len(set(s.group_id for s in samples)) == len(samples) == 60
    for s in samples:
        a = s.static_attrs
        assert len(s.raw_us) == 15 and a["kernel_attrs"]["core_kind"] == "cu"
        assert s.perturbation_pct == pytest.approx(.4, abs=.001) and 0 < abs(s.anchor_drift_pct) < 2
        if a.get("streaming_proof"):
            assert (a["rotation_slots"]-1)*max(a["read_bytes"], a["write_bytes"]) >= 512 << 20
        elif a["dispatch_mode"] == "graphed":
            assert a["nodes"] - a["lanes"] == a["edges"]
    assert load_cached_rocm_calibration(identity.profile, root=tmp_path).channels == CHANNELS
    warm = learn.RocmLearningBackend(collector=Replay())
    with LearningSession(root=tmp_path, backend=warm) as session:
        assert session.calibrate().channels == CHANNELS and session._cache_hit
        assert median(repeat(session.calibrate, number=20, repeat=5))/20 < .001
        assert not warm.driver.calls


def test_wipe_failure_closes_session(tmp_path):
    d = Replay()
    d.dirty = True
    session = LearningSession(root=tmp_path, backend=learn.RocmLearningBackend(collector=d))
    with pytest.raises(learn.TeardownWipeError):
        session.calibrate()
    assert session._closed and not d.allocations


def test_dirty_wipe_survives_all_free_errors(tmp_path):
    class Faulty(Replay):
        dirty = True

        def free(self, ptr):
            super().free(ptr)
            raise RuntimeError("release reported an error")

        def close(self):
            super().close()
            raise RuntimeError("driver close failed")

    d = Faulty()
    session = LearningSession(root=tmp_path, backend=learn.RocmLearningBackend(driver_factory=lambda: d))
    with pytest.raises(learn.TeardownWipeError, match="nonzero") as error:
        session.calibrate()
    assert session._closed and d.closed and not d.allocations and len(d.wiped) == 5
    assert sum("release reported" in note for note in error.value.__notes__) == 5
    assert "driver close failed" in error.value.__notes__[-1]


def test_resources_and_fallback():
    class Image:
        def selkie_hip_kernel_attrs(self, op, variant, dims, threads, shared, out):
            assert op == b"q4_bf16_m64" and variant == 2 and dims[0] == 64 and threads == 128
            out._obj.regs = 128
            out._obj.occupancy_blocks_per_sm = 2
            out._obj.valid_mask = probes.VALID_REGS | probes.VALID_OCC
            return 0

    assert ct.sizeof(probes.SelkieHipAttrsV1) == 48
    driver = object.__new__(graph_runner.LiveHipGraphDriver)
    driver._capturing = False
    driver.kernels = None
    driver.learn_workload = Image()
    provenance = {}
    attrs = driver.query_kernel_attrs("q4_bf16_m64", 2, (64, 4096, 4096), 128, metadata=DATA["q4_bf16_m64"],
                                      image_digest=DIGEST, provenance=provenance)
    assert attrs.local_bytes == 124 and attrs.regs == 128 and attrs.static_smem_bytes == 32768
    assert provenance["regs"] == "hip_runtime" and provenance["local_bytes"] == "hsaco_metadata"
    assert probes.parse_hsaco_metadata_attrs(".private_segment_fixed_size: 124\n.vgpr_count: 128") == {
        "local_bytes": 124, "regs": 128}


def test_real_rocprof_dispatches():
    evidence = capture.RocmCaptureEvidence("cold_flushed_micro", "pass4", "mfma", True, 512 << 20,
                                           cache_bytes=256 << 20, perturbation_pct=.5)
    records = capture.parse_rocprof_csv(DATA["rocprof_csv"], evidence=evidence)
    assert records == capture.parse_rocprof_json(DATA["rocprof_sdk_json"], evidence=evidence)
    q4, gemm = records
    assert (q4.scratch_bytes, q4.registers_per_thread) == (124, 128)
    assert (q4.tensor_unit_pct, gemm.tensor_unit_pct) == pytest.approx((.53, 8.26), abs=.005)
    assert q4.capture_source == "rocprofv3" and q4.capture_mode == evidence.mode
    assert "run_id=pass4" in q4.op_ids and "process_id=112539" in q4.op_ids
    sku = learn.RocmLearningBackend(collector=Replay()).identity().sku
    sample = capture.rocm_record_to_counter_sample(q4, sku=sku, kernel_class="dense_stream", group_id="q",
        candidate_id="q4", tier="tier0_calibration", diagnostic_only=False)
    assert sample.tier == "tier1_diagnostic" and sample.diagnostic_only and q4.reg_spill_gbs is None


def test_evidence_and_instances():
    e = capture.RocmCaptureEvidence("cold_flushed_micro", "r", "p", True, 20, cache_bytes=10)
    assert capture.resolve_rocm_capture_mode(None) == "hot_isolated_invalid"
    for changes in (dict(flush_bytes=19), dict(per_iter_flush=False), dict(flush_bytes=1, cache_bytes=0)):
        assert capture.resolve_rocm_capture_mode(replace(e, **changes)) == "hot_isolated_invalid"
    for changes in (dict(run_id=" "), dict(pass_id=""), dict(cache_bytes=-1), dict(whole_graph_verified=True),
                    dict(mode="in_situ_whole_graph"), dict(perturbation_pct=float("nan"))):
        with pytest.raises(ValueError):
            capture.resolve_rocm_capture_mode(replace(e, **changes))
    graph = capture.RocmCaptureEvidence("in_situ_whole_graph", "r", "p", whole_graph_verified=True)
    row = dict(kernel_name="gemm", dispatch_id=3, duration_ns=1500, counter_name="FETCH_SIZE", counter_value=9)
    for rows, kib in (([row, row], 9), ([dict(row, instance_id=i) for i in range(2)], 18)):
        rec, = capture.parse_rocprof_json(rows, evidence=graph)
        assert rec.bytes_accessed == kib*1024 and rec.capture_mode == graph.mode
        assert dict(rec.extra_vendor_metrics)["dram_read_bytes_from_FETCH_SIZE_KiB"] == kib*1024
    instances = [dict(row, instance_id=i, counter_value=v) for i, v in enumerate((4, 5))]
    for rows in ([row, *instances], [*instances, row], [instances[0], instances[0]]):
        with pytest.raises(ValueError, match="mixed aggregate|duplicate"):
            capture.parse_rocprof_json(rows, evidence=graph)


@pytest.fixture(scope="module")
def host_bridge(tmp_path_factory):
    """Execute the actual dispatch selector and sweep host logic with emulated HIP operations."""
    import re
    import shutil
    from selkie.tests.test_rocm_hip import _HOST_HIP

    if not shutil.which("g++"):
        pytest.skip("requires a C++17 compiler")
    folder = Path(probes.__file__).parent
    bridge = probes.ROCM_LEARN_PROBES_SOURCE.replace(
        '#include "gfx942_kernels.hip"', (folder / "gfx942_kernels.hip").read_text())
    bridge = bridge.replace('#include "transformer.hip"', (folder / "transformer.hip").read_text())
    stub = _HOST_HIP.replace("#pragma once", "") + """
#define SELKIE_QUERY_WORKLOAD
#define __forceinline__ inline
struct hipFuncAttributes {size_t localSizeBytes, sharedSizeBytes; int numRegs, maxThreadsPerBlock;};
constexpr int hipStreamNonBlocking=1, hipEventDisableTiming=2, hipMemcpyDeviceToHost=2;
HIP_STUB(hipFuncGetAttributes)
int hipOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, const void*, int threads, size_t shared) {
    *blocks = shared ? 0 : 1024 / threads;
    return 0;
}
HIP_STUB(hipStreamCreateWithFlags) HIP_STUB(hipEventCreateWithFlags)
HIP_STUB(hipStreamWaitEvent) HIP_STUB(hipGraphGetNodes) HIP_STUB(hipGraphGetEdges)
HIP_STUB(hipGraphExecDestroy)
static bool timed;
static int fault, created, destroyed, untimed, timed_copies, read_grid;
int hipMemsetAsync(void* p, int value, size_t size, hipStream_t) { memset(p,value,size); return 0; }
int hipMemcpy(void* dst, const void* src, size_t size, int) { memcpy(dst,src,size); return 0; }
int hipEventCreate(hipEvent_t *event) { ++created; *event=event; return 0; }
int hipEventRecord(hipEvent_t, hipStream_t) { timed=true; return 0; }
int hipEventDestroy(hipEvent_t) { ++destroyed; return 0; }
int hipStreamSynchronize(hipStream_t) { return fault==2 ? 73 : 0; }
void host_copy(uint4*, uint4*, size_t);
void host_read(uint4*, unsigned long long*, size_t);
"""
    # Shrink the reuse-distance floor to exercise two wraparound slots in 2 KiB.
    bridge = bridge.replace("512ull<<20", "1024ull")
    bridge = bridge.replace("selkie_hip_stream_copy<<<", "host_copy<<<")
    bridge = re.sub(r"selkie_hip_stream_read<<<(\w+),256,0,s>>>", r"read_grid = \1, host_read", bridge)
    source = stub + re.sub(r"<<<.*?>>>|#include <hip/.*?>", "", bridge)
    source += """
void host_copy(uint4* x, uint4* y, size_t n) {
    if (!timed) { ++untimed; memcpy(y,x,n*16); return; }
    ++timed_copies;
    if (fault==1) return;
    if (fault==4 && timed_copies==3) return;
    memcpy(y,x,n*16);
}
void host_read(uint4* x, Word* sink, size_t n) {
    if (!timed) ++untimed;
    if (timed && fault==1) return;
    Word acc=0;
    for (size_t i=0; i<n; ++i) acc ^= fold_vec(x[i]);
    *sink = fault==3 ? 1 : acc;
}
extern "C" int exercise_sweep(int copy, int inject) {
    uint4 src[128]{}, dst[128]{};
    Word sink[4]{};
    double times[3]{};
    blockIdx.x=threadIdx.x=0;
    gridDim.x=blockDim.x=1;
    selkie_hip_init_pattern(src,128,11);
    timed=false; fault=inject; destroyed=untimed=timed_copies=0;
    int reps = inject==4 ? 3 : 2;
    int rc=selkie_hip_bw_sweep(nullptr,src,dst,sink,1,2048,1024,copy?1024:0,0,2,reps,times);
    return untimed==2 && destroyed==2 ? rc : -99;
}
extern "C" int exercise_read_grid(int grid, int inner) {
    uint4 src[256]{}, dst[256]{};
    Word sink[2432*4]{};
    double times[2]{};
    blockIdx.x=threadIdx.x=0;
    gridDim.x=blockDim.x=1;
    selkie_hip_init_pattern(src,256,11);
    timed=false; fault=created=destroyed=untimed=read_grid=0;
    int rc=selkie_hip_bw_sweep_rotating(nullptr,src,dst,sink,grid,4096,1024,0,0,2,2,inner,times);
    if (rc || created!=2 || destroyed!=created || untimed!=2) return -99;
    return read_grid;
}
"""
    image = tmp_path_factory.mktemp("host_hip") / "query.so"
    subprocess.run(["g++", "-std=c++17", "-Werror", "-x", "c++", "-shared", "-fPIC", "-o", image, "-"],
                   check=True, input=source, text=True)
    return ct.CDLL(str(image))


def test_actual_launch_geometry_and_image(host_bridge, tmp_path):
    deployed = tmp_path / "libgfx942_kernels.so"
    deployed.write_bytes(b"deployed workload image")
    driver = object.__new__(graph_runner.LiveHipGraphDriver)
    driver._capturing = False
    driver._kernel_flags = ()
    driver.kernels = SimpleNamespace(_name=str(deployed))
    driver.learn_workload = host_bridge
    prepared = object.__new__(kernels.Prepared)
    prepared.name, prepared.panels, prepared.driver = "rmsnorm", (), driver
    prepared.steps = [kernels.Launch(prepared.name, "", (1, 256))]
    attrs, = prepared.query_kernel_attrs(2)
    facts, = prepared.kernel_resource_facts(2, key_digest=DIGEST, schedule_digest=DIGEST)
    assert attrs.block_threads == facts.threads_per_group == 64
    assert attrs.occupancy_blocks_per_sm == 16 and facts.source == "runtime"
    assert attrs.image_digest == facts.executable_digest == sha256(deployed.read_bytes()).hexdigest()
    assert prepared.query_kernel_attrs(0)[0].block_threads == 256


@pytest.mark.parametrize("copy", [False, True])
def test_hip_warmups_cannot_substitute_for_timed_work(host_bridge, copy):
    assert host_bridge.exercise_sweep(copy, 0) == 0
    assert host_bridge.exercise_sweep(copy, 2) == 73  # Failed teardown after a valid checksum.
    if copy:
        assert host_bridge.exercise_sweep(1, 4) == -5  # Final timed copy suppressed after ring wrap.
    else:
        assert host_bridge.exercise_sweep(copy, 3) == -5  # Nonzero, incorrect reduction.
    d = Replay()
    d.selkie_hip_bw_sweep = lambda *args: host_bridge.exercise_sweep(copy, 1)
    backend = learn.RocmLearningBackend(collector=d)
    request = RoofRequest(backend.identity().key.digest, DIGEST, backend.probe_source_digest,
                          "selkie.learn.roof.v2", ("bw",), cold_proof=backend.cold_proof,
                          arena_bytes=backend.arena_bytes)
    with pytest.raises(RuntimeError, match=r"verification failed \(-5\)"):
        backend.calibration_packet(request, deadline_ns=2**63-1)
    assert not d.allocations


def test_pass_propagates_evidence_and_timeout(monkeypatch, tmp_path):
    e = capture.RocmCaptureEvidence("hot_isolated_invalid", "session", "pmc")
    for claim in (replace(e, mode="in_situ_whole_graph", whole_graph_verified=True),
                  replace(e, mode="cold_flushed_micro", per_iter_flush=True, flush_bytes=1024, cache_bytes=512)):
        with pytest.raises(ValueError, match="isolated"):
            capture.run_rocprof_capture("bench", "q4_bf16_m64", tmp_path, evidence=claim)

    def run(cmd, *, check, timeout):
        assert timeout == 9 and check
        out = Path(cmd[cmd.index("--output-directory")+1])
        (out / "counter_collection.csv").write_text(DATA["rocprof_csv"])

    monkeypatch.setattr(capture.subprocess, "run", run)
    records = capture.run_rocprof_capture("bench", "q4_bf16_m64", tmp_path, variant=2, evidence=e, timeout_s=9)
    assert all(r.capture_mode == e.mode and "pass_id=pmc" in r.op_ids for r in records)


@pytest.mark.parametrize("failure", [
    subprocess.CalledProcessError(1, "hipcc", output="compile output", stderr="compile error"),
    subprocess.TimeoutExpired("hipcc", 120, output=b"compile output", stderr=b"compile error")])
def test_hipcc_failure_during_discovery(monkeypatch, tmp_path, failure):
    calls = []

    def fail(cmd, **kw):
        assert cmd[0] == "/usr/bin/hipcc" and kw["timeout"] == 120
        assert kw["check"] and kw["capture_output"] and kw["text"]
        calls.append(cmd)
        raise failure

    monkeypatch.setattr(Path, "exists", lambda path: True)
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(graph_runner, "_build_dir", lambda: SimpleNamespace(name=tmp_path))
    monkeypatch.setattr(subprocess, "run", fail)
    graph_runner.build.cache_clear()
    assert resolve_learning_backend("rocm_hip") is None and len(calls) == 1
    with pytest.raises(RuntimeError) as error:
        graph_runner.build("libhip_graph.so")
    assert error.value.__cause__ is failure
    assert "compile error" in str(error.value) and "compile output" in str(error.value)


@pytest.mark.skipif(not Path("/usr/bin/hipcc").is_file(), reason="requires hipcc")
@pytest.mark.parametrize("target", ["libhip_learn_probes.so", "libhip_learn_workload.so"])
def test_native_hip_compile_and_link(target):
    assert graph_runner.build(target).stat().st_size > 0


def test_hip_dirty_wipe_and_failing_close_fn(tmp_path):
    closed = []

    def fail_close():
        closed.append(1)
        raise TimeoutError("HIP backend close hung")

    d = Replay()
    d.dirty = 1
    backend = learn.RocmLearningBackend(collector=d, close_fn=fail_close)
    with LearningSession(root=tmp_path, backend=backend) as session:
        with pytest.raises(learn.TeardownWipeError) as err:
            session.calibrate()
        assert session._closed and backend._closed and len(closed) == 1
        assert not d.allocations
        assert any("backend close also failed" in note for note in getattr(err.value, "__notes__", ()))


def test_hip_explicit_identity_preserves_device_ceilings(tmp_path):
    discovered = learn.RocmLearningBackend(collector=Replay())
    ident = discovered.identity()
    assert discovered.device_ceilings is not None
    explicit = learn.RocmLearningBackend(collector=Replay(), identity=ident)
    assert explicit.identity() == ident
    assert explicit.device_ceilings == discovered.device_ceilings
    with LearningSession(root=tmp_path, backend=explicit) as session:
        fit = session.calibrate()
        assert fit.channels == CHANNELS and fit.persistable
        assert fit.provenance.state == "FULL_CALIBRATED"


def test_hip_workload_build_freezes_flags(monkeypatch, tmp_path):
    recorded = []

    def fake_run(cmd, **kw):
        recorded.append(cmd)
        Path(cmd[cmd.index("-o") + 1]).write_bytes(b"so")

    monkeypatch.setattr(graph_runner, "_build_dir", lambda: SimpleNamespace(name=tmp_path))
    monkeypatch.setattr(subprocess, "run", fake_run)
    graph_runner.build.cache_clear()
    monkeypatch.setenv("GFX942_GQA_B4_T4", "0")
    flags = graph_runner._kernel_build_flags()
    graph_runner.build("libgfx942_kernels.so", flags)
    monkeypatch.delenv("GFX942_GQA_B4_T4", raising=False)
    graph_runner.build("libhip_learn_workload.so", flags)
    assert all("-DGFX942_GQA_B4_T4=0" in cmd for cmd in recorded)
    graph_runner.build.cache_clear()
