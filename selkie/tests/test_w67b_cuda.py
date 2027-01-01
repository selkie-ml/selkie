"""Hardware-free CUDA calibration through the raw launch ABI and the real admission engine."""
import ctypes as ct
from contextlib import ExitStack
from dataclasses import replace
from statistics import median
import struct
import sys
from timeit import repeat
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from selkie.backends.cuda_cute import counter_driver as driver, graph_runner, learn, sku
from selkie.backends.cuda_cute.counter_capture import cuda_record_to_counter_sample
from selkie.backends.cuda_cute.serve_adapter import load_cached_cuda_calibration
from selkie.backends.rocm_hip.counter_capture import parse_rocprof_json
from selkie.counters import validate_counter_batch
from selkie.runtime.learn_calibration import admit_roof_channels
from selkie.runtime.learn_contracts import CHANNELS, RoofPacket, RoofRequest
from selkie.runtime.learn_registry import resolve_learning_backend
from selkie.runtime.learn_session import LearningSession
from selkie.target import SkuFingerprint
from selkie.tests.test_w67a_admission import B300, L4, GRAPH, SWEEP, durable_receipt


def put(out, value):
    out._obj.value = value
    return 0


def device(name):
    mig = name == B300
    arch = "sm_103a" if mig else "sm_89"
    profile = sku.sku_profile(arch)
    label = "NVIDIA B300 SXM6 AC MIG 1g.34gb" if mig else "NVIDIA L4"
    return dict(arch_target=arch, sm_count=profile.key.cores, l2_bytes=profile.cache_bytes,
                warp_size=32, max_threads_per_sm=2048 if mig else 1536, ram_bytes=profile.ram_bytes,
                device_name=label, mig=mig, mig_parent_telemetry=mig, cuda_driver_version=13020,
                pci_bus_id="0000:43:00.0", device_uuid="MIG-1" if mig else "GPU-2",
                sku=SkuFingerprint("nvidia", arch, label.lower(), profile.key.cores, profile.cache_bytes, 13))


class GraphAPI:
    """Account for graph nodes, worker lanes and native object lifetimes."""
    def __init__(self):
        self.handles = set()
        self.serial = 0
        self.capture = None
        self.graphs = {}
        self.ended = 0

    def create(self, out, *args):
        self.serial += 1
        self.handles.add(self.serial)
        return put(out, self.serial)

    def destroy(self, handle):
        self.handles.remove(handle.value)
        return 0

    cuStreamCreate = cuEventCreate = create
    cuGraphExecDestroy = cuGraphDestroy = cuEventDestroy_v2 = cuStreamDestroy_v2 = destroy
    cuStreamWaitEvent = cuEventRecord = cuStreamSynchronize = cuGraphUpload = lambda *args: 0

    def cuStreamBeginCapture_v2(self, stream, mode):
        assert mode == 1 and self.capture is None
        self.capture = []
        return 0

    def cuStreamEndCapture(self, stream, out):
        self.ended += 1
        self.create(out)
        self.graphs[out._obj.value] = self.capture
        self.capture = None
        return 0

    def cuGraphInstantiateWithFlags(self, out, graph, flags):
        self.create(out)
        self.graphs[out._obj.value] = self.graphs[graph.value]
        return 0

    def cuGraphGetNodes(self, graph, nodes, count):
        return put(count, len(self.graphs[graph.value]))

    def cuGraphGetEdges(self, graph, src, dst, count):
        ops = self.graphs[graph.value]
        return put(count, len(ops)-len(set(lane for lane, _ in ops)))

    def cuGraphLaunch(self, graph, stream):
        self.replayed = self.graphs[graph.value]
        for _, op in self.replayed:
            op()
        return 0


class Replay(driver.CudaTier0Collector):
    """Model event durations from the reported sweep medians. No device storage is required."""
    fault = False

    def __enter__(self):
        self.identity = driver.query_device_identity(0)
        self.name = B300 if self.identity["mig"] else L4
        self.stream = ct.c_void_p(0)
        self.cu = GraphAPI()
        self.cu.cuLaunchKernel = self.dispatch
        self._stack = ExitStack()
        self.memory = {}
        self.seq = self.alloc_count = 0
        self.read = self.write = 0
        self._zero = bytes(4 << 20)
        return self

    def alloc(self, size):
        self.alloc_count += 1
        ptr = self.alloc_count << 32
        self._allocations[ptr] = size
        self._stack.callback(self._allocations.pop, ptr)
        return ptr

    def memset_d8_async(self, ptr, value, size):
        for addr in list(self.memory):
            if ptr <= addr < ptr + size:
                del self.memory[addr]
        if size <= 16:
            self.memory[ptr] = bytes(size)

    def memcpy_dtoh(self, ptr, n):
        if n == 4 << 20:
            return b"fault" if self.fault else self._zero
        if n == 1056 or n == 2080 or n > 1 << 20:
            return bytes(n)
        if n > 1056:
            return self.memory.get(ptr, bytes(n))
        if ptr >> 32 in (4, 5):
            return b"".join(self.memory.get(ptr+i, bytes(8)) for i in range(0, n, 8))
        return self.memory.get(ptr, b"\x0b"*16)[:n]

    def load_module_data(self, image):
        assert image == b"cubin"
        return image

    def query_kernel_resources(self, module, symbol, block_threads):
        return dict(fn=symbol, symbol=symbol, local_bytes=0, regs=22, static_smem_bytes=0,
                    block_threads=block_threads, max_threads_per_block=1024, occupancy_blocks_per_sm=4)

    def dispatch(self, symbol, grid, y, z, threads, ty, tz, shared, stream, params, extra):
        def arg(i, kind=ct.c_uint64):
            return kind.from_address(params[i]).value
        if symbol.endswith("chain_noop"):
            assert grid == threads == 1
            src, dst, tag = map(arg, range(3))

            def apply():
                value = struct.unpack("<Q", self.memory.get(src, bytes(8))[:8])[0]
                self.memory[dst] = struct.pack("<Q", value+tag)
            if self.cu.capture is None:
                apply()
            else:
                self.cu.capture.append((stream.value, apply))
        elif symbol.endswith("stream_read"):
            self.read, self.write = arg(2)*16, 0
            checksum = learn._first_warp_checksum(arg(0) & 0xffffffff, self.read, grid)
            self.memory[arg(1)] = struct.pack("<Q", checksum)
        elif symbol.endswith("stream_write"):
            seed = arg(1, ct.c_uint)
            self.memory[arg(0)] = struct.pack("<4I", *range(seed, seed+4))
            self.read, self.write = 0, arg(2)*16
        elif symbol.endswith("stream_copy"):
            self.memory[arg(1)] = self.memcpy_dtoh(arg(0), 16)
            self.read = self.write = arg(2)*16
        elif symbol.endswith("stream_mixed"):
            self.read, self.write = arg(3)*16, arg(4)*16
            self.memory[arg(1)] = self.memcpy_dtoh(arg(0), 16)
            if self.read > self.write:
                offset = (arg(0) & 0xffffffff) + self.write
                checksum = learn._first_warp_checksum(offset, self.read-self.write, grid)
                self.memory[arg(2)] = struct.pack("<Q", checksum)
            else:
                seed = arg(5, ct.c_uint)
                self.memory[arg(1)+self.read] = struct.pack("<4I", *range(seed, seed+4))
        return 0

    def measure_perturbation_pct(self, workload_fn, **kwargs):
        workload_fn()
        return .48

    def _time(self, launch, warmups, repeats, **kwargs):
        self.read = self.write = 0
        self.cu.replayed = None
        for _ in range(warmups + repeats):
            launch()
        if self.cu.replayed:
            k = len(self.cu.replayed)
            serial = self.cu.replayed[0][0] is None
            values = GRAPH[self.name][int(serial)]
            if k == 48:
                t = (values[0][0] + values[1][0]) / 2
                iqr = min(0.02, (values[0][1] + values[1][1]) / 2)
            elif k == 96:
                t = (values[1][0] + values[2][0]) / 2
                iqr = (values[1][1] + values[2][1]) / 2
            else:
                t, iqr, _ = values[2]
            t *= 16 if serial else 24
        elif self.read or self.write:
            match = [b if self.name == B300 else l for r, w, b, l in SWEEP
                     if (r << 20, w << 20) == (self.read, self.write)]
            if match:
                t, iqr = match[0]
            else:
                # 128M interpolated cleanly between 64M and 192M in SWEEP.
                lo = next((b if self.name == B300 else l) for r, w, b, l in SWEEP
                          if (r << 20, w << 20) == (self.read // 2, self.write // 2))
                hi = next((b if self.name == B300 else l) for r, w, b, l in SWEEP
                          if (r << 20, w << 20) == ((self.read * 3) // 2, (self.write * 3) // 2))
                t, iqr = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        else:
            k = max((p & 0xffff)//8 for p in self.memory if p >> 32 == 5) + 1
            # Synthetic batched repeats around the direct-parallel falsifier slopes.
            t, iqr = 3*(3 + k*(1.8461 if self.name == B300 else 2.4971)), .009
        self.seq += 1
        mid = (repeats - 1) / 2
        return driver._statistics(t*(1+.0001*(self.seq%3)+iqr*(i-mid)/max(1., mid)) for i in range(repeats))


def install(monkeypatch, name):
    def compile_cubin(source, arch, **options):
        assert arch == device(name)["arch_target"] and "#include" not in source
        return b"cubin", "13.2"
    rtc = SimpleNamespace(nvrtcVersion=lambda major, minor: put(major, 13) or put(minor, 2))
    monkeypatch.setattr(driver, "_library", lambda *a: rtc)
    monkeypatch.setattr(driver, "query_device_identity", lambda i: device(name))
    monkeypatch.setattr(driver, "cuda_driver_available", lambda: True)
    monkeypatch.setattr(driver, "compile_cubin_nvrtc", compile_cubin)
    monkeypatch.setattr(driver, "CudaTier0Collector", Replay)
    monkeypatch.setattr(driver, "sample_nvml_telemetry", lambda bus: dict(sm_clock_mhz=2040,
        mem_clock_mhz=6251, temp_c=40, power_limit_mw=72000, raw_throttle_reasons=1, throttle_reasons=0))


@pytest.mark.parametrize("name", (B300, L4))
def test_cuda_cert(monkeypatch, tmp_path, name):
    install(monkeypatch, name)
    assert learn.open_learning_backend("rocm_hip") is None
    backend = resolve_learning_backend("cuda_cute")
    identity = backend.identity()
    assert identity.profile.key.backend == "cuda_cute" and identity.profile.key.sku == name
    assert sku.cuda_device_ceiling_gbs(device(name)) == (917.1 if name == B300 else 300.)
    packets = []
    backend.fit_calibration = lambda packet, **kw: packets.append(packet) or {}
    with LearningSession(backend=backend, root=tmp_path) as session:
        fit = session.calibrate()
        assert fit, session.calibration_provenance
        assert fit.channels == CHANNELS and fit.persistable, fit.decisions
        assert fit.provenance.state == "FULL_CALIBRATED"
        assert max(d.candidate_mape for d in fit.decisions) <= .015
        assert len(backend.kernel_attrs()) == 10 and backend.kernel_attrs("chain_noop").block_threads == 1
    packet, = packets
    assert packet.schema.endswith(".v2") and packet.power_limit_w == 72 and not packet.throttled
    assert RoofPacket.from_dict(packet.to_dict()) == packet
    assert packet.launch_diagnostics.serial_drain_us == pytest.approx(fit.serial_drain_us, abs=.001)
    samples = packet.training + packet.validation
    assert len(set(s.group_id for s in samples)) == len(samples) == 69
    for s in samples:
        a = s.static_attrs
        assert len(s.raw_us) == 21 and s.perturbation_pct == .48 and a["nvml"]["raw_throttle_reasons"] == 1
        assert a["kernel_attrs"]["local_bytes"] == 0 and "fn" not in a and "reg_spill_gbs" not in a
        if a["dispatch_mode"] == "graphed":
            expected_rows = 16 if a["graph_kind"] == "serial_1x1_cap" else 24
            assert a["batch_timing"]["inner_rows"] == expected_rows and a["edges"] == a["nodes"]-a["lanes"]
        elif a.get("streaming_proof"):
            assert a["rotation_slots"] == (576 << 20)//max(a["read_bytes"], a["write_bytes"])
        else:
            assert a["inner_rows"] == 3
    monkeypatch.setattr(driver, "compile_cubin_nvrtc", lambda *a, **kw: pytest.fail("cold probe"))
    assert load_cached_cuda_calibration(identity.profile, root=tmp_path).channels == CHANNELS
    with LearningSession(backend=learn.CudaLearningBackend(), root=tmp_path) as warm:
        assert warm.calibrate().channels == CHANNELS and warm._cache_hit
        assert median(repeat(warm.calibrate, number=20, repeat=5))/20 < (.005 if sys.platform == "win32" else .001)


@pytest.mark.parametrize("raw", (0, 1, 0x117, 0x1ff, 1 << 40, 0xe8))
def test_nvml_telemetry(monkeypatch, raw):
    lib = SimpleNamespace(nvmlInit_v2=lambda: 0, nvmlShutdown=lambda: 0,
        nvmlDeviceGetHandleByPciBusId_v2=lambda bus, out: put(out, 123),
        nvmlDeviceGetCurrentClocksThrottleReasons=lambda handle, out: put(out, raw),
        nvmlDeviceGetPowerManagementLimit=lambda handle, out: put(out, 72000))
    monkeypatch.setattr(driver, "_library", lambda *args: lib)
    t = driver.sample_nvml_telemetry("0000:43:00.0")
    assert (t["raw_throttle_reasons"], t["throttle_reasons"], t["power_limit_mw"]) == (raw, raw & ~0x117, 72000)


def test_graph_cleanup_and_deadline(monkeypatch):
    c = driver.CudaTier0Collector()
    c.cu, c.stream, c._stack = GraphAPI(), ct.c_void_p(0), True

    def fail(*args):
        raise ValueError("dispatch failed")

    with pytest.raises(ValueError, match="dispatch failed"):
        with c.capture_forkjoin_graph(4, [fail]*64):
            pytest.fail("invalid graph")
    assert c.cu.ended == 1 and not c.cu.handles
    with pytest.raises(TimeoutError):
        c.time_graph(fail, deadline_ns=1, clock_ns=lambda: 1)
    monkeypatch.setattr(driver, "sample_nvml_telemetry", lambda bus: {})
    c.identity = dict(pci_bus_id="bus")
    anchors = iter([50., 11., 10., 10., 10.1])
    env = c.stabilize_clocks(lambda: None, anchors.__next__)
    assert env["stable"] and env["windows"] == 5 and not env["nvml_available"]


def test_failed_wipe(monkeypatch, tmp_path):
    install(monkeypatch, L4)
    monkeypatch.setattr(Replay, "fault", True)
    session = LearningSession(backend=learn.CudaLearningBackend(), root=tmp_path)
    with pytest.raises(learn.TeardownWipeError):
        session.calibrate()
    assert session._closed


def test_dirty_wipe_survives_sync_and_cleanup_failures(monkeypatch, tmp_path):
    install(monkeypatch, L4)
    collector = Replay()
    collector.fault = True
    monkeypatch.setattr(driver, "CudaTier0Collector", lambda ordinal: collector)
    monkeypatch.setattr(GraphAPI, "cuStreamSynchronize", lambda *args: 71)
    original = Replay.alloc

    def alloc(self, size):
        ptr = original(self, size)
        if self.alloc_count == 3:
            self._stack.callback(Mock(side_effect=RuntimeError("handle release failed")))
        return ptr

    monkeypatch.setattr(Replay, "alloc", alloc)
    session = LearningSession(backend=learn.CudaLearningBackend(), root=tmp_path)
    with pytest.raises(learn.TeardownWipeError) as error:
        session.calibrate()
    assert session._closed and collector.alloc_count == 5
    assert not collector._allocations and not collector.cu.handles and collector._stack is None
    assert "status 71" in error.value.__notes__[0]
    assert "handle release failed" in error.value.__notes__[1]


@pytest.mark.parametrize("wb, failure", [(192, "stream output"), (0, "read checksum")])
def test_warmups_cannot_substitute_for_timed_work(monkeypatch, wb, failure):
    install(monkeypatch, L4)
    monkeypatch.setattr(learn, "_STREAMS", (("test", 192, wb),))
    original = Replay._time
    suppressed = []

    def skip_timed(self, launch, warmups, repeats, **options):
        if warmups == 0:
            assert (self.read, self.write) == (192 << 20, wb << 20)
            suppressed.append(repeats)
            return driver._statistics([10.] * repeats)
        return original(self, launch, warmups, repeats, **options)

    monkeypatch.setattr(Replay, "_time", skip_timed)
    with pytest.raises(RuntimeError, match=failure):
        learn.run_live_roof_smoke(warmups=3, repeats=3)
    assert suppressed == [2, 1]


@pytest.mark.parametrize("core,memory,raw,persist", [
    (2040, 6251, 4, True), (1450, 6251, 4, False), (1960, 6251, 4, False),
    (1960, 6251, 0, True), (1938, 6251, 0, True), (1937, 6251, 0, False), (2040, 5900, 0, False)])
def test_active_clock_drops(monkeypatch, tmp_path, core, memory, raw, persist):
    install(monkeypatch, L4)
    baseline = dict(sm_clock_mhz=2040, mem_clock_mhz=6251, raw_throttle_reasons=raw,
                    throttle_reasons=0, power_mw=44000)
    # Three stabilization samples, then a dip only in the middle measurement block.
    samples = iter([baseline]*4 + [dict(baseline, sm_clock_mhz=core, mem_clock_mhz=memory), baseline])
    monkeypatch.setattr(driver, "sample_nvml_telemetry", lambda bus: next(samples))
    backend = learn.CudaLearningBackend()
    packets = []
    backend.fit_calibration = lambda packet, **kw: packets.append(packet) or {}
    with LearningSession(root=tmp_path, backend=backend) as session:
        fit = session.calibrate()
        assert fit.persistable is persist
        assert (load_cached_cuda_calibration(backend.identity(), root=tmp_path) is not None) is persist
    packet, = packets
    assert packet.throttled is not persist
    assert all(bool(s.static_attrs["nvml"].get("throttled")) == (s.static_attrs["block_id"] == "1" and not persist)
               for s in packet.training)


def test_foreign_profiler_cannot_enter_cuda_admission():
    packet, options = durable_receipt()
    row = packet.training[0]
    record, = parse_rocprof_json(dict(kernel_name="test", gpu_us=row.duration_us))
    kwargs = dict(sku=row.sku, kernel_class=row.kernel_class, group_id=row.group_id, candidate_id=row.candidate_id,
                  tier="tier0_calibration", diagnostic_only=False, static_attrs=row.static_attrs, raw_us=row.raw_us,
                  anchor_drift_pct=row.anchor_drift_pct, parity_ok=True)
    with pytest.raises(ValueError, match="expected NVIDIA CUDA counter record"):
        cuda_record_to_counter_sample(record, **kwargs)
    # Contradictory capture_backend="rocm_hip" with forged vendor="nvidia" MUST be rejected.
    with pytest.raises(ValueError, match="expected NVIDIA CUDA counter record"):
        cuda_record_to_counter_sample(replace(record, vendor="nvidia", perturbation_pct=0.), **kwargs)
    # Genuine CUDA backend records still cannot promote unsupported profiler sources.
    cuda_rec = replace(record, vendor="nvidia", capture_backend="cuda_cute", perturbation_pct=0.)
    for source in ("rocprofv3", "ncu", "xctrace", "xprof", "perf", "unknown"):
        sample = cuda_record_to_counter_sample(replace(cuda_rec, capture_source=source), **kwargs)
        assert sample.tier == "tier1_diagnostic" and sample.diagnostic_only
        assert not validate_counter_batch([sample]).accepted
        fit = admit_roof_channels(replace(packet, training=(sample, *packet.training[1:])), **options)
        assert not fit.channels and "INVALID_TIER0" in fit.provenance.reasons
    for source in (None, "cupti", "cuda_driver", "cuda_event"):
        passive = replace(cuda_rec, capture_source=source)
        assert cuda_record_to_counter_sample(passive, **kwargs).tier == "tier0_calibration"
        hot = replace(passive, capture_mode="hot_isolated_invalid")
        assert cuda_record_to_counter_sample(hot, **kwargs).diagnostic_only


def test_bound_graph_attrs():
    g = object.__new__(graph_runner.LiveCudaGraphDriver)
    g.lib = SimpleNamespace(cudaGetFuncBySymbol=Mock(side_effect=lambda out, host: put(out, 42)))
    node = SimpleNamespace(kind=graph_runner.CudaGraphNodeKind.KERNEL, grid=(4,1,1), threads=(128,1,1),
        shared_bytes=128, causal_guard=None, deployment=None, kernel_shape=(1,), kernel_name="bound")
    binding = graph_runner.CudaKernelBinding(node.grid, node.threads, 128, lambda *a: (1, ()), lambda *a: True)
    c = driver.CudaTier0Collector()
    c.identity = device(L4)
    c.cu = SimpleNamespace(cuFuncGetAttribute=lambda out, i, fn: put(out, (1024,128,0,16,72)[i]),
        cuOccupancyMaxActiveBlocksPerMultiprocessor=lambda out, fn, n, dyn: put(out, 4))
    facts = g.kernel_resource_facts(node, binding, collector=c, image_digest="a"*64,
                                   key_digest="b"*64, schedule_digest="c"*64)
    assert facts.local_bytes_per_thread == 16 and facts.shared_bytes_per_group == 128


def test_ncu_bytes_and_permissions():
    csv = """ID,Kernel Name,Metric Name,Metric Unit,Metric Value
1,k,gpu__time_duration.sum,ns,80000
1,k,dram__bytes_read.sum,Mbyte,75.86
1,k,dram__bytes_write.sum,Kbyte,1.25
1,k,lts__t_sector_hit_rate.pct,%,8.9
1,k,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,%,45
"""
    run = Mock(return_value=SimpleNamespace(stdout=csv, stderr="", returncode=0))
    options = dict(sku=device(L4)["sku"], manifest={"k": dict(compulsory_read_bytes=1 << 26)},
                   run_fn=run, probe_dram_amplification=1.1, cache_permission=True)
    samples, status = driver.collect_ncu_diagnostic(["bench"], **options)
    assert status["status"] == "ok" and ",".join(driver.NCU_LEARN_METRICS) in run.call_args.args[0]
    sample, = samples
    a = sample.static_attrs
    assert sample.diagnostic_only and sample.tier == "tier1_diagnostic"
    assert (a["dram_read_bytes"], a["dram_write_bytes"]) == (75860000, 1250)
    assert a["read_amplification"] == pytest.approx(1.1304, abs=.0001)
    assert a["relative_dram_amplification"] == pytest.approx(75860000/(1 << 26)/1.1)
    run.return_value.stdout = csv.replace("75.86", "not_numeric")
    assert driver.collect_ncu_diagnostic(["bench"], **options)[1]["status"] == "parse_error"
    run.return_value.stdout = "ERR_NVGPUCTRPERM"
    for _ in range(2):
        assert driver.collect_ncu_diagnostic(["bench"], **options)[1]["status"] == "unavailable_perm"
    assert run.call_count == 3
    driver.reset_ncu_permission_cache()


def test_event_control_is_measured_and_released():
    c = driver.CudaTier0Collector()
    c.cu, c.stream, c._stack = GraphAPI(), ct.c_void_p(0), True
    c.start, c.end = ct.c_void_p(51), ct.c_void_p(52)
    elapsed = [0.]

    def record(event, stream):
        if event is c.start:
            elapsed[0] = 0.
        elif event is not c.end:
            elapsed[0] += .0005
        return 0

    def work():
        elapsed[0] += .1

    c.cu.cuEventRecord = record
    c.cu.cuEventSynchronize = lambda *args: 0
    c._elapsed = lambda out, start, end: put(out, elapsed[0])
    assert c.measure_perturbation_pct(work) == pytest.approx(1, abs=.0001)
    assert not c.cu.handles
    timing = c.time_graph(work)
    assert timing["median_us"] == pytest.approx(100)
    assert timing["batch_us"] == pytest.approx((1600.,)*15)
    assert c.measure_direct_launch(work, launches=64, inner_reps=4)["median_us"] == pytest.approx(6400)


def test_fallback_graph_instantiation_releases_partial_handles():
    c = driver.CudaTier0Collector()
    c.cu, c.stream, c._stack = GraphAPI(), ct.c_void_p(0), True
    c.cu.cuGraphInstantiateWithFlags = None
    c.cu.cuGraphInstantiate = lambda *args: c.cu.create(*args) or 7
    with pytest.raises(RuntimeError, match="status 7"):
        with c.capture_graph(lambda: None):
            pytest.fail("failed graph yielded")
    assert c.cu.ended == 1 and not c.cu.handles


def test_bandwidth_only_and_thermal_overlay(monkeypatch, tmp_path):
    from selkie.runtime.learn_contracts import LearningCapabilities

    install(monkeypatch, L4)
    monkeypatch.setattr(driver, "sample_nvml_telemetry",
                        lambda bus: dict(sm_clock_mhz=1900, mem_clock_mhz=6200, throttle_reasons=0x40))
    backend = learn.CudaLearningBackend()
    backend.capabilities = lambda: LearningCapabilities(frozenset({"bw"}), False, False, False, False, False, True, True)
    with LearningSession(root=tmp_path, backend=backend) as session:
        fit = session.calibrate()
        assert fit.channels == ("bw",) and not fit.persistable
        assert "CONTENTION" in fit.provenance.reasons
        assert load_cached_cuda_calibration(backend.identity(), root=tmp_path) is None


def test_cuda_dirty_wipe_and_failing_close_fn(monkeypatch, tmp_path):
    install(monkeypatch, L4)
    closed = []

    def fail_close():
        closed.append(1)
        raise TimeoutError("backend close hung")

    class DirtyReplay(Replay):
        def __init__(self, ordinal=0):
            super().__init__(ordinal)
            self.fault = True

    monkeypatch.setattr(driver, "CudaTier0Collector", DirtyReplay)
    backend = learn.CudaLearningBackend(close_fn=fail_close)
    with LearningSession(root=tmp_path, backend=backend) as session:
        with pytest.raises(learn.TeardownWipeError) as err:
            session.calibrate()
        assert session._closed and backend._closed and len(closed) == 1
        assert any("backend close also failed" in note for note in getattr(err.value, "__notes__", ()))


def test_cuda_ring_wraparound_missing_final_copy(monkeypatch, tmp_path):
    install(monkeypatch, L4)

    class SkipFinalCopy(Replay):
        def __init__(self, ordinal=0):
            super().__init__(ordinal)
            self.copy_count = 0

        def dispatch(self, symbol, grid, y, z, threads, ty, tz, shared, stream, params, extra):
            if symbol.endswith("stream_copy"):
                self.copy_count += 1
                # Warmups=8 + 20 timed copies run (wrapping the 9-slot 64M ring),
                # then the 29th (final) timed copy is suppressed.
                if self.copy_count == 29:
                    self.read = self.write = ct.c_uint64.from_address(params[2]).value * 16
                    return 0
            return super().dispatch(symbol, grid, y, z, threads, ty, tz, shared, stream, params, extra)

    monkeypatch.setattr(driver, "CudaTier0Collector", SkipFinalCopy)
    backend = learn.CudaLearningBackend()
    identity = backend.identity()
    request = RoofRequest(identity.key.digest, "a"*64, backend.probe_source_digest,
                          "selkie.learn.roof.v2", ("bw",), cold_proof=backend.cold_proof,
                          arena_bytes=backend.arena_bytes)
    with pytest.raises(RuntimeError, match="CUDA stream output mismatch"):
        backend.calibration_packet(request, deadline_ns=2**63-1)
