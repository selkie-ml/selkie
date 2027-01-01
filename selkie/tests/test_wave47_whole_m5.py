"""No device discovery, Metal launches, or live ANE programs."""
from dataclasses import replace
import os
import subprocess
import sys
from threading import Barrier, Event
from time import monotonic_ns
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.apple_ane import AneLaneManager, emit_linear_chain, wipe_staged
from selkie.backends.cpu_sme import CpuSmeRunner
from selkie.backends.cpu_sme.runner import bf16_affine_to_fp32
from selkie.backends.metal4.hf_q4_engine import HFQ4Episode
from selkie.backends.metal4.runner import Metal4EpisodeSession
from selkie.backends.metal4.whole_m5u_pipeline import EngineOutput, Prefix, Proposal
from selkie.backends.metal4.whole_m5u_serving import (
    WholeM5UServingRuntime, wipe_status_from_ane_bridge, wipe_status_from_cpu_sme,
)
from selkie.runtime.unified_serving import BackgroundChunkPlan, UnifiedTeardownError
from selkie.runtime.whole_chip_conc import WorkloadDemand


GPU = WorkloadDemand("prefill", "gpu", 3., 20., 40)
CPU = BackgroundChunkPlan("host_bg", "cpu", "decode", WorkloadDemand("decode", "cpu", 2., 10., 10), 4)
ANE = BackgroundChunkPlan("accel_bg", "accel", "draft", WorkloadDemand("draft", "accel", 2., 10., 2), 256)
CLEAN = dict(verified_zero=True, allocation_count=2, verify_zero_status=0,
             wiped_bytes=256, residency_detached=True)


def plan(runtime, *chunks):
    return runtime.server.plan_tick(0., primary_demand=GPU, manual_job_ids=("a", "b"), bg_candidates=chunks)


def test_cpu_admission_workers_and_lifecycle():
    runtime = WholeM5UServingRuntime(cpu_session=SimpleNamespace(close=lambda: CLEAN))
    pool = runtime._pool
    calls = []

    def callback():
        with pytest.raises(RuntimeError, match="re-entry"):
            runtime.close_all()
        with pytest.raises(RuntimeError, match="re-entry"):
            runtime.run_tick(p, gpu_fn=lambda: None)
        calls.append(1)
        return 7

    for chunks, chunk_id in (((), None), ((ANE,), None), ((CPU,), "rejected")):
        p = plan(runtime, *chunks)
        assert runtime.run_tick(p, gpu_fn=lambda: 2, cpu_fn=callback, cpu_chunk_id=chunk_id)["cpu"] is None
    assert not calls
    p = plan(runtime, CPU)
    assert runtime.run_tick(p, gpu_fn=lambda: 2, cpu_fn=callback, cpu_chunk_id="decode")["cpu"] == 7
    assert list(runtime.state_history)[-5:] == ["IDLE", "RESERVED", "RUNNING", "DRAINING", "IDLE"]
    assert runtime._pool is pool and runtime.close_all().all_clean
    assert list(runtime.state_history)[-2:] == ["CLOSING", "CLOSED"]
    with pytest.raises(RuntimeError):
        pool.submit(callback)


@pytest.mark.parametrize("failure", [False, True])
def test_unfinished_peer_is_pinned(failure):
    started, release, finished = Event(), Event(), Event()
    closed = []
    runtime = WholeM5UServingRuntime(gpu_close_fn=lambda: closed.append(True))

    def gpu():
        started.set()
        release.wait(2)
        finished.set()

    def cpu():
        if failure:
            assert started.wait(1)
            raise ValueError("injected")

    try:
        start = monotonic_ns()
        with pytest.raises(UnifiedTeardownError) as caught:
            runtime.run_tick(plan(runtime, CPU), gpu_fn=gpu, cpu_fn=cpu, timeout_s=.04)
        assert monotonic_ns() - start < 500_000_000
        assert isinstance(caught.value.original_error, ValueError if failure else TimeoutError)
        assert list(runtime.state_history)[-2:] == ["FAILED", "QUARANTINED"]
        assert runtime.cancelled.is_set() and not runtime.close_all().all_clean
        assert started.is_set() and not closed and not finished.is_set()
    finally:
        release.set()
    assert finished.wait(1) and not closed
    with pytest.raises(RuntimeError):
        runtime.run_tick(plan(runtime), gpu_fn=gpu)


@pytest.mark.parametrize("hf", [False, True])
@pytest.mark.parametrize("device_info", [None, {}, {"live_episodes": 1}])
def test_direct_metal_teardown(hf, device_info):
    raw = dict(wiped_slots=(0, 1), wipe_verified=True, residency_detached=True, wiped_bytes=384,
               verify_zero_status=0, allocation_count=0, quarantine_triggered=False)
    ext = SimpleNamespace(open_episode=lambda *_: object(), close_episode=lambda _: raw)
    if hf:
        engine = SimpleNamespace(ext=ext, config=SimpleNamespace(vocab_size=128), prefill_chunk=64)
        session = HFQ4Episode(engine, 1, 2048, (None, {}, {}, (0, 1), 384))
    else:
        from selkie.lower.execution_plan import StorageClass

        slots = [SimpleNamespace(nbytes=n, storage=StorageClass.CTRL_IO) for n in (256, 128)]
        tape = SimpleNamespace(slots=slots, rcb_slot=0, out_slot=1, wipe_slots=(0, 1))
        session = Metal4EpisodeSession(ext, object(), SimpleNamespace(plans=(tape,)))
    assert session.live_episodes == 1
    runtime = WholeM5UServingRuntime(gpu_session=session, gpu_receipt_kind="metal4",
                                     gpu_device_info_fn=None if device_info is None else lambda: device_info)
    report = runtime.close_all()
    assert session.live_episodes == 0
    assert report.gpu.live_resources["live_episodes"] == (device_info or {}).get("live_episodes", 0)
    assert report.all_clean == (not device_info)


def test_fail_closed_receipts():
    assert not WholeM5UServingRuntime().close_all().all_clean
    assert not wipe_status_from_cpu_sme(dict(CLEAN, wiped_bytes=0)).clean
    assert not wipe_status_from_cpu_sme(dict(CLEAN, wiped_bytes=2)).clean
    assert not wipe_status_from_cpu_sme(dict(CLEAN, allocated_bytes=512)).clean
    raw = dict(CLEAN, live_iosurfaces=0, live_models=0, live_events=0)
    assert not wipe_status_from_ane_bridge(raw).clean
    raw.update(temp_wipe_status=0)
    assert wipe_status_from_ane_bridge(raw).clean
    for change in (dict(temp_wipe_status=1), dict(temp_wipe_status=None),
                   dict(wiped_allocation_count=1), dict(ane_temp_dirs_remaining=1),
                   dict(unsatisfied_gpu_waits=1), dict(cleanup_errors=["failed"])):
        assert not wipe_status_from_ane_bridge(dict(raw, **change)).clean
    for key in ("wiped_bytes", "live_models", "live_events", "live_iosurfaces"):
        assert not wipe_status_from_ane_bridge({k: v for k, v in raw.items() if k != key}).clean


@pytest.mark.parametrize("chunk", [CPU, ANE])
def test_prefill_decode_records_once(chunk):
    runtime = WholeM5UServingRuntime(cpu_session=SimpleNamespace(close=lambda: CLEAN))
    sync = Barrier(2, timeout=1)

    def work(job, count):
        sync.wait()
        return EngineOutput(job, {job: count})

    with runtime:
        result = runtime.run_prefill_decode(plan(runtime, chunk), prefill=lambda: work("a", 64),
                                            decode=lambda: work("b", 4), deadline_ns=monotonic_ns()+10**9)
        assert result["gpu_waits"] == 0 and result["overlap_ms"] > 0
        assert result["receipt"].bg_completed == (chunk.chunk_id,)
        metrics = runtime.server.metrics
        assert (metrics.total_ticks, metrics.total_prefilled_tokens, metrics.total_accepted_tokens) == (1, 64, 4)


def test_two_cohorts_exact_partial_and_stale():
    runtime = WholeM5UServingRuntime(cpu_session=SimpleNamespace(close=lambda: CLEAN))
    roots = (Prefix("a", 5), Prefix("b", 6))
    runtime.set_cohorts(roots, Proposal("a", 5, (1, 2), ("d1", "d2")))

    def tick(expected, tokens, next_tokens, version_offset=0):
        sync = Barrier(2, timeout=1)

        def verify(root, suffix):
            sync.wait()
            assert root.cohort == expected
            return Proposal(root.cohort, root.version + version_offset, tokens, tuple(map(str, tokens)))

        def draft(root):
            sync.wait()
            assert root.cohort != expected
            return Proposal(root.cohort, root.version, next_tokens, next_tokens)

        result = runtime.run_verify_draft(plan(runtime, CPU), verify=verify, draft=draft,
                                          deadline_ns=monotonic_ns()+10**9)
        assert result["gpu_waits"] == 0
        return result

    with runtime:
        exact = tick("a", (1, 2), (3, 4, 5))
        assert exact["matched"] == 2 and exact["corrective_token"] is None
        assert runtime.cohorts.roots[1] == Prefix("a", 6, (1, 2), ("1", "2"))
        partial = tick("b", (3, 7, 5), (6,))
        assert partial["matched"] == 1 and partial["rolled_back"] == 2
        assert partial["gpu"].kv == ("3", "7")
        assert partial["corrective_token"] == 7 and partial["emitted"] == (3, 7)
        assert runtime.cohorts.roots[1] == Prefix("b", 7, (3, 7), ("3", "7"))
        stale = tick("a", (6,), (8,), -1)
        assert stale["gpu"] is None
        assert stale["stale"] and stale["rolled_back"] == 1 and not stale["emitted"]
        assert runtime.cohorts.roots[1].version == 6
        assert runtime.server.metrics.total_accepted_tokens == 4
        assert runtime.server.metrics.total_ticks == 3


def test_stale_sealed_kv_and_stale_draft_never_published():
    runtime = WholeM5UServingRuntime(cpu_session=SimpleNamespace(close=lambda: CLEAN))
    runtime.set_cohorts((Prefix("left", 2), Prefix("right", 8)),
                        Proposal("left", 1, (1,), ("stale",)))
    with runtime:
        result = runtime.run_verify_draft(
            plan(runtime, ANE), deadline_ns=monotonic_ns()+10**9,
            verify=lambda *_: pytest.fail("stale verifier input"),
            draft=lambda root: Proposal(root.cohort, 7, (2,), ("late",)))
        assert result["stale"] and result["stale_draft"]
        assert result["gpu"] is result["ane"] is runtime.cohorts.pending is None
        assert not result["receipt"].bg_outputs_verified
        assert not runtime.server.metrics.total_accepted_tokens


def test_expired_absolute_deadline_prevents_submission():
    runtime = WholeM5UServingRuntime(cpu_session=SimpleNamespace(close=lambda: CLEAN))
    calls = []
    with pytest.raises(UnifiedTeardownError) as failed:
        runtime.run_prefill_decode(plan(runtime, CPU), prefill=lambda: calls.append("gpu"),
                                   decode=lambda: calls.append("cpu"), deadline_ns=monotonic_ns()-1)
    assert isinstance(failed.value.original_error, TimeoutError) and not calls
    assert not runtime.server.metrics.total_ticks and runtime.close_all().all_clean


def test_bf16_affine_and_fast_pool():
    bits = np.array([1, 0x8001, 0xbf80, 0x3f00, 0x3e80, 0x8000], np.uint16)
    floats = bf16_affine_to_fp32(bits)
    np.testing.assert_array_equal(floats.view(np.uint32), bits.astype(np.uint32) << 16)
    assert list(floats[2:5]) == [-1, .5, .25]
    assert not np.array_equal(floats, bits.view(np.float16))
    cpu = CpuSmeRunner(fast_only=True)
    ext = cpu.ext
    assert ext is not None
    cap = cpu.device_info()["fast_tier_workers"]
    assert cpu.workers == min(10, cap) and CpuSmeRunner(200, fast_only=True).workers == cap <= 12
    assert ext.worker_count(100, 32, True) == cap
    assert ext.worker_count(100, 0, True) == cpu.workers
    wide_cap = cpu.device_info()["wide_tier_workers"]
    assert ext.worker_count(100, 32, False) == min(32, wide_cap)
    assert ext.worker_count(100, wide_cap + 1, False) == wide_cap
    before = cpu.device_info()["wide_pool_allocated"]
    x = np.ones((4, 64), np.float32)
    ids = np.zeros((4, 1), np.int32)
    codes = np.full((1, 8, 8), 0x11111111, np.uint32)
    scale = np.full((1, 8, 1), 0x3f00, np.uint16)
    bias = np.full_like(scale, 0xbe80)
    with cpu.open_episode() as session:
        with cpu.decode_step():
            first = cpu.moe_gemv_q4_g64(x, ids, codes, scale, bias)
        assert np.all(first == 16)
        count = len(session.slabs)
        with cpu.decode_step():
            assert first is cpu.moe_gemv_q4_g64(x, ids, codes, scale, bias)
        assert count == len(session.slabs)
        assert cpu.device_info()["actual_workers"] == cpu.workers
        cpu.rmsnorm(x)
        cpu.prepare_gemm(x, x.T, "fp32")()
        cpu.export_gemm_vtable(x, x.T, kind="fp32", workers=32)
    assert not first.any() and session.receipt.verified_zero
    info = cpu.device_info()
    assert info["wide_pool_allocated"] == before and info["actual_workers"] <= cap
    if cpu.workers > 1:
        assert info["wake_generations"] > 0
    assert info["qos_errors"] == 0
    for bad in (np.full_like(scale, 0x7fc1), scale.astype(np.int16), scale[:, :-1],
                np.ndarray(scale.shape, np.uint16, bytearray(scale.nbytes+1), offset=1)):
        with pytest.raises(ValueError):
            cpu.moe_gemv_q4_g64(x, ids, codes, bad, bias)
    cpu.ext = None
    assert np.all(cpu.moe_gemv_q4_g64(x, ids, codes, scale, bias) == 16)


class FakeAne:
    def __init__(self, artifact, fault=None):
        self.artifact = artifact
        self.fault = fault
        self.handles = []

    def compile_program(self, *args):
        handle = 1 if self.fault == "handle" else len(self.handles)+1
        self.handles.append(handle)
        return handle

    def program_info(self, handle):
        key = 1 if self.fault == "descriptor" else handle
        return dict(hexStringIdentifier=f"AA_bb_{key}", instance_salt=handle,
                    logical_digest=self.artifact.digest_sha256, weight_dtype="fp16",
                    input_shape=self.artifact.input_shape, output_shape=self.artifact.output_shape)

    def open_episode(self, programs, *, depth, scrub):
        assert len(set(programs)) == 2 and scrub
        return depth

    def run_async_pipeline(self, ep, arrays, depth):
        assert depth <= ep
        return [a.copy() for a in arrays], dict(lanes=2, depth=depth)

    def close_episode(self, ep):
        return dict(CLEAN, wiped_bytes=ep*8192, wiped_slots=tuple(range(ep*2)), allocation_count=ep*4,
                    temp_wipe_status=0, quarantine_triggered=False)

    def unload_program(self, handle):
        return dict(self.program_info(handle), temp_wipe_status=0, quarantined=False,
                    temp_bytes_wiped=128, ane_temp_dirs_remaining=0, cleanup_errors=[])

    def device_info(self):
        return dict(live_iosurfaces=0, live_models=0, live_episodes=0, live_events=0,
                    outstanding_waits=0, quarantined=False, temp_wipe_status=0)


def test_dual_lane_identity_generation_and_scrub():
    artifact = emit_linear_chain([np.eye(32, dtype=np.float16)])
    for fault in ("handle", "descriptor"):
        with pytest.raises(ValueError, match="aliased"):
            AneLaneManager(artifact, ext=FakeAne(artifact, fault))
    for kwargs in (dict(depth=5), dict(depth=0), dict(scrub=False),
                   dict(weight_dtype="bf16"), dict(placement="dual_verified")):
        with pytest.raises(ValueError):
            AneLaneManager(artifact, ext=FakeAne(artifact), **kwargs)
    with pytest.raises(ValueError):
        AneLaneManager(replace(artifact, spatial_bucket=16), ext=FakeAne(artifact))
    manager = AneLaneManager(artifact, depth=2, ext=FakeAne(artifact))
    x = np.ones(artifact.input_shape, np.float16)
    for bad in (bytes(x.nbytes), x[:, ::2], x.astype(np.float32), bytearray(18)):
        with pytest.raises(ValueError):
            manager.run_autonomous_burst([bad])
    items = [bytearray(x), memoryview(bytearray(x)), x]
    batch = manager.run_autonomous_burst(items)
    assert batch["placement"] == "dual_unbound"
    assert all(not any(memoryview(a).cast("B")) for a in items)
    assert all(np.all(y == 1) for y in batch["outputs"])
    manager.release(batch["generation"])
    assert all(not y.any() for y in batch["outputs"])
    with pytest.raises(ValueError, match="stale"):
        manager.release(batch["generation"])
    receipt = manager.close()
    assert len(receipt["unloads"]) == 2 and wipe_status_from_ane_bridge(receipt).clean


@pytest.mark.parametrize("fault", [None, "name", "link", "inode", "hardlink"])
def test_staging_receipt(tmp_path, fault):
    directory = tmp_path / ("DE__ad" if fault == "name" else "Aa00_bEEF_91")
    directory.mkdir()
    stage = directory / "weights"
    stage.mkdir()
    file = stage / "weight.bin"
    file.write_bytes(b"x"*70001)
    if fault == "link":
        (stage / "link").symlink_to(file)
    if fault == "hardlink":
        os.link(file, tmp_path / "other")
    entry = directory.stat()
    with file.open("rb") as stream:
        receipt = wipe_staged(directory, entry.st_dev, entry.st_ino + (fault == "inode"))
        if fault:
            assert receipt["cleanup_errors"] and receipt["temp_wipe_status"]
            assert receipt["ane_temp_dirs_remaining"] == 1
        else:
            assert stream.read() == bytes(70001)
            assert receipt == dict(temp_wipe_status=0, wiped_bytes=70001, cleanup_errors=[],
                                   ane_temp_dirs_remaining=0)


def test_import_blocker():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('torch', 'mlx'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from selkie.backends.metal4 import whole_m5u_serving
from selkie.backends import cpu_sme, apple_ane
assert not {'torch', 'mlx'}.intersection(sys.modules)
"""], check=True, timeout=5)
