"""Offline v6e calibration tests. No device discovery or SDK required."""
from collections import Counter
from time import monotonic_ns

import pytest

from selkie.backends.tpu_pallas.counter_capture import (extract_xprof_anchors, normalize_xprof_op,
                                                       sku_calibration_summary)
from selkie.backends.tpu_pallas.learn import TpuLearningBackend, verify_single_executable_contract
from selkie.backends.tpu_pallas.probe_driver import (_FAST_POINTS, _LiveCalibration, dma_ring_vmem_bytes,
    run_tpu_calibration_probes, simulate_dma_ring_schedule)
from selkie.learn_math import Design
from selkie.runtime.learn_calibration import admit_roof_channels, calibration_regime
from selkie.runtime.learn_contracts import RoofPacket, RoofRequest
from selkie.runtime.learn_fit import physical_priors
from selkie.runtime.learn_session import LearningSession


class Driver:
    def __init__(self, *, parity=True, wipe=True, dma4=642.2):
        self.compiles = Counter()
        self.calls = Counter()
        self.parity = parity
        self.wipe_ok = wipe
        self.dma4 = dma4

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def prepare(self, name):
        self.compiles[name] += 1
        size = 128 << 20
        read, write = size/1569, size/1250
        slope = dict(dma2=size/335.5, dma4=size/self.dma4, read=read, write=write, rw=read+write,
                     bf16=2*256**3/166250, int8=2*256**3/207900,
                     dispatch=25190, step=239300)[name]

        def sample(n, rotation):
            self.calls[name, n, rotation] += 1
            return 20000 + n*slope, n if self.parity else -n, n
        return sample


def run(driver, **kw):
    return run_tpu_calibration_probes(driver=driver, deadline_ns=monotonic_ns()+10**9, **kw)


@pytest.mark.parametrize("depth", (2, 4))
def test_dma2_dma4_ring_order(depth):
    events = simulate_dma_ring_schedule(11, depth)
    assert events[:depth] == tuple(("start", i, i) for i in range(depth))
    assert [i for op, i, _ in events if op == "consume"] == list(range(11))
    assert all(s == i % depth for _, i, s in events)


def test_slot_reuse_requires_wait():
    for depth in (1, 2, 4):
        events = simulate_dma_ring_schedule(17, depth)
        for i in range(17-depth):
            slot = i % depth
            wait = events.index(("wait", i, slot))
            assert events[wait+1:wait+3] == (("consume", i, slot), ("start", i+depth, slot))


def test_tail_drains():
    for n in range(13):
        live = {}
        for op, i, slot in simulate_dma_ring_schedule(n, 4):
            if op == "start":
                assert slot not in live
                live[slot] = i
            elif op == "wait":
                assert live.pop(slot) == i
        assert not live
    with pytest.raises(ValueError):
        simulate_dma_ring_schedule(1, 3)


def test_checksum_mismatch():
    with pytest.raises(ValueError, match="checksum"):
        run(Driver(parity=False))
    with pytest.raises(RuntimeError, match="wipe"):
        run(Driver(wipe=False))
    with pytest.raises(TimeoutError):
        run(Driver(), clock_ns=lambda: 10**20)


def test_diagnostic_p2_rejected():
    events = [dict(selector=i, compile_count=1, checksum=1) for i in range(7)]
    assert verify_single_executable_contract(events)[0]
    assert verify_single_executable_contract(events, physical=True) == (False, ("diagnostic_only",))


def test_no_retrace_per_depth():
    driver = Driver()
    result = run(driver)
    assert result["dma_read_gbs"] == pytest.approx({"2": 335.5, "4": 642.2})
    assert result["dma4_speedup"] >= 1.2
    assert set(driver.compiles) == {"dma2", "dma4", "read", "write", "rw", "bf16", "int8", "dispatch", "step"}
    assert {n for name, n, _ in driver.calls if name == "dispatch"} == {64, 128, 256}
    assert dma_ring_vmem_bytes((256, 512), 4) == 1 << 20
    assert dma_ring_vmem_bytes((512, 512), 4) == 2 << 20
    for name in ("dma2", "dma4"):
        assert driver.compiles[name] == 1
        for n in (8, 16):
            assert all(driver.calls[name, n, i] >= 21 for i in (0, 1))


def test_anchor_weight_exactly_003():
    row = dict(group_id="a", sustained_dram_bw_gbs=54, mxu_pct=.23, duty_cycle=1.)
    anchors = extract_xprof_anchors([row]*1000)
    assert len(anchors) == 2
    assert all(a["weight"] == .03 and a["diagnostic_only"] and
               a["tier"] == "tier1_diagnostic" for a in anchors)
    assert anchors[1]["weighted_tensor_unit_pct"] == .23
    assert extract_xprof_anchors(dict(row, duty_cycle=.25))[0]["weight"] == .03*.25**4


def test_native_trace_duty_and_missing_metadata():
    raw = dict(group_id="g", mxu_pct=.23, sustained_dram_bw_gbs=54)
    assert not extract_xprof_anchors(raw)
    assert not extract_xprof_anchors(dict(raw, wall_dev_ms=.1))
    assert not extract_xprof_anchors(dict(raw, leaf_active_us=5, wall_us=0))
    op = normalize_xprof_op(dict(name="dot", gpu_us=50., bytes_accessed=5000, mxu_pct=.23))
    native = sku_calibration_summary(dict(records=[op], trace_dir_wiped=True), workload="g",
        device="v6e", wall_dev_ms=.1, profile_iters=2, logical_bytes_per_step=2500)
    assert (native["leaf_active_us"], native["wall_us"]) == (50., 200.)
    for receipt in (native, dict(native, wall_us=None)):
        anchors = extract_xprof_anchors(receipt)
        assert len(anchors) == 2 and all(a["weight"] == .03*.25**4 for a in anchors)


def packet_for(backend):
    identity = backend.identity()
    design = Design(key_digest=identity.key.digest, physical_priors=physical_priors(identity.profile))
    probe = backend.probe_source_digest
    request = RoofRequest(identity.key.digest, design.design_digest, probe, "selkie.learn.roof.v2",
        ("bw", "direct_launch"), calibration_regime(identity, probe, backend.regime_payload),
        cold_proof="streaming")
    packet = backend.calibration_packet(request, deadline_ns=monotonic_ns()+10**9)
    return RoofPacket.from_dict(packet.to_dict()), dict(identity=identity, request=request, design=design)


def test_missing_xprof_supported():
    backend = TpuLearningBackend(probe_driver=Driver())
    packet, _ = packet_for(backend)
    summary = backend.fit_calibration(packet)
    assert summary["ranking"] == "prediction_only"
    assert tuple(summary["dma_tile"]) == (256, 256)
    assert summary["dma_read_gbs"] == pytest.approx({"2": 335.5, "4": 642.2})
    for key, value in dict(mxu_bf16_tflops=166.25, mxu_int8_tops=207.9, dispatch_us=25.19,
                           dispatch_intercept_us=20, step_overhead_us=259.3).items():
        assert summary[key] == pytest.approx(value)


@pytest.mark.parametrize("dma4", (642.2, 1569.))
def test_admission_and_warm_cache(tmp_path, dma4):
    backend = TpuLearningBackend(probe_driver=Driver(dma4=dma4))
    packet, kw = packet_for(backend)
    fit = admit_roof_channels(packet, **kw)
    all_rows = packet.training + packet.validation
    assert len({s.group_id for s in all_rows}) == len(all_rows)
    assert len({s.static_attrs["block_id"] for s in all_rows}) == 3
    assert all(len(s.raw_us) == 15 and s.parity_ok for s in all_rows)
    streams = [s for s in all_rows if s.static_attrs["read_bytes"] + s.static_attrs["write_bytes"]]
    assert {s.candidate_id for s in streams} == {"read", "write"}
    assert any("rw" in s.static_attrs.get("tpu_aux_ns", {}) for s in packet.training)
    assert all(s.static_attrs["provenance"] == "xla_hbm_stream" for s in streams)
    assert fit.decisions[0].candidate_mape < .01
    assert max(backend.fit_calibration(packet)["block_spread"].values()) < .01
    assert fit.bw_accepted and fit.direct_launch_accepted and fit.persistable, fit.decisions
    assert fit.dram_read_gbs == pytest.approx(1569)
    with LearningSession("tpu_pallas", root=tmp_path, backend=backend) as session:
        first = session.calibrate(budget_s=5)
        assert first.persistable and first.dram_read_gbs == pytest.approx(1569)
        assert session.provider_diagnostics["ranking"] == "prediction_only"
        assert session.provider_diagnostics["dma_read_gbs"]["4"] == pytest.approx(dma4)
    driver = Driver()
    with LearningSession("tpu_pallas", root=tmp_path,
                         backend=TpuLearningBackend(probe_driver=driver)) as session:
        cached = session.calibrate(budget_s=5)
        assert cached.dram_read_gbs == first.dram_read_gbs and not driver.compiles


def test_hbm_admission_with_independent_mixed_rate_and_block_jitter():
    class StreamReplay(Driver):
        def prepare(self, name):
            sample = super().prepare(name)
            if name not in ("read", "write", "rw"):
                return sample
            def measure(n, rotation):
                ns, value, ref = sample(n, rotation)
                if name == "rw":
                    ns = 20000 + 2*n*(128 << 20)/1400
                # Initial warmups precede three blocks of 15 observations per point.
                index = sum(self.calls[name, n, r] for r in (0, 1)) - 1
                block = max(0, index - int(n in _FAST_POINTS[name][:2])) // 15
                return ns * (1 + .003*(block-1)), value, ref
            return measure

    backend = TpuLearningBackend(probe_driver=StreamReplay())
    packet, kw = packet_for(backend)
    fit = admit_roof_channels(packet, **kw)
    assert fit.persistable and fit.bw_accepted and fit.decisions[0].candidate_mape < .01
    report = backend.fit_calibration(packet)
    assert max(report["block_spread"].values()) < .01
    assert report["hbm_rw_gbs"] == pytest.approx(1400)
    assert report["dma4_speedup"] == pytest.approx(642.2/335.5)


def test_verified_output_lifetime_and_quarantine():
    live = _LiveCalibration()
    wiped = []
    live.wipe_outputs = lambda outputs: wiped.append(tuple(outputs))
    noop = lambda _: None
    _, value = live._measure(lambda x: x + 1, (0,), calls=256, fence=noop, reduce_sum=None)
    assert value == 256 and wiped.pop() == tuple(range(1, 257))
    _, value = live._measure(lambda: (3, 4), (), calls=1, fence=noop, reduce_sum=lambda x: 2*x)
    assert value == (6, 8) and wiped.pop() == ((3, 4), 6, 8)

    def fail(outputs):
        assert outputs == [11, 22]
        raise RuntimeError("nonzero storage")

    class BadOutput(Driver):
        def prepare(self, name):
            if name == "write":
                live.wipe_outputs = fail
                def sample(n, rotation):
                    live._measure(lambda: 11, (), calls=1, fence=noop, reduce_sum=lambda x: 2*x)
                return sample
            return super().prepare(name)

    backend = TpuLearningBackend(probe_driver=BadOutput())
    with pytest.raises(RuntimeError, match="output wipe failed"):
        packet_for(backend)
    assert live.quarantined and backend.quarantined
    with pytest.raises(RuntimeError, match="quarantined"):
        live.__enter__()
    with pytest.raises(RuntimeError, match="quarantined"):
        backend.calibration_packet(None, deadline_ns=monotonic_ns()+10**9)


def test_noisy_dispatch_cannot_poison_directional_fit(tmp_path):
    class Jitter(Driver):
        def prepare(self, name):
            sample = super().prepare(name)
            if name != "dispatch":
                return sample
            def run(n, rotation):
                ns, value, ref = sample(n, rotation)
                return ns*(1.25 if rotation else 1.), value, ref
            return run

    backend = TpuLearningBackend(probe_driver=Jitter())
    packet, kw = packet_for(backend)
    assert not any(s.candidate_id == "dispatch" for s in packet.training+packet.validation)
    assert backend.fit_calibration(packet)["dispatch_diagnostic_only"]
    fit = admit_roof_channels(packet, **kw)
    assert fit.persistable and fit.bw_accepted and not fit.direct_launch_accepted
    with LearningSession("tpu_pallas", root=tmp_path, backend=backend) as session:
        assert session.calibrate(budget_s=5).persistable
    driver = Driver()
    with LearningSession("tpu_pallas", root=tmp_path,
                         backend=TpuLearningBackend(probe_driver=driver)) as session:
        assert session.calibrate(budget_s=5).bw_accepted and not driver.compiles
