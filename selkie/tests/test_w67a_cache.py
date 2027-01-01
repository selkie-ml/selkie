"""Physical publication is independent of campaign spending and v1 evidence."""
from dataclasses import replace
import json
import os
import stat
import sys
import time

if sys.platform != "win32":
    import fcntl

import pytest

from selkie.learn_math import digest_json
from selkie.runtime.learn_calibration import (DAY_NS, active_fit, admit_roof_channels, channel_freshness,
    load_calibration, merge_channels, next_cache, save_calibration, update_channel_drift, v2_topology_digest)
from selkie.runtime.learn_contracts import PhysicalCache, PhysicalFit
from selkie.runtime.learn_store import IncompatibleSchema, LearnStore
from selkie.tests.test_w67a_admission import (B300, PROBE, diagnostic_sweep, durable_receipt, graph_sweep,
                                              receipt, clean_blocks, _summary_sample)


@pytest.fixture
def cache():
    packet, kw = durable_receipt()
    packet = replace(packet, clock_core_mhz=2032., clock_memory_mhz=3996., temperature_c=30.)
    fit = admit_roof_channels(packet, **kw, now_ns=DAY_NS)
    return kw["identity"], next_cache(None, fit, PROBE, packet=packet, now_ns=DAY_NS)


def test_private_sealed_records_and_quarantine(cache, tmp_path):
    identity, value = cache
    with LearnStore.open(identity.key, root=tmp_path) as store:
        assert store.compare_exchange_physical(0, value)
        path = tmp_path / identity.key.digest / "physical.v2.json"
        if sys.platform != "win32":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert store.read_physical() == value
        wire = json.loads(path.read_bytes())
        checksum = wire.pop("payload_sha256")
        assert digest_json(wire) == checksum
        wire["payload_sha256"] = checksum
        schema = wire["schema"]
        wire["schema"] = "selkie.learn.physical_cache.v3"
        path.write_text(json.dumps(wire))
        before = path.read_bytes()
        with pytest.raises(IncompatibleSchema):
            store.read_physical()
        assert path.read_bytes() == before
        wire["schema"] = schema
        wire["current"]["fit"]["dram_read_gbs"] = 1.
        path.write_text(json.dumps(wire))
        with pytest.raises(ValueError):
            store.read_physical()
        assert list((path.parent / "quarantine").glob("*.json"))
        assert store.read_physical() is None
        path.write_text('{"schema":1,"schema":2}')
        path.chmod(0o600)
        with pytest.raises(ValueError, match="duplicate"):
            store.read_physical()


def test_cas_rollback_and_drift(cache, tmp_path):
    identity, first = cache
    second = next_cache(first, replace(first.current.fit, evidence_digest=digest_json(2)), PROBE)
    with LearnStore.open(identity.key, root=tmp_path) as store:
        assert store.reserve_comparison(PROBE) == 1
        assert store.compare_exchange_physical(0, first)
        assert not store.compare_exchange_physical(0, second)
        assert store.compare_exchange_physical(1, second)
        updated = update_channel_drift(second, "bw", [2., 2.])
        assert store.compare_exchange_physical(2, updated)
        drift = dict(store.read_physical().drift)
        assert drift["bw"].s_pos > 0 and not drift["direct_launch"].s_pos
        assert not store.rollback_physical(2, "regression")
        assert store.rollback_physical(3, "regression")
        rolled = store.read_physical()
        assert rolled.generation == rolled.current.generation == 4
        assert rolled.current.fit == first.current.fit
        assert rolled.drift == first.drift
        assert rolled.quarantined_digests == (digest_json(2),)
        assert store.reserve_comparison(PROBE) == 2


def test_atomic_failure(cache, tmp_path, monkeypatch):
    identity, first = cache
    with LearnStore.open(identity.key, root=tmp_path) as store:
        assert store.compare_exchange_physical(0, first)
        def interrupted(*args, **kwargs):
            raise OSError("interrupted")
        monkeypatch.setattr(os, "replace", interrupted)
        with pytest.raises(OSError):
            store.compare_exchange_physical(1, next_cache(first, first.current.fit, PROBE))
        assert store.read_physical() == first


def test_expiry_and_partial_refresh(cache):
    _, value = cache
    assert active_fit(value, now_ns=DAY_NS*2-1).provenance.state == "PARTIAL_CALIBRATED"
    assert active_fit(value, now_ns=DAY_NS*2).provenance.state == "STALE_CACHED"
    assert active_fit(value, now_ns=DAY_NS*8) is None
    assert active_fit(value, now_ns=DAY_NS, clock_core_mhz=2300).channels == ("bw",)
    assert active_fit(value, now_ns=DAY_NS, clock_memory_mhz=3700).channels == ("direct_launch",)
    assert channel_freshness(value.current, now_ns=DAY_NS, clock_memory_mhz=3996*1.05)["bw"] == "fresh"
    packet, kw = durable_receipt()
    new = admit_roof_channels(replace(packet, channels=("bw",)), now_ns=DAY_NS*3, **kw)
    merged = merge_channels(value.current.fit, new)
    assert merged.decisions[2:] == value.current.fit.decisions[2:]
    after = next_cache(value, merged, PROBE, now_ns=DAY_NS*3)
    assert active_fit(after, now_ns=DAY_NS*8).channels == ("bw",)
    bad = admit_roof_channels(replace(packet, validation=()), **kw)
    assert merge_channels(merged, bad) is merged


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fcntl.flock test")
def test_store_deadline(cache, tmp_path):
    identity, _ = cache
    with LearnStore.open(identity.key, root=tmp_path) as store, (tmp_path/".lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.monotonic_ns()
        with pytest.raises(TimeoutError):
            store.read_physical(deadline_ns=start + 50_000_000)
        assert time.monotonic_ns() - start < 200_000_000


def test_identity_and_facade(tmp_path):
    packet, kw = durable_receipt()
    fit = admit_roof_channels(packet, **kw)
    identity = kw["identity"]
    save_calibration(fit, root=tmp_path)
    opts = dict(root=tmp_path, design_digest=fit.design_digest, implementation_digest=PROBE)
    assert load_calibration(identity, **opts) == fit
    assert not load_calibration(replace(identity, key=replace(identity.key, driver_version="14")), **opts)
    p = identity.profile
    for fields in (dict(partition="full"), dict(device_uuid="other"), dict(os_build="new")):
        changed = replace(p, key=replace(p.key, **fields))
        assert v2_topology_digest(changed) != v2_topology_digest(p)
        assert not load_calibration(replace(identity, profile=changed), **opts)
    for field in ("parent_uuid", "mig_uuid", "partition_profile", "topology", "clock_policy", "power_limit_bucket"):
        assert v2_topology_digest(p, **{field: "other"}) != v2_topology_digest(p)


def test_contract_invariants(cache):
    _, value = cache
    fit = value.current.fit
    assert PhysicalCache.from_dict(value.to_dict()) == value
    assert PhysicalFit.from_dict(fit.to_dict()) == fit
    for change in (dict(dram_write_gbs=None), dict(dram_read_gbs=float("inf")), dict(direct_launch_us=0.),
                   dict(drain_mode="direct"), dict(graphed_issue_us=.5), dict(bw_accepted=False),
                   dict(decisions=fit.decisions[::-1]), dict(evidence_digest=""), dict(schema="unknown")):
        with pytest.raises(ValueError):
            replace(fit, **change)
    with pytest.raises(TypeError):
        fit.regime_payload["foo"] = "bar"


def test_turnaround_cache_lifetime_and_merge(tmp_path):
    packet, kw = diagnostic_sweep()
    bw = admit_roof_channels(clean_blocks(packet), now_ns=DAY_NS, **kw)
    assert bw.rw_turnaround_us_per_gb > 0
    graph, _ = graph_sweep(B300)
    latency = admit_roof_channels(clean_blocks(graph), now_ns=2*DAY_NS, **kw)
    with pytest.raises(ValueError):
        replace(latency, rw_turnaround_us_per_gb=0.)
    for invalid in (-.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            replace(bw, rw_turnaround_us_per_gb=invalid)
    merged = merge_channels(bw, latency)
    assert merged.rw_turnaround_us_per_gb == bw.rw_turnaround_us_per_gb
    assert merged.decisions[0] == bw.decisions[0]
    first = next_cache(None, merged, PROBE, now_ns=2*DAY_NS)
    expired = active_fit(first, now_ns=8*DAY_NS)
    assert expired.channels == latency.channels and expired.rw_turnaround_us_per_gb is None
    def additive(row):
        a = row.static_attrs
        y = 4 + (a["read_bytes"]/bw.dram_read_gbs + a["write_bytes"]/bw.dram_write_gbs)/1000
        return _summary_sample(row, row.group_id, (y, 0.))
    additive_packet = clean_blocks(replace(packet, training=tuple(map(additive, packet.training)),
                                          validation=tuple(map(additive, packet.validation))))
    independent = admit_roof_channels(additive_packet, now_ns=3*DAY_NS, **kw)
    assert independent.bw_accepted and independent.rw_turnaround_us_per_gb is None
    with LearnStore.open(kw["identity"].key, root=tmp_path) as store:
        assert store.compare_exchange_physical(0, first)
        with pytest.raises(ValueError, match="UNVALIDATED_REFRESH"):
            store.compare_exchange_physical(1, next_cache(first, independent, PROBE, now_ns=3*DAY_NS))
    refreshed = admit_roof_channels(additive_packet, incumbent=merged, now_ns=3*DAY_NS, **kw)
    assert refreshed.bw_accepted and refreshed.decisions[0].incumbent_mape > 0
    current = merge_channels(merged, refreshed)
    assert current.bw_accepted and current.rw_turnaround_us_per_gb is None
    second = next_cache(first, current, PROBE, now_ns=3*DAY_NS)
    with LearnStore.open(kw["identity"].key, root=tmp_path) as store:
        assert store.read_physical() == first
        assert store.compare_exchange_physical(1, second)
        assert store.read_physical() == second
    assert second.previous.fit.rw_turnaround_us_per_gb == bw.rw_turnaround_us_per_gb
    assert PhysicalFit.from_dict(replace(bw, rw_turnaround_us_per_gb=0.).to_dict()).rw_turnaround_us_per_gb == 0.
    # Before the optional coefficient was introduced, v2 did not serialize it.
    wire = second.to_dict()
    del wire["current"]["fit"]["rw_turnaround_us_per_gb"]
    del wire["payload_sha256"]
    wire["payload_sha256"] = digest_json(wire)
    assert PhysicalCache.from_dict(wire) == second


def test_stale_failed_refresh_expiry_and_cache_only_simulation(tmp_path, monkeypatch):
    from selkie.runtime import learn_calibration
    from selkie.runtime.learn_session import LearningSession
    from selkie.tests.test_w67a_registry import Provider
    from selkie import build_model_spec
    provider = Provider()
    now = time.time_ns()
    monkeypatch.setattr(learn_calibration.time, "time_ns", lambda: now)
    with LearningSession(root=tmp_path, backend=provider) as s:
        live = s.calibrate()
        path = tmp_path/live.key_digest/"physical.v2.json"
        before = path.read_bytes()
        now += DAY_NS
        provider.packet = replace(provider.packet, validation=())
        assert s.calibrate().channels == live.channels
        assert s.calibration_provenance.state == "STALE_CACHED"
        assert path.read_bytes() == before and provider.probes == 2
        result = s.simulate(build_model_spec("decoder_fixture"), ctx=128)
        assert result.sim_report.calibration_provenance.state == "STALE_CACHED"
        assert provider.probes == 2
        now += 6*DAY_NS
        assert s.calibrate() is None
        assert s._profile() == provider.identity().profile
        assert path.read_bytes() == before


def test_studio_partial_overlay_does_not_renew_disk(tmp_path):
    from selkie import resolve_profile
    from selkie.counters import timing_quality
    from selkie.runtime.learn_session import LearningSession
    from selkie.runtime.learn_calibration import calibration_regime
    from selkie.runtime.learn_fit import physical_priors
    from selkie.tests.test_w67a_registry import Provider
    from selkie.target import SkuFingerprint
    provider = Provider()
    p = resolve_profile("m5u")
    p = replace(p, key=replace(p.key, backend="metal4", device_uuid="studio"), projection_fixture=None)
    sku = SkuFingerprint.from_target_profile(p)
    identity = replace(provider.identity(), profile=p, sku=sku)
    provider.kw["identity"] = identity
    design = replace(provider.kw["design"], physical_priors=physical_priors(p))
    sample = provider.packet.training[3]
    size = 2*p.cache_bytes

    def make_packet(drift, *, durable=False, scale=1.0):
        def stream(i, r, w, iqr, block=0):
            y = (3 + size*(r/980 + w/1000)/1000) * scale
            n_rep = 15 if durable else 9
            iqr_val = min(iqr, .01) if durable else iqr
            y_b = y * (1 + (block - 1) * .0001)
            repeats = tuple(y_b*(1 + iqr_val*(j - (n_rep - 1)/2)/max(1, n_rep - 1)) for j in range(n_rep))
            attrs = dict(sample.static_attrs, dispatch_mode="device", flush_bytes=size,
                         read_bytes=r*size, write_bytes=w*size, block_id=block)
            return replace(sample, sku=sku, static_attrs=attrs, duration_us=y_b, raw_us=repeats,
                           **timing_quality(repeats), group_id=f"{block}-{i}", anchor_drift_pct=drift)
        # Studio summary contains quality measurements only. Use a full-rank
        # synthetic geometry with those exact four IQR/median fractions.
        blocks = range(3) if durable else (0,)
        tr = [stream(i, r, w, iqr, b) for b in blocks
              for i, (r, w, iqr) in enumerate(((1, 0, .03227), (2, 0, .02553), (0, 1, .02527), (0, 2, .02179)))]
        val = [stream(4, 2, 1, .02179, b) for b in blocks]
        return replace(provider.packet, design_digest=design.design_digest, training=tuple(tr),
                       validation=tuple(val), regime_digest=calibration_regime(identity, PROBE))

    with LearningSession(root=tmp_path, backend=provider) as s:
        provider.packet = make_packet(0., durable=True)
        fit = s.calibrate()
        path = tmp_path/fit.key_digest/"physical.v2.json"
        original = path.read_bytes()
        provider.packet = make_packet(3.8627, durable=False, scale=1.08)
        overlay = s.calibrate(refresh=True)
        assert overlay.bw_accepted and not overlay.persistable
        assert path.read_bytes() == original


def test_publication_refresh_is_bound_to_incumbent(tmp_path):
    packet, kw = durable_receipt()
    incumbent = admit_roof_channels(packet, **kw)
    save_calibration(incumbent, root=tmp_path)
    path = tmp_path/incumbent.key_digest/"physical.v2.json"
    original = path.read_bytes()
    def shifted(rows, factor=1.13):
        return tuple(replace(s, duration_us=s.duration_us*factor, raw_us=tuple(t*factor for t in s.raw_us))
                     for s in rows)
    other = replace(packet, training=shifted(packet.training), validation=shifted(packet.validation))
    independent = admit_roof_channels(other, **kw)
    assert independent.persistable and independent.bw_accepted
    with pytest.raises(ValueError, match="REFRESH_TRUST_REGION"):
        save_calibration(independent, root=tmp_path)
    with pytest.raises(ValueError, match="GENERATION_CHANGED"):
        save_calibration(next_cache(None, incumbent, PROBE).current, root=tmp_path)
    assert original == path.read_bytes()
    # Equal-error refresh is rejected; genuinely improved refresh succeeds.
    assert not admit_roof_channels(packet, incumbent=incumbent, **kw).channels
    improved_pkt = replace(packet, training=shifted(packet.training, 1.02),
                           validation=shifted(packet.validation, 1.02))
    verified = admit_roof_channels(improved_pkt, incumbent=incumbent, **kw)
    assert verified.bw_accepted
    save_calibration(merge_channels(incumbent, verified), root=tmp_path)
    with LearnStore.open(kw["identity"].key, root=tmp_path) as store:
        assert store.read_physical().generation == 2


def test_regime_round_trip_device_ceilings_and_closed_payload(tmp_path):
    from selkie.runtime.learn_calibration import calibration_regime, resolve_physical_ceilings
    packet, kw = durable_receipt()
    identity = kw["identity"]
    attrs = {"dma_slots": 4}
    device = replace(resolve_physical_ceilings(identity.profile), source="device",
                     source_digest=digest_json("device telemetry"))
    regime = calibration_regime(identity, PROBE, attrs, device_ceilings=device)
    assert regime != calibration_regime(identity, PROBE, attrs)
    packet = replace(packet, regime_payload=attrs, regime_digest=regime, ceilings=device)
    assert not admit_roof_channels(packet, **kw).channels
    kw["request"] = replace(kw["request"], regime_digest=regime)
    fit = admit_roof_channels(packet, **kw)
    assert fit.regime_digest == regime and fit.persistable
    save_calibration(fit, root=tmp_path)
    opts = dict(root=tmp_path, design_digest=fit.design_digest, implementation_digest=PROBE)
    assert load_calibration(identity, **opts) == fit
    assert not load_calibration(identity, device_ceilings=replace(device, dram_read_gbs=950.), **opts)
    with pytest.raises(ValueError):
        replace(packet, regime_payload={"arbitrary": "data"})
    with pytest.raises(ValueError):
        calibration_regime(identity, PROBE, {"numa_node": 2})
    with pytest.raises(ValueError, match="INVALID_PUBLICATION"):
        save_calibration(replace(fit, regime_payload={**fit.regime_payload, "dma_slots": 2}), root=tmp_path)


def test_channel_clock_isolation():
    packet, kw = durable_receipt()
    bw = admit_roof_channels(replace(packet, channels=("bw",), clock_memory_mhz=4000.), **kw)
    first = next_cache(None, bw, PROBE)
    latency_packet = replace(packet, channels=("direct_launch",), clock_memory_mhz=3000., clock_core_mhz=1700.)
    latency = admit_roof_channels(latency_packet, **kw)
    merged = next_cache(first, merge_channels(bw, latency), PROBE, packet=latency_packet)
    assert merged.current.fit.decisions[0].clock_memory_mhz == 4000.
    assert active_fit(merged, clock_memory_mhz=3000.).channels == ("direct_launch",)
    assert active_fit(merged, clock_core_mhz=1900.).channels == ("bw",)


def test_incomplete_cas_cannot_delete_active_channels(tmp_path):
    packet, kw = durable_receipt()
    first_fit = admit_roof_channels(packet, **kw)
    assert first_fit.channels == ("bw", "direct_launch")
    first = next_cache(None, first_fit, PROBE)
    graph, gkw = graph_sweep(B300)
    graph_fit = admit_roof_channels(clean_blocks(graph), **gkw)
    assert graph_fit.channels == ("graphed_issue", "drain") and graph_fit.persistable
    bad_next = next_cache(first, graph_fit, PROBE)
    with LearnStore.open(kw["identity"].key, root=tmp_path) as store:
        assert store.compare_exchange_physical(0, first)
        with pytest.raises(ValueError, match="INCOMPLETE_CHANNEL_REPLACEMENT"):
            store.compare_exchange_physical(1, bad_next)
        assert store.read_physical() == first


def test_nested_schema_and_deadline_after_lock(cache, tmp_path, monkeypatch):
    from selkie.runtime import learn_store
    identity, value = cache
    with LearnStore.open(identity.key, root=tmp_path) as store:
        assert store.compare_exchange_physical(0, value)
        path = tmp_path/identity.key.digest/"physical.v2.json"
        data = json.loads(path.read_bytes())
        data["current"]["fit"]["schema"] = "selkie.learn.physical.v3"
        del data["payload_sha256"]
        path.write_text(json.dumps(dict(data, payload_sha256=digest_json(data))))
        with pytest.raises(IncompatibleSchema):
            store.read_physical()
        assert path.exists() and not (path.parent/"quarantine").exists()
        clock = [0]
        lock = learn_store.lock_file if sys.platform == "win32" else learn_store.fcntl.flock

        def delayed_lock(*args, **kwargs):
            lock(*args, **kwargs)
            clock[0] = 10

        monkeypatch.setattr(learn_store.time, "monotonic_ns", lambda: clock[0])
        if sys.platform == "win32":
            monkeypatch.setattr(learn_store, "lock_file", delayed_lock)
        else:
            monkeypatch.setattr(learn_store.fcntl, "flock", delayed_lock)
        with pytest.raises(TimeoutError):
            store.read_physical(deadline_ns=10)


def test_session_out_of_sample_cusum_and_generation(tmp_path):
    from selkie.runtime.learn_session import LearningSession
    from selkie.runtime.learn_contracts import OperationalRow, StaticDesignRow
    from selkie.tests.test_w67a_registry import Provider
    provider = Provider()
    with LearningSession(root=tmp_path, backend=provider) as session:
        fit = session.calibrate()
        for i in range(3):
            s = replace(provider.packet.training[3], group_id=digest_json(i), candidate_id=digest_json(i+10))
            row = OperationalRow(fit.key_digest, s.group_id, s.candidate_id,
                StaticDesignRow("stream", (-1., 0., 0., 0.)),
                s.duration_us * fit.dram_read_gbs / provider.identity().profile.dram_read_gbs / 1.038,
                s, provider.packet.safety)
            session.ingest_profile([row])
        assert not session.observe_calibration("bw", [3.], generation=1)
        assert session._fit.channels == ("direct_launch",)
        cache = session._reader.read_physical()
        assert cache.generation == 4
        assert dict(cache.drift)["bw"].status == "REGIME_RECALIBRATE"
        assert not dict(cache.drift)["direct_launch"].n_clean_batches


def test_cold_process_cache_read_without_probe(tmp_path):
    import subprocess
    packet, kw = durable_receipt()
    save_calibration(admit_roof_channels(packet, **kw), root=tmp_path)
    program = """
import sys, time
from selkie.tests.test_w67a_registry import Provider
from selkie.runtime.learn_session import LearningSession
provider = Provider()
with LearningSession(root=sys.argv[1], backend=provider) as session:
    start = time.perf_counter_ns()
    fit = session.calibrate()
    elapsed = time.perf_counter_ns() - start
    assert fit.bw_accepted and session._cache_hit and provider.probes == 0
    print(elapsed)
"""
    ns = int(subprocess.check_output([sys.executable, "-c", program, str(tmp_path)]))
    assert 0 < ns < 4_800_000_000
