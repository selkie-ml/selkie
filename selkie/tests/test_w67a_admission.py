"""Stage-1 receipt replay. Raw timing arrays are unscaled device microseconds."""
from dataclasses import replace
from statistics import mean, median

import numpy as np
import pytest

from selkie.counters import timing_quality
from selkie.learn_math import Design, Observation, digest_json, summarize
from selkie.model_sim import resolve_profile
from selkie.runtime.learn_calibration import (admit_roof_channels, calibration_regime,
    physical_bounds_v2, resolve_physical_ceilings)
from selkie.runtime.learn_contracts import LiveIdentity, RoofPacket, RoofRequest, SafetyProof
from selkie.runtime.learn_fit import apply_physical, physical_priors
from selkie.target import CounterSample, LearnKey, SkuFingerprint, replace_profile_consistent


# name, read bytes, write bytes, launches, barriers, flush bytes, raw repeats
RECEIPTS = {
    'b300_mig1g_sm103': (
        (800.75, 858.61, 785.38, 0.6115, 0.3679),
        -0.298795472417801, (
            ('P0', 0, 0, 8, 0, 0,
             (32.575998455286026, 32.127998769283295, 33.31200033426285,
              32.3840007185936, 32.15999901294708, 31.55200183391571,
              31.936001032590866, 31.808000057935715, 31.936001032590866)),
            ('P1', 0, 0, 32, 0, 0,
             (119.80800330638885, 120.67200243473053, 120.86399644613266,
              119.00799721479416, 120.28799951076508, 119.23199892044067,
              120.41600048542023, 121.72800302505493, 128.92800569534302)),
            ('P2', 0, 0, 32, 31, 0,
             (123.77600371837616, 123.64800274372101, 121.79200351238251,
              121.37600034475327, 122.78400361537933, 122.8799968957901,
              128.28800082206726, 122.49600142240524, 122.11199849843979)),
            ('P3', 95158272, 31719424, 2, 0, 31719424,
             (169.98399794101715, 172.03199863433838, 167.93599724769592,
              167.93599724769592, 169.98399794101715, 167.90400445461273,
              169.98399794101715, 169.98399794101715, 167.93599724769592)),
            ('P4', 31719424, 95158272, 2, 0, 31719424,
             (153.60000729560852, 153.60000729560852, 155.64799308776855,
              153.60000729560852, 155.64799308776855, 155.64799308776855,
              155.64799308776855, 155.68000078201294, 155.74400126934052)),
            ('P5', 63438848, 63438848, 2, 0, 31719424,
             (161.79199516773224, 163.83999586105347, 161.79199516773224,
              161.79199516773224, 161.79199516773224, 161.79199516773224,
              161.79199516773224, 161.79199516773224, 157.69599378108978)),
            ('P6', 126877696, 126877696, 2, 0, 31719424,
             (329.72800731658936, 331.7759931087494, 327.7119994163513,
              329.75998520851135, 328.5439908504486, 329.72800731658936,
              329.69599962234497, 331.7759931087494, 329.72800731658936)),
        )),
    'l4_24gb_sm89': (
        (270.0, 255.0, 262.0, 0.4, 1.4),
        -0.13568623907757038, (
            ('P0', 0, 0, 8, 0, 0,
             (52.22399905323982, 47.13600128889084, 67.58400052785873,
              47.16800153255463, 48.128001391887665, 47.10400104522705,
              45.05600035190582, 49.15200173854828, 47.10400104522705)),
            ('P1', 0, 0, 32, 0, 0,
             (172.03199863433838, 185.44000387191772, 179.19999361038208,
              189.43999707698822, 190.46400487422943, 178.17600071430206,
              177.21599340438843, 171.00800573825836, 186.36800348758698)),
            ('P2', 0, 0, 32, 31, 0,
             (180.2240014076233, 183.29599499702454, 186.36800348758698,
              170.01600563526154, 185.34399569034576, 176.12800002098083,
              186.36800348758698, 181.2479943037033, 176.12800002098083)),
            ('P3', 301989888, 100663296, 2, 0, 100663296,
             (1504.256010055542, 1506.3040256500244, 1504.256010055542,
              1510.4000568389893, 1507.3280334472656, 1504.256010055542,
              1505.2800178527832, 1504.256010055542, 1507.3280334472656)),
            ('P4', 100663296, 301989888, 2, 0, 100663296,
             (1553.4080266952515, 1555.456042289734, 1552.3840188980103,
              1556.480050086975, 1554.4320344924927, 1558.527946472168,
              1557.5040578842163, 1559.5519542694092, 1562.6239776611328)),
            ('P5', 201326592, 201326592, 2, 0, 100663296,
             (1536.0000133514404, 1530.8799743652344, 1523.7120389938354,
              1532.9279899597168, 1521.664023399353, 1529.8559665679932,
              1530.8799743652344, 1532.9279899597168, 1539.072036743164)),
            ('P6', 402653184, 402653184, 2, 0, 100663296,
             (3147.775888442993, 3172.352075576782, 3151.871919631958,
              3187.7119541168213, 3161.087989807129, 3184.6399307250977,
              3178.4958839416504, 3168.2560443878174, 3163.1360054016113)),
        )),
}
B300, L4 = RECEIPTS
PROBE = digest_json("stage-1")


def receipt(name=B300):
    stock, drift, rows = RECEIPTS[name]
    p = resolve_profile(name)
    device = replace(p.key, backend="cuda_cute", driver="13020" if name == B300 else "13000",
                     device_uuid="test-" + name)
    p = replace_profile_consistent(p, key=device, projection_fixture=None, dram_read_gbs=stock[0],
        dram_write_gbs=stock[1], dram_rw_gbs=stock[2], issue_us=stock[3], serial_drain_us=stock[4])
    sku = SkuFingerprint.from_target_profile(p)
    key = LearnKey("0.3.1", digest_json(sku.to_dict()), device.driver, digest_json("compiler"))
    identity = LiveIdentity(key, p, sku)
    design = Design(key_digest=key.digest, physical_priors=physical_priors(p))
    regime = calibration_regime(identity, PROBE)
    request = RoofRequest(key.digest, design.design_digest, PROBE, "selkie.learn.roof.v1", (), regime)
    samples = []
    for group, read, write, n, b, flush, raw in rows:
        attrs = dict(read_bytes=read, write_bytes=write, launches=n, barriers=b, flush_bytes=flush,
                     pure=True, synthetic=True, flush_ok=True, dispatch_mode="direct")
        samples.append(CounterSample("tier0_calibration", sku, "stream", group, group, median(raw),
            0., drift, **timing_quality(raw), raw_us=raw, parity_ok=True, static_attrs=attrs))
    proof = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, key.digest)
    packet = RoofPacket(key.digest, design.design_digest, PROBE, tuple(samples[:5]), tuple(samples[5:]),
                        proof, "selkie.learn.roof.v1", (), regime)
    return packet, dict(identity=identity, design=design, request=request)


def durable_receipt(name=B300, *, count=3, repeats=15):
    """Three-block, >=15-repeat durable v2 acquisition preserving L4 P0-P2 noise."""
    packet, kw = receipt(name)
    def expand(rows):
        for i in range(count):
            for s in rows:
                if s.iqr_over_median > .03 or s.p95_over_median > 1.06:
                    # Preserve genuinely noisy P0-P2 controls (e.g. L4) across blocks.
                    raw = tuple(v * (1 + (i - 1) * .0001) for v in (s.raw_us * 2)[:repeats])
                    y = median(raw)
                else:
                    y = s.duration_us * (1 + (i - 1) * .0001)
                    iqr = min(s.iqr_over_median or .002, .01)
                    raw = tuple(y * (1 + iqr * (j - (repeats - 1) / 2) / max(1, repeats - 1))
                                for j in range(repeats))
                yield replace(change_sample(s, block_id=i), group_id=f"{i}-{s.group_id}",
                              duration_us=y, raw_us=raw, **timing_quality(raw))
    req = replace(kw["request"], schema="selkie.learn.roof.v2")
    pkt = replace(packet, schema="selkie.learn.roof.v2", training=tuple(expand(packet.training)),
                  validation=tuple(expand(packet.validation)))
    return pkt, {**kw, "request": req}


@pytest.mark.parametrize("sku, ceiling, read, write, direct", [
    (B300, 917.1, 759.31, 916.59, 3.6787),
    (L4, 300., 272.27, 254.64, None),
])
def test_live_receipts(sku, ceiling, read, write, direct):
    packet, kw = receipt(sku)
    p = kw["identity"].profile
    assert resolve_physical_ceilings(p).dram_write_gbs == ceiling
    fit = admit_roof_channels(packet, **kw)
    assert fit.bw_accepted and fit.persistable, fit.provenance
    assert not fit.drain_accepted and fit.decisions[3].reasons == ("NO_BARRIER_HOLDOUT",)
    assert fit.rw_turnaround_us_per_gb is None
    assert (fit.dram_read_gbs, fit.dram_write_gbs) == pytest.approx((read, write), abs=.01)
    live = apply_physical(p, fit, mode="direct")
    assert live.graphed_issue_us == p.issue_us
    assert live.serial_drain_us == p.serial_drain_us
    if direct is None:
        assert fit.direct_launch_us is None and "NOISY_CONTROLS" in fit.decisions[2].reasons
    else:
        assert fit.direct_launch_us == pytest.approx(direct, abs=.0001)
        assert live.knowledge.sync.eager_dispatch_us == fit.direct_launch_us
    assert fit.decisions[0].candidate_mape < fit.decisions[0].stock_mape


def change_sample(s, **attrs):
    return replace(s, static_attrs={**s.static_attrs, **attrs})


@pytest.mark.parametrize("change", [
    lambda r: replace(r, raw_us=()), lambda r: replace(r, tier="tier1_diagnostic"),
    lambda r: replace(r, parity_ok=False), lambda r: change_sample(r, pure=False),
    lambda r: change_sample(r, rescaled=True), lambda r: replace(r, anchor_drift_pct=10.01),
    lambda r: replace(r, duration_us=r.duration_us*2), lambda r: replace(r, group_id="P5"),
])
def test_packet_integrity(change):
    packet, kw = receipt()
    packet = replace(packet, training=(change(packet.training[0]), *packet.training[1:]))
    assert not admit_roof_channels(packet, **kw).channels


def test_noisy_latency_is_local_and_no_free_intercept_for_constant_sum():
    packet, kw = receipt(L4)
    start = replace(packet.training[0], perturbation_pct=4.)
    fit = admit_roof_channels(replace(packet, training=(start, *packet.training[1:])), **kw)
    assert fit.bw_accepted and not fit.direct_launch_accepted
    mixes = (*packet.training[3:], replace(packet.validation[0], group_id="third"))
    fit = admit_roof_channels(replace(packet, training=mixes), **kw)
    assert not fit.bw_accepted and "UNIDENTIFIABLE_ROOF" in fit.decisions[0].reasons


def test_block_median_spread_and_refresh_trust_region():
    packet, kw = receipt()
    def blocks(scales):
        def scaled(rows):
            result = []
            for i, factor in enumerate(scales):
                for s in rows:
                    r = change_sample(s, block_id=str(i))
                    result.append(replace(r, group_id=f"{i}-{r.group_id}", duration_us=r.duration_us*factor,
                                          raw_us=tuple(t*factor for t in r.raw_us)))
            return tuple(result)
        return replace(packet, training=scaled(packet.training), validation=scaled(packet.validation))

    fit = admit_roof_channels(blocks([1., 1.005, 1.01]), **kw)
    assert fit.dram_write_gbs == pytest.approx(916.58746/1.005)
    assert fit.direct_launch_us == pytest.approx(3.6786667*1.005)
    assert not admit_roof_channels(blocks([1., 1.02, 1.12]), **kw).channels
    shifted = blocks([1.13])
    assert admit_roof_channels(shifted, **kw).bw_accepted
    assert not admit_roof_channels(shifted, incumbent=fit, **kw).bw_accepted


def test_bw_independent_full_rank_design_and_holdout():
    packet, kw = receipt()
    size = 128 * 1024**2
    def mix(i, r, w):
        sample = change_sample(packet.training[3], read_bytes=size*r, write_bytes=size*w)
        t = 17. + size*(r/760 + w/900)/1000
        return replace(sample, group_id=str(i), duration_us=t, raw_us=(t,)*15,
                       iqr_over_median=0., p95_over_median=1.)
    rows = [mix(i, r, w) for i, (r, w) in enumerate([(1, 0), (2, 0), (0, 1), (0, 2), (2, 1), (1, 2)])]
    packet = replace(packet, training=tuple(rows[:4]), validation=tuple(rows[4:]))
    fit = admit_roof_channels(packet, **kw)
    assert fit.channels == ("bw",)
    assert fit.rw_turnaround_us_per_gb is None
    assert fit.dram_write_gbs == pytest.approx(900)
    assert fit.decisions[0].candidate_mape < 1e-10
    bad = change_sample(rows[4], read_bytes=4*size)
    assert not admit_roof_channels(replace(packet, validation=(bad,)), **kw).channels


def test_ceiling_sources_and_dma_depth():
    p = resolve_profile(B300)
    unknown = replace(p, key=replace(p.key, partition="unknown-mig"))
    assert resolve_physical_ceilings(unknown).source == "unknown"
    assert physical_bounds_v2(unknown)["dram_read_gbs"] is None
    tpu = resolve_profile("tpu_v6e_1")
    assert physical_bounds_v2(tpu, regime={"dma_slots": 4})["dram_read_gbs"] == pytest.approx((288, 1584))
    assert physical_bounds_v2(tpu)["dram_write_gbs"][1] == pytest.approx(1483.2)
    assert resolve_physical_ceilings(resolve_profile("m5u")).dram_read_gbs == 1111.552


@pytest.mark.parametrize("response", [.003, 0., 1.01, -1.02])
def test_effective_count(response):
    row = Observation("dense", digest_json(1), digest_json(2), (1.,), response)
    bucket, = summarize([row, replace(row, weight=.5)], design=Design()).buckets
    assert all(cell.moments.n == 2 for cell in bucket.cells)
    assert bucket.n_eff == 1.5


def test_counter_provenance():
    from selkie.counters import (normalize_record, pathology_flags, relative_dram_amplification,
        tier1_duty_weight, detect_hot_cache_mirage, counter_availability)
    args = dict(op_name="dot", kernel_family="dense", capture_mode="in_situ_whole_graph", gpu_us=100.)
    p = resolve_profile(B300)
    r = normalize_record("rocm_hip", **args, registers_per_thread=128, mem_stall_pct=60.,
                         extra_vendor_metrics=(("Scratch_Size", 124),))
    assert r.scratch_bytes == 124 and r.reg_spill_gbs is None
    assert "scratch_bytes" in counter_availability(r)["static_resources"]
    assert "cuda_reg_pressure" not in pathology_flags(r, p)
    assert "dma_stall" in pathology_flags(r, p)
    assert normalize_record("cpu_sme", **args, arch="aarch64").vendor == "arm"
    assert normalize_record("host_cpu", **args, target="EPYC").vendor == "amd"
    assert relative_dram_amplification(1.13, 1.13) == 1.
    assert tier1_duty_weight(.25, kappa_1=.5) == .5/256
    stream = replace(r, capture_mode="cold_flushed_micro", per_iter_flush=True,
                     flush_bytes=2*p.cache_bytes, compulsory_write_bytes=91_659_000)
    assert not detect_hot_cache_mirage(stream, p).is_mirage
    assert detect_hot_cache_mirage(replace(stream, compulsory_write_bytes=95_000_000), p).is_mirage
    unknown = replace(p, key=replace(p.key, partition="other"))
    assert not detect_hot_cache_mirage(replace(stream, compulsory_write_bytes=95_000_000), unknown).is_mirage


# Wave 67B default_noflush, in run_wave67b_diag.py order. Read/write MiB,
# then (median us, IQR/median) from b300_mig_diag and selkie_gpu1_diag.
SWEEP = (
    (32, 0, (44.032, .0167), (135.168, .0000)),
    (64, 0, (82.912, .0124), (266.240, .0038)),
    (0, 32, (42.016, .0168), (139.264, .0216)),
    (0, 64, (79.264, .0149), (275.456, .0112)),
    (32, 32, (90.784, .0190), (292.864, .0245)),
    (64, 64, (175.616, .0069), (575.488, .0053)),
    (96, 0, (121.856, .0055), (397.312, .0026)),
    (0, 96, (117.600, .0038), (417.792, .0074)),
    (96, 96, (261.824, .0083), (865.280, .0154)),
    (64, 32, (133.792, .0108), (427.008, .0144)),
    (32, 64, (130.752, .0144), (432.128, .0095)),
    (192, 0, (238.304, .0066), (790.528, .0026)),
    (0, 192, (230.976, .0075), (833.536, .0048)),
    (192, 192, (519.616, .0037), (1730.560, .0059)),
)

# K=32,64,128. Each triple is (median us, IQR/median, p95/median).
GRAPH = {
    B300: (
        ((10.275, .03124, 1.03238), (16.931, .01577, 1.02302), (30.969, .00765, 1.01298)),
        ((20.701, .00394, 1.00720), (41.094, .00162, 1.00214), (82.058, .00063, 1.00051)),
    ),
    L4: (
        ((10.560, .01359, 1.01848), (17.984, .01068, 1.01085), (33.792, .00803, 1.00777)),
        ((29.568, .00216, 1.00216), (58.560, .00109, 1.00109), (116.480, 0., 1.00055)),
    ),
}


def _summary_sample(template, name, stats, **attrs):
    # The diagnostic JSONs contain summaries only. Construct synthetic repeats
    # preserving the reported quantiles for the offline admission harness.
    y, iqr, *tail = stats
    lo, hi = y * (1 - iqr/2), y * (1 + iqr/2)
    raw = ((lo,)*12 + (y,)*16 + (hi,)*8 + (y*tail[0],)*4 if tail else
           (lo,)*6 + (y,)*8 + (hi,)*6)
    return replace(change_sample(template, **attrs), group_id=name, candidate_id=name,
                   duration_us=y, anchor_drift_pct=0., raw_us=raw, **timing_quality(raw))


def diagnostic_sweep(sku=B300):
    packet, kw = receipt(sku)
    mib = 1024**2
    samples = tuple(_summary_sample(packet.training[0], f"sweep-{r}-{w}", b if sku == B300 else l,
                    launches=1, read_bytes=r*mib, write_bytes=w*mib, streaming_proof=True,
                    arena_bytes=576*mib, rotation_slots=576//max(r, w))
                    for r, w, b, l in SWEEP)
    kw["request"] = replace(kw["request"], schema="selkie.learn.roof.v2",
                            cold_proof="rotating_arena", arena_bytes=576*mib)
    return replace(packet, schema=kw["request"].schema, training=samples[:6], validation=samples[6:]), kw


@pytest.mark.parametrize("sku, reference, limit", [
    (B300, (864.88, 908.49, 283.05, 1.256, 3.345), .04),
    (L4, (258.02, 249.38, 616.46, 1.174, 2.449), .03),
])
def test_turnaround_sweep(sku, reference, limit):
    packet, kw = diagnostic_sweep(sku)
    # Reproduce the diagnostic's unweighted reference independently.
    x = np.array([[1., r*2**20/1e9, w*2**20/1e9, min(r, w)*2**20/1e9] for r, w, *_ in SWEEP])
    y = np.array([s.duration_us for s in packet.training + packet.validation])
    beta = np.linalg.lstsq(x[:6], y[:6], rcond=None)[0]
    err = 100 * abs(x[6:] @ beta / y[6:] - 1)
    assert (1e6/beta[1], 1e6/beta[2], beta[3]) == pytest.approx(reference[:3], abs=.005)
    assert (err.mean(), err.max()) == pytest.approx(reference[3:], abs=.0005)
    # Admission weights each duration by its own measured uncertainty.
    fit = admit_roof_channels(packet, **kw)
    assert fit.channels == ("bw",), fit.provenance
    assert (fit.dram_read_gbs, fit.dram_write_gbs) == pytest.approx(reference[:2], rel=.02)
    assert fit.rw_turnaround_us_per_gb == pytest.approx(reference[2], rel=.05)
    d = fit.decisions[0]
    assert d.information_min >= 1 and d.training_groups == 6 and d.validation_groups == 8
    assert d.candidate_mape < .015 and d.worst_group_error < limit
    # Equal-error refresh must be rejected; a strictly improved refresh passes.
    assert admit_roof_channels(packet, incumbent=fit, **kw).decisions[0].reasons == ("HOLDOUT_REGRESSION",)
    worse_incumbent = replace(fit, dram_read_gbs=fit.dram_read_gbs * 1.04, dram_write_gbs=fit.dram_write_gbs * 1.04)
    refreshed = admit_roof_channels(packet, incumbent=worse_incumbent, **kw)
    assert refreshed.bw_accepted
    assert refreshed.decisions[0].candidate_mape < refreshed.decisions[0].incumbent_mape - 1e-4
    shifted = replace(fit, rw_turnaround_us_per_gb=fit.rw_turnaround_us_per_gb * 1.07)
    assert admit_roof_channels(packet, incumbent=shifted, **kw).decisions[0].reasons == ("REFRESH_TRUST_REGION",)


@pytest.mark.parametrize("attrs", [dict(streaming_proof=False), dict(rotation_slots=3),
                                   dict(arena_bytes=64*2**20), dict(rotation_slots=None)])
def test_rotation_requires_proven_two_l2_reuse_distance(attrs):
    packet, kw = diagnostic_sweep(L4)
    bad = change_sample(packet.training[0], **attrs)
    result = admit_roof_channels(replace(packet, training=(bad, *packet.training[1:])), **kw)
    assert result.decisions[0].reasons == ("INSUFFICIENT_FLUSH",)


def test_turnaround_block_median_and_spread():
    packet, kw = diagnostic_sweep()
    baseline = admit_roof_channels(packet, **kw)
    def blocks(scales):
        def scaled(samples):
            return tuple(replace(change_sample(s, block_id=i), group_id=f"{i}-{s.group_id}",
                                 duration_us=s.duration_us*f, raw_us=tuple(t*f for t in s.raw_us))
                         for i, f in enumerate(scales) for s in samples)
        return replace(packet, training=scaled(packet.training), validation=scaled(packet.validation))
    center = admit_roof_channels(blocks((1., 1.01, 1.015)), **kw)
    assert center.rw_turnaround_us_per_gb == pytest.approx(baseline.rw_turnaround_us_per_gb * 1.01)
    assert admit_roof_channels(blocks((1., 1.01, 1.1)), **kw).decisions[0].reasons == ("BLOCK_SPREAD",)


@pytest.mark.parametrize("indices, penalty", [
    ((0, 1, 4, 5), 0.),  # min(R,W) is identical to W
    ((0, 1, 4), 0.),     # only three independent observations
    (range(6), -10.),    # identifiable, with the wrong sign
    (range(6), 0.),      # a numerical epsilon must not survive the Fisher check
])
def test_three_parameter_fallback(indices, penalty):
    packet, kw = diagnostic_sweep()
    def additive(s):
        r, w = (s.static_attrs[k] for k in ("read_bytes", "write_bytes"))
        y = 4 + r/800000 + w/850000 + min(r, w)*penalty/1e9
        return _summary_sample(s, s.group_id, (y, 0.))
    train = tuple(additive(packet.training[i]) for i in indices)
    held = tuple(map(additive, packet.validation))
    fit = admit_roof_channels(replace(packet, training=train, validation=held), **kw)
    assert fit.bw_accepted and fit.rw_turnaround_us_per_gb is None
    assert (fit.dram_read_gbs, fit.dram_write_gbs) == pytest.approx((800., 850.), rel=.01)


def graph_sweep(sku):
    packet, kw = receipt(sku)
    train, held = [], []
    for lanes, kind, rows in zip((4, 1), ("forkjoin_4lane", "serial_1x1_cap"), GRAPH[sku]):
        for k, stats in zip((32, 64, 128), rows):
            s = _summary_sample(packet.training[0], f"{kind}-{k}", stats, dispatch_mode="graphed",
                launches=k, graph_kind=kind, lanes=lanes, nodes=k, edges=k-lanes, anchor_id="1x1",
                barriers=k-1 if lanes == 1 else 0, drain_kind="incremental")
            (held if k == 64 else train).append(s)
    return replace(packet, schema=kw["request"].schema, training=tuple(train), validation=tuple(held)), kw


@pytest.mark.parametrize("sku, issue, drain", [(B300, .2161, .4232), (L4, .2427, .6626)])
def test_bounded_fork_join_and_incremental_drain(sku, issue, drain):
    packet, kw = graph_sweep(sku)
    slopes = [np.polyfit((32, 64, 128), [r[0] for r in rows], 1)[0] for rows in GRAPH[sku]]
    assert (slopes[0], slopes[1]-slopes[0]) == pytest.approx((issue, drain), abs=.0001)
    bounds = physical_bounds_v2(kw["identity"].profile)
    assert bounds["graphed_issue_us"] == (.005, 20.)
    assert bounds["serial_drain_us"] == (.005, 100.)
    fit = admit_roof_channels(packet, **kw)
    assert fit.channels == ("graphed_issue", "drain"), fit.provenance
    assert (fit.drain_mode, fit.drain_kind) == ("graphed", "incremental")
    assert (fit.graphed_issue_us, fit.serial_drain_us) == pytest.approx((issue, drain), abs=.001)
    stock = kw["identity"].profile
    live = apply_physical(stock, fit, mode="graphed")
    assert live.graphed_issue_us == fit.graphed_issue_us and live.serial_drain_us == fit.serial_drain_us
    assert live.knowledge.sync.eager_dispatch_us == stock.knowledge.sync.eager_dispatch_us
    assert apply_physical(stock, fit, mode="direct").serial_drain_us == stock.serial_drain_us
    assert all(d.validation_groups == 1 and d.candidate_mape < .02 for d in fit.decisions if d.accepted)
    invalid = change_sample(packet.validation[0], edges=0)
    assert not admit_roof_channels(replace(packet, validation=(invalid, packet.validation[1])), **kw).channels


def clean_blocks(packet, count=3, repeats=19):
    """Synthetic multi-block fixture, distinct from the single-block diagnostic receipts."""
    def build(rows):
        for i in range(count):
            for s in rows:
                y = s.duration_us * (1 + (i-1)*.0001)
                raw = tuple(y * (1 + .0002*(j-(repeats-1)/2)) for j in range(repeats))
                yield replace(change_sample(s, block_id=i), group_id=f"{i}-{s.group_id}",
                              duration_us=y, raw_us=raw, **timing_quality(raw))
    return replace(packet, schema="selkie.learn.roof.v2", training=tuple(build(packet.training)),
                   validation=tuple(build(packet.validation)))


def test_unvalidated_80us_and_weak_matched_drains():
    packet, kw = receipt()
    control, serial = packet.training[1:3]
    y = control.duration_us + 80*31
    altered = _summary_sample(serial, "P2", (y, 0.))
    fit = admit_roof_channels(replace(packet, training=(*packet.training[:2], altered, *packet.training[3:])), **kw)
    assert fit.bw_accepted and fit.serial_drain_us is None
    assert fit.decisions[3].reasons == ("NO_BARRIER_HOLDOUT",)
    held = tuple(replace(s, group_id="held-" + s.group_id) for s in (control, serial))
    weak = admit_roof_channels(replace(packet, validation=held), **kw)
    assert weak.decisions[3].reasons == ("INSUFFICIENT_INFORMATION",)


@pytest.mark.parametrize("sku", [B300, L4])
def test_standard_cannot_self_authorize_rotation(sku):
    packet, kw = receipt(sku)
    def spoof(s):
        return change_sample(s, flush_bytes=0, streaming_proof=True,
                             arena_bytes=3*max(s.static_attrs["read_bytes"], s.static_attrs["write_bytes"]),
                             rotation_slots=3)
    bad = replace(packet, schema=kw["request"].schema, training=tuple(map(spoof, packet.training)),
                  validation=tuple(map(spoof, packet.validation)))
    assert admit_roof_channels(bad, **kw).decisions[0].reasons == ("INSUFFICIENT_FLUSH",)


def test_displaced_control_has_no_influence_on_stream():
    packet, kw = receipt(L4)
    expected = admit_roof_channels(packet, **kw)
    s = packet.training[0]
    displaced = replace(s, duration_us=s.duration_us*10, raw_us=tuple(t*10 for t in s.raw_us))
    fit = admit_roof_channels(replace(packet, training=(displaced, *packet.training[1:])), **kw)
    assert fit.bw_accepted and not fit.direct_launch_accepted
    assert (fit.dram_read_gbs, fit.dram_write_gbs) == (expected.dram_read_gbs, expected.dram_write_gbs)


def test_v2_persistence_quality_and_stock_gate():
    packet, kw = diagnostic_sweep()
    for count, repeats in ((1, 19), (2, 19), (3, 14)):
        assert not admit_roof_channels(clean_blocks(packet, count, repeats), **kw).persistable
    clean = clean_blocks(packet)
    assert admit_roof_channels(clean, **kw).persistable
    noisy = _summary_sample(clean.training[0], "noisy", (clean.training[0].duration_us, .031))
    assert not admit_roof_channels(replace(clean, training=(noisy, *clean.training[1:])), **kw).persistable
    p = kw["identity"].profile
    def make(s, scale):
        a = s.static_attrs
        y = 3 + scale*(a["read_bytes"]/p.dram_read_gbs + a["write_bytes"]/p.dram_write_gbs)/1000
        return _summary_sample(s, s.group_id, (y, .001))
    for factor in (1., 1.02):
        worse = replace(packet, training=tuple(make(s, factor) for s in packet.training),
                        validation=tuple(make(s, 1.) for s in packet.validation))
        assert admit_roof_channels(worse, **kw).decisions[0].reasons == ("NO_VALIDATED_IMPROVEMENT",)


@pytest.mark.parametrize("sku, mape", [(B300, 1.175), (L4, .910)])
def test_deployed_turnaround_prediction(sku, mape):
    from selkie.runtime.learn_calibration import predict_memory_us
    from selkie.lower.hw_solver import evaluate_split_k_cost
    from selkie.target import TargetProfile
    packet, kw = diagnostic_sweep(sku)
    fit = admit_roof_channels(packet, **kw)
    live = apply_physical(kw["identity"].profile, fit)
    assert live.rw_turnaround_us_per_gb == fit.rw_turnaround_us_per_gb > 0
    assert TargetProfile.from_dict(live.to_dict()) == live
    assert "rw_turnaround_us_per_gb" not in kw["identity"].profile.to_dict()
    for bad in (-1., True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            replace_profile_consistent(live, rw_turnaround_us_per_gb=bad)
    def predict(s):
        a = s.static_attrs
        r, w = a["read_bytes"], a["write_bytes"]
        memory = evaluate_split_k_cost(grid=1, cores=1, split_k=1, m=1, n=1, t_tile_us=0.,
            weight_bytes=r, output_bytes=w, dram_read_gbs=live.dram_read_gbs,
            dram_write_gbs=live.dram_write_gbs, rw_turnaround_us_per_gb=live.rw_turnaround_us_per_gb)
        assert memory.memory_us == pytest.approx(predict_memory_us(live, r, w))
        return memory.memory_us
    weights = [1/(s.duration_us**2 * (.01**2 + (s.iqr_over_median/1.349)**2)) for s in packet.training]
    intercept = np.average([s.duration_us-predict(s) for s in packet.training], weights=weights)
    errors = [abs((intercept+predict(s))/s.duration_us-1) for s in packet.validation]
    assert mean(errors) == pytest.approx(fit.decisions[0].candidate_mape)
    assert 100*mean(errors) == pytest.approx(mape, abs=.001)


def test_original_v1_reader_and_payload_digest():
    import subprocess
    import types
    from selkie.learn_math import evidence_to_dict
    source = subprocess.check_output(["git", "show", "9b06a4b:selkie/learn_math.py"])
    original = types.ModuleType("original_learn_math")
    exec(compile(source, "9b06a4b:selkie/learn_math.py", "exec"), original.__dict__)
    _, kw = receipt()
    key = kw["identity"].key
    d = Design(key_digest=key.digest)
    args = ("dense", digest_json(1), digest_json(2), (1.,), .003)
    wire = evidence_to_dict(summarize([Observation(*args)], design=d), key)
    assert [c["n"] for c in wire["buckets"][0]["cells"]] == [1, 1]
    old_design = original.Design(key_digest=key.digest)
    old = original.summarize([original.Observation(*args)], design=old_design)
    assert original.evidence_from_dict(wire, key=key, design=old_design) == old
    assert original.evidence_to_dict(old, key) == wire


def test_mixed_rank_blocks_use_one_model():
    packet, kw = diagnostic_sweep()
    def additive(s):
        a = s.static_attrs
        y = 5 + a["read_bytes"]/740_000 + a["write_bytes"]/820_000
        return _summary_sample(s, s.group_id, (y, .01))
    packet = clean_blocks(replace(packet, training=tuple(map(additive, packet.training)),
                                  validation=tuple(map(additive, packet.validation))))
    # The first block lacks any mixed training rows. The others have a small positive penalty.
    def shifted(s):
        a = s.static_attrs
        if a["block_id"] and a["write_bytes"] and a["read_bytes"]:
            return _summary_sample(s, s.group_id, (s.duration_us + 45*min(a["read_bytes"], a["write_bytes"])/1e9, .001))
        return s
    packet = replace(packet, training=tuple(shifted(s) for s in packet.training if
                     s.static_attrs["block_id"] or not (s.static_attrs["read_bytes"] and s.static_attrs["write_bytes"])))
    fit = admit_roof_channels(packet, **kw)
    assert fit.persistable and fit.bw_accepted and fit.rw_turnaround_us_per_gb is None, fit.provenance


def test_tpu_streaming_requires_authorization_and_span():
    packet, kw = diagnostic_sweep()
    p = resolve_profile("tpu_v6e_1")
    p = replace(p, key=replace(p.key, backend="tpu_pallas"), projection_fixture=None)
    sku = SkuFingerprint.from_target_profile(p)
    key = replace(kw["identity"].key, sku_fingerprint=digest_json(sku.to_dict()))
    identity = LiveIdentity(key, p, sku)
    design = Design(key_digest=key.digest, physical_priors=physical_priors(p))
    regime = calibration_regime(identity, PROBE)
    request = RoofRequest(key.digest, design.design_digest, PROBE, packet.schema, (), regime)
    def stream(s):
        r, w = (s.static_attrs[k] for k in ("read_bytes", "write_bytes"))
        return replace(_summary_sample(s, s.group_id, (2 + r/1_300_000 + w/1_100_000, .001),
                                       streaming_bytes=r+w, dispatch_mode="device"), sku=sku)
    rows = tuple(map(stream, packet.training + packet.validation))
    proof = replace(packet.safety, context_digest=key.digest)
    packet = RoofPacket(key.digest, design.design_digest, PROBE, rows[:6], rows[6:], proof,
                        request.schema, (), regime)
    kw = dict(identity=identity, design=design, request=request)
    assert not admit_roof_channels(packet, **kw).bw_accepted
    kw["request"] = replace(request, cold_proof="streaming")
    assert admit_roof_channels(packet, **kw).bw_accepted
    bare = change_sample(rows[0], streaming_bytes=None)
    assert not admit_roof_channels(replace(packet, training=(bare, *rows[1:6])), **kw).bw_accepted


def test_v1_response_to_v2_request_cannot_bypass_quality():
    packet, kw = receipt(B300)
    assert admit_roof_channels(packet, **kw).persistable
    v2_req = replace(kw["request"], schema="selkie.learn.roof.v2")
    downgraded = admit_roof_channels(packet, **{**kw, "request": v2_req})
    assert downgraded.bw_accepted and not downgraded.persistable
    assert "DIAGNOSTIC_QUALITY" in downgraded.decisions[0].reasons


def test_mixed_durable_bw_and_diagnostic_graph_isolation():
    from selkie.runtime.learn_calibration import durable_fit
    bw_pkt, kw = diagnostic_sweep(B300)
    bw_clean = clean_blocks(bw_pkt)
    graph_pkt, _ = graph_sweep(B300)
    # 9-repeat single-block graph sweep combined with 3-block clean BW sweep.
    def nine_rep(s):
        raw = tuple(s.duration_us * (1 + .001 * (j - 4)) for j in range(9))
        return replace(s, raw_us=raw, **timing_quality(raw))
    graph_9 = replace(graph_pkt,
                      training=tuple(map(nine_rep, graph_pkt.training)),
                      validation=tuple(map(nine_rep, graph_pkt.validation)))
    combined = replace(bw_clean,
                       training=bw_clean.training + graph_9.training,
                       validation=bw_clean.validation + graph_9.validation)
    fit = admit_roof_channels(combined, **kw)
    assert fit.bw_accepted and fit.graphed_issue_accepted and not fit.persistable
    durable = durable_fit(fit)
    assert durable is not None and durable.channels == ("bw",) and durable.persistable


def test_m5u_exact_103_ceiling_boundary():
    from selkie.counters import KernelCounterRecord, detect_hot_cache_mirage
    from selkie.target import SYNTHETIC_M5U_PROFILE as M5
    exact = KernelCounterRecord("dot", "dense", "cold_flushed_micro", 1000.,
                                per_iter_flush=True, flush_bytes=2 * M5.cache_bytes,
                                compulsory_read_bytes=1_144_898_560, compulsory_write_bytes=0)
    assert not detect_hot_cache_mirage(exact, M5).is_mirage
    assert detect_hot_cache_mirage(replace(exact, compulsory_read_bytes=1_144_898_570), M5).is_mirage
