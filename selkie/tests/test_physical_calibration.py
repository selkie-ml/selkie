"""CPU replay of the Wave 46 timing sweeps and physical calibration gates."""
from dataclasses import replace
from math import ceil
from statistics import median

import numpy as np
import pytest

from selkie.calibrate import PhysicalCalibrator, predict_regime_us
from selkie.counters import (CusumDriftState, KernelCounterRecord, PredictedPhysics,
                             ResidualCalibrator, update_cusum_drift, validate_counter_batch,
                             validate_counter_records)
from selkie.target import (CounterSample, RegimeCalibration, SkuFingerprint,
                           SkuFingerprintMismatch, SYNTHETIC_M5U_PROFILE, nvidia_profile_from_table)


_GQA = "gqa_paged_decode"
_GROUPS = (
    (1, 512), (1, 4096), (3, 1024), (4, 512), (4, 4096), (8, 1024),  # train
    (1, 1024), (3, 512), (3, 4096), (4, 1024), (8, 512), (8, 4096),  # unseen
)
# Seven repeats per candidate, in ns. Casting milliseconds to float32
# recovers every original event timing exactly. Within a group S = 1, 2, 4, 8.
_B300_MIG = (
    'b300_mig1g_sm103',
    SkuFingerprint('nvidia', 'sm_103a', 'nvidia b300 sxm6 ac mig 1g.34gb', 18, 15859712, 13),
    -1.35410609441894,
    (  # 64, 96, 128, 192 MiB stream reads
        (88544, 91616, 90432, 90336, 90304, 89472, 89536),
        (129696, 129664, 130880, 130528, 131424, 129792, 130272),
        (171456, 170528, 170304, 170272, 169696, 170944, 172064),
        (249472, 248896, 251584, 249376, 252224, 252288, 249984),
    ), (
        (66208, 65024, 65184, 65408, 65312, 65280, 64544),  # B=1 ctx=512
        (38816, 39264, 38976, 39264, 39232, 39936, 39040),
        (28000, 27968, 27008, 26400, 26752, 26560, 26752),
        (23072, 22912, 22752, 22336, 22560, 22880, 22848),
        (450464, 451360, 451744, 451808, 451968, 450144, 450176),  # B=1 ctx=4096
        (232480, 232896, 232416, 232672, 232608, 233024, 233024),
        (133536, 133536, 132384, 133184, 132864, 133184, 132864),
        (87072, 86048, 85984, 85056, 84864, 85440, 85824),
        (129760, 129312, 129536, 129984, 129280, 129920, 130848),  # B=3 ctx=1024
        (76192, 77280, 75744, 81952, 75392, 75616, 76000),
        (84288, 79808, 79488, 79008, 79680, 79104, 78976),
        (72032, 72864, 70752, 71136, 73056, 71328, 71232),
        (70560, 70400, 72608, 68864, 69760, 69632, 70624),  # B=4 ctx=512
        (49664, 49152, 49280, 49152, 48864, 49664, 48736),
        (51392, 51968, 51328, 51840, 51168, 52896, 53152),
        (57344, 56640, 57216, 56992, 57312, 57472, 60416),
        (492832, 491520, 491232, 492800, 494144, 493088, 491968),  # B=4 ctx=4096
        (299360, 296704, 296992, 296992, 298240, 298208, 299008),
        (302912, 302336, 301472, 301280, 302112, 301952, 300736),
        (299616, 297792, 298432, 298400, 297408, 298432, 298496),
        (152480, 152224, 153600, 153376, 152960, 153088, 153248),  # B=8 ctx=1024
        (160224, 159552, 157568, 159456, 159488, 159648, 157984),
        (160224, 160032, 160832, 160960, 162048, 161856, 161632),
        (172672, 171648, 171136, 171264, 171392, 171296, 171200),
        (122496, 120544, 120480, 120928, 120608, 121600, 120768),  # B=1 ctx=1024
        (68128, 68128, 67712, 67296, 67104, 68096, 65760),
        (41664, 42720, 43392, 42528, 42624, 41024, 42592),
        (33248, 31648, 31360, 32512, 33056, 32672, 32512),
        (70464, 69984, 68992, 70304, 69600, 69760, 73152),  # B=3 ctx=512
        (44480, 44384, 44800, 45184, 44736, 44000, 44608),
        (47872, 46848, 46912, 48288, 47232, 46624, 46720),
        (46016, 46496, 45440, 44800, 44352, 44480, 44480),
        (492800, 491296, 491008, 492448, 491840, 493120, 491296),  # B=3 ctx=4096
        (268672, 268128, 268352, 268896, 268032, 266912, 268064),
        (272480, 270016, 269248, 271776, 270240, 269984, 270304),
        (225856, 225536, 224448, 225472, 224992, 225312, 226080),
        (131360, 130912, 130624, 130816, 130176, 130496, 130176),  # B=4 ctx=1024
        (84576, 84512, 84096, 84928, 83168, 83744, 83840),
        (88640, 88704, 87104, 87968, 88064, 86944, 87808),
        (91904, 91584, 91584, 91136, 92704, 91552, 90880),
        (84352, 81472, 83392, 81600, 81568, 81600, 83584),  # B=8 ctx=512
        (88352, 87744, 87904, 87936, 86816, 87328, 88160),
        (92448, 91456, 91168, 91392, 91328, 90720, 92224),
        (102720, 101120, 101248, 101856, 101184, 101376, 101728),
        (575200, 574784, 575232, 575296, 575040, 577824, 574432),  # B=8 ctx=4096
        (584672, 583520, 583552, 583008, 583040, 582624, 584704),
        (567776, 566720, 569312, 566848, 566880, 568608, 568096),
        (569184, 569472, 568832, 569472, 568672, 570528, 570048),
    ),
)

_L4 = (
    'l4_24gb_sm89',
    SkuFingerprint('nvidia', 'sm_89', 'nvidia l4', 58, 50331648, 13),
    0.0,
    (  # 64, 96, 128, 192 MiB stream reads
        (266240, 264192, 263168, 264192, 264192, 264192, 264192),
        (395264, 393216, 393216, 394208, 393216, 394304, 392192),
        (526336, 523264, 523264, 523264, 523264, 524288, 523264),
        (783360, 781312, 782336, 781312, 781312, 781312, 782336),
    ), (
        (67584, 67584, 67584, 68608, 67552, 66560, 66560),  # B=1 ctx=512
        (41984, 41984, 40960, 41984, 48128, 41984, 40960),
        (29696, 28672, 28672, 27648, 27648, 27648, 27648),
        (23584, 24576, 23552, 23552, 23552, 22528, 23552),
        (461824, 452608, 451584, 451584, 452608, 452608, 451584),  # B=1 ctx=4096
        (236544, 237568, 236544, 236544, 236544, 237568, 236544),
        (128000, 128000, 125952, 128000, 126976, 126976, 126976),
        (84992, 86016, 84992, 84992, 83968, 84992, 84992),
        (132096, 132000, 132096, 132096, 138208, 132096, 132096),  # B=3 ctx=1024
        (78848, 77824, 77824, 77824, 77824, 78848, 77792),
        (66560, 63424, 63488, 62464, 63488, 62464, 62464),
        (67552, 65536, 66528, 65504, 65536, 66560, 65536),
        (67584, 67584, 67584, 66560, 66560, 68608, 66560),  # B=4 ctx=512
        (49152, 48128, 49152, 46080, 48128, 48128, 48128),
        (46080, 46080, 47104, 46080, 48128, 45056, 46080),
        (54272, 55296, 55296, 54272, 55296, 54272, 54272),
        (437248, 441344, 436224, 435200, 435200, 435200, 435200),  # B=4 ctx=4096
        (281600, 290816, 277504, 280576, 278528, 281600, 279552),
        (274432, 271360, 271360, 272384, 270336, 271360, 272384),
        (318464, 310272, 311296, 309248, 316416, 310272, 317440),
        (145408, 143360, 144384, 142336, 144384, 143328, 142336),  # B=8 ctx=1024
        (146432, 142336, 140288, 141312, 141312, 140288, 140288),
        (163840, 162816, 161792, 160768, 161792, 162816, 167872),
        (151552, 148480, 148480, 147456, 149504, 146432, 147456),
        (119808, 117760, 116736, 117760, 117760, 116736, 116736),  # B=1 ctx=1024
        (67584, 67584, 66560, 66560, 66560, 66560, 67584),
        (41984, 40960, 40960, 40960, 40960, 39936, 41984),
        (32768, 31744, 31744, 30720, 30720, 30720, 31744),
        (73728, 71680, 72704, 72704, 72704, 71680, 72704),  # B=3 ctx=512
        (46080, 45056, 46080, 45056, 45056, 45056, 45056),
        (40960, 38848, 38912, 38912, 39936, 37888, 38912),
        (41984, 40960, 38912, 38912, 40960, 39936, 40960),
        (444416, 444416, 442368, 452608, 442368, 443392, 442368),  # B=3 ctx=4096
        (235520, 234496, 234496, 235520, 234496, 234496, 234496),
        (207808, 207872, 206848, 207872, 205824, 205824, 205824),
        (212992, 214016, 210944, 209856, 210944, 209920, 212992),
        (128000, 128000, 126976, 126976, 126976, 126976, 125952),  # B=4 ctx=1024
        (84992, 82944, 81920, 83968, 81856, 82944, 82944),
        (79872, 78848, 77824, 77824, 78848, 78848, 76800),
        (90112, 91136, 91136, 90112, 92160, 90112, 92160),
        (80896, 80896, 81920, 78848, 77824, 79840, 78848),  # B=8 ctx=512
        (78848, 78848, 77824, 78848, 78848, 77824, 76800),
        (91104, 91136, 91136, 92160, 91136, 90112, 89184),
        (83968, 83968, 81920, 83968, 83968, 82944, 82944),
        (545792, 544768, 542720, 537600, 538624, 544768, 545792),  # B=8 ctx=4096
        (528384, 526336, 527360, 528384, 530432, 529408, 529408),
        (604160, 613376, 613376, 615424, 613376, 613376, 613376),
        (560096, 566272, 558080, 564224, 559008, 559104, 565248),
    ),
)


def _receipt(device, *, include_quality=False):
    prior, sku, drift, dense, gqa = device
    profile = nvidia_profile_from_table(prior)

    def sample(kind, group, candidate, ns, attrs):
        raw = tuple(float(np.float32(t / 1e6)) * 1000 for t in ns)
        timing = median(raw)
        quality = {}
        if include_quality:
            q1, q3, p95 = np.percentile(raw, [25, 75, 95]).tolist()
            quality = dict(iqr_over_median=(q3 - q1) / timing, p95_over_median=p95 / timing)
        return CounterSample("tier0_calibration", sku, kind, group, str(candidate), timing,
                             perturbation_pct=0., anchor_drift_pct=drift, parity_ok=True,
                             static_attrs=attrs, raw_us=raw, **quality)

    streams = [sample("dense_stream", str(mib), 1, times, {"shape_bytes": mib << 20})
               for mib, times in zip((64, 96, 128, 192), dense, strict=True)]
    rows = []
    for i, (b, ctx) in enumerate(_GROUPS):
        for j, split in enumerate((1, 2, 4, 8)):
            attrs = dict(waves=ceil(b*8*split / (sku.n_cores*4)), ctx_per_split=ceil(ctx / split),
                         kv_bytes=2*b*8*ctx*128*2, launches=1 if split == 1 else 2,
                         partial_rw_bytes=0 if split == 1 else 2*b*32*split*130*4)
            rows.append(sample(_GQA, f"{b}/{ctx}", split, gqa[4*i+j], attrs))
    return profile, sku, streams, rows[:24], rows[24:]


def _replay(profile, sku, streams, train, held):
    overlay = PhysicalCalibrator().fit(streams + train, sku, profile)
    regime = overlay.regime(_GQA)
    assert overlay.accepted and regime.decision == "enabled"
    assert (regime.n_groups, regime.n_samples, regime.n_fitted_dof) == (6, 24, 3)
    assert {row.group_id for row in train}.isdisjoint(row.group_id for row in held)
    predicted, baseline = [], []
    for row in held:
        a = row.static_attrs
        baseline.append(a["kv_bytes"] / (1000*profile.dram_read_gbs) + a["launches"]*profile.issue_us
                        + a["partial_rw_bytes"] / (1000*profile.cache_gbs))
        predicted.append(predict_regime_us(regime, a, overlay.tier_b_params, profile))
    observed = np.array([r.duration_us for r in held]).reshape(6, 4)

    def regret(values):
        choices = np.array(values).reshape(6, 4).argmin(axis=1)
        return np.mean(observed[np.arange(6), choices] / observed.min(axis=1) - 1.)

    return overlay, regret(baseline), regret(predicted), np.mean(abs(predicted / observed.ravel() - 1.))


@pytest.mark.parametrize("device,before,after,mape,rate,gather,logo", [
    (_B300_MIG, .83852680, .00217926, .062499, 777.232, 236.334, .0109167),
    (_L4, .89594030, .01592283, .038319, 256.082, 254.027, .0154832),
], ids=["b300_mig1g_sm103", "l4_sm89"])
def test_g1_unseen_decode_and_g2_stream_isolation(device, before, after, mape, rate, gather, logo):
    # Replay timing and variance separately from the stricter G4 jitter audit below.
    profile, sku, streams, train, held = _receipt(device)
    overlay, stock, fitted, error = _replay(profile, sku, streams, train, held)
    assert fitted <= .03 and 5 * fitted <= stock
    assert (stock, fitted, error) == pytest.approx((before, after, mape), abs=1e-5)
    regime = overlay.regime(_GQA)
    assert regime.logo_regret == pytest.approx(logo, abs=1e-6)
    assert regime.param("bw_gather_read_gbs") == pytest.approx(gather, abs=.002)
    assert regime.param("tau_cta_wave_us") > 6
    doubled = [replace(r, duration_us=2*r.duration_us, raw_us=tuple(2*t for t in r.raw_us)) for r in held]
    replay, _, _, changed = _replay(profile, sku, streams, train, doubled)
    assert replay == overlay and changed > error + .3

    rates = overlay.tier_b_map()
    assert rates == PhysicalCalibrator().fit(streams, sku, profile).tier_b_map()
    assert rates["bw_stream_read_gbs"] == pytest.approx(rate, abs=.002)
    assert rates["bw_write_gbs"] == profile.dram_write_gbs
    stream = RegimeCalibration("dense_stream", "enabled", ())
    times = [predict_regime_us(stream, r.static_attrs, rates, profile) for r in streams]
    assert np.mean([abs(t/r.duration_us - 1) for t, r in zip(times, streams)]) <= .03
    assert PhysicalCalibrator().fit(train, sku, profile).tier_b_map()["bw_stream_read_gbs"] == profile.dram_read_gbs


@pytest.mark.parametrize("device,n_bad", [(_B300_MIG, 1), (_L4, 2)], ids=["b300_mig1g_sm103", "l4_sm89"])
def test_g4_original_receipt_jitter_is_not_promotable(device, n_bad):
    profile, sku, streams, train, _ = _receipt(device, include_quality=True)
    validation = validate_counter_batch(streams + train)
    assert len(validation.rejected_samples) == n_bad
    assert "HIGH_IQR" in validation.rejection_reasons
    overlay = PhysicalCalibrator().fit(streams + train, sku, profile)
    assert not overlay.accepted and not overlay.tier_b_params and not overlay.regimes


_PROFILE = nvidia_profile_from_table("l4_24gb_sm89")
_SKU = SkuFingerprint.from_target_profile(_PROFILE)
_ROW = CounterSample("tier0_calibration", _SKU, "dense_stream", "g", "c", 100., 0.,
                     static_attrs={"shape_bytes": 27_000_000})


@pytest.mark.parametrize("edits,codes", [
    (dict(anchor_drift_pct=8.), ("ANCHOR_DRIFT",)),
    (dict(perturbation_pct=3.5), ("PERTURBATION_EXCEEDED",)),
    (dict(perturbation_pct=None), ("PERTURBATION_MISSING",)),
    (dict(tier="tier1_diagnostic", diagnostic_only=True), ("TIER1_NOT_ALLOWED", "DIAGNOSTIC_ONLY")),
    (dict(iqr_over_median=.031), ("HIGH_IQR",)),
    (dict(p95_over_median=1.061), ("HIGH_P95_TAIL",)),
    (dict(parity_ok=False), ("PARITY_FAILED",)),
    (dict(duration_us=None), ("INVALID_DURATION",)),
])
def test_g4_batch_veto(edits, codes):
    bad = replace(_ROW, **edits)
    rows = [_ROW, bad, bad]
    validation = validate_counter_batch(rows)
    assert not validation.accepted and validation.rejection_reasons == codes
    assert validation.accepted_samples == (_ROW,)
    assert validation.rejected_samples == ((bad, codes), (bad, codes))
    overlay = PhysicalCalibrator().fit(rows, _SKU, _PROFILE)
    assert not overlay.accepted and overlay.rejection_reasons == codes
    assert overlay.tier_b_params == overlay.regimes == ()


def test_batch_boundaries_and_identity():
    row = replace(_ROW, perturbation_pct=-2., anchor_drift_pct=2., iqr_over_median=.03, p95_over_median=1.06)
    assert validate_counter_batch([row]).accepted
    assert validate_counter_batch([replace(row, perturbation_pct=None)],
                                  require_measured_perturbation=False).accepted
    assert not validate_counter_batch([]).accepted
    other = replace(_SKU, driver_major=13)
    assert validate_counter_batch([row], expected_sku=other).rejection_reasons == ("SKU_MISMATCH",)
    with pytest.raises(SkuFingerprintMismatch):
        PhysicalCalibrator().fit([row], other, _PROFILE)
    with pytest.raises(SkuFingerprintMismatch):
        PhysicalCalibrator().fit([row], _SKU, nvidia_profile_from_table(_B300_MIG[0]))


@pytest.mark.parametrize("varied", [False, True])
def test_stream_write_requires_independent_excitation(varied):
    rows = []
    for i in range(1, 11):
        read = i * 10_000_000
        write = (11 - i) * 10_000_000 if varied else read
        rows.append(replace(_ROW, group_id=str(i), duration_us=read/240_000 + write/200_000,
                            static_attrs=dict(read_bytes=read, write_bytes=write)))
    rates = PhysicalCalibrator().fit(rows, _SKU, _PROFILE).tier_b_map()
    if varied:
        assert rates["bw_stream_read_gbs"] == pytest.approx(240., rel=.001)
        assert rates["bw_write_gbs"] == pytest.approx(200., rel=.001)
    else:
        assert rates["bw_write_gbs"] == _PROFILE.dram_write_gbs


@pytest.mark.parametrize("sign", [1, -1])
def test_g4_drift_quarantine_and_driver_reset(sign):
    initial = CusumDriftState(driver_major=13)
    first = update_cusum_drift(initial, [sign*6, sign*8, 0])
    assert first.status == "SUSPECT_CONTENTION" and first.median_abs_z == 6
    assert first.state.suspect_batches == 1 and first.state.s_pos == first.state.s_neg == 0
    assert update_cusum_drift(first.state, [0]).state == replace(initial, n_clean_batches=1)
    assert update_cusum_drift(first.state, [-sign*7]).status == "SUSPECT_CONTENTION"
    assert update_cusum_drift(first.state, [sign*6]).status == "REGIME_RECALIBRATE"
    elevated = update_cusum_drift(initial, [sign*4])
    assert elevated.status == "OK"
    equal = update_cusum_drift(elevated.state, [sign*4])
    assert equal.status == "OK" and max(equal.state.s_pos, equal.state.s_neg) == 5
    assert update_cusum_drift(equal.state, [sign*2]).status == "REGIME_RECALIBRATE"
    assert CusumDriftState.from_dict(equal.state.to_dict()) == equal.state
    changed = update_cusum_drift(equal.state, [], driver_major=14)
    assert changed.status == "REGIME_RECALIBRATE" and changed.reason == "DRIVER_MAJOR_BUMP"
    assert changed.state.driver_major == 14 and changed.state.n_clean_batches == 0
    overlay = PhysicalCalibrator().fit([_ROW], _SKU, _PROFILE, cusum_state=CusumDriftState())
    assert dict(overlay.cusum_state)["status"] == "OK"


@pytest.mark.parametrize("n,cap", [(2, 0), (3, 1), (7, 1), (8, 2), (9, 3)])
def test_sample_floor(n, cap):
    profile, sku, _, train, _ = _receipt(_B300_MIG)
    rows = [train[i] for i in (0, 3, 7, 1, 2, 4, 5, 6, 8)[:n]]
    regime = PhysicalCalibrator().fit(rows, sku, profile).regime(_GQA)
    assert regime.n_fitted_dof == cap
    assert len(regime.pinned_params) == 3 - cap
    assert regime.decision == "diagnostic" and regime.logo_mape is None


def test_slack_roofline_is_clamped_and_moe_does_not_move_stream():
    rows = [replace(_ROW, kernel_class="moe_gather", duration_us=120.+i,
                    static_attrs=dict(kv_bytes=20_000_000, ctx_per_split=1, waves=1+i))
            for i in range(10)]
    overlay = PhysicalCalibrator().fit(rows, _SKU, _PROFILE)
    regime = overlay.regime("moe_gather")
    assert regime.fisher_clamped == ("tau_kv_block_ns",)
    assert regime.param("tau_kv_block_ns") == 100.
    assert overlay.tier_b_map()["bw_stream_read_gbs"] == _PROFILE.dram_read_gbs


def test_w8a8_intensive_unpack_and_unexcited_dma():
    regime = RegimeCalibration("quant_gemm_w8a8", "enabled", {"vpu_unpack_ns_per_elem": .02})
    def predict(n):
        return predict_regime_us(regime, dict(elems=n, ops=1, launches=0), {}, _PROFILE)
    assert predict(1_000_000) == 20. and predict(2_000_000) == 40.
    rows = [replace(_ROW, kernel_class=regime.kernel_class, group_id=str(i//2), duration_us=predict(i*100_000),
                    static_attrs=dict(elems=i*100_000, ops=1, launches=0)) for i in range(1, 13)]
    fit = PhysicalCalibrator().fit(rows, _SKU, _PROFILE).regime(regime.kernel_class)
    assert fit.param("vpu_unpack_ns_per_elem") == pytest.approx(.02, rel=.001)
    assert set(fit.fisher_clamped) == {"eta_matrix_tops", "tau_dma_ns"}
    assert fit.decision == "enabled"


def test_spec_gap_only_excludes_the_outlier():
    rows = [KernelCounterRecord(name, "dense", "in_situ_whole_graph", us)
            for name, us in (("first", 120), ("second", 120), ("gap", 900))]
    assert rows[0].perturbation_pct is None
    valid, rejected = validate_counter_records(rows, SYNTHETIC_M5U_PROFILE)
    assert not rejected
    update = ResidualCalibrator(SYNTHETIC_M5U_PROFILE).fit_overlay(
        valid, {row.op_name: PredictedPhysics(100) for row in rows})
    assert update.accepted and update.excluded_spec_gap_ops == ("gap",)
    assert not update.excluded_pathology_ops and update.family_scales["dense"] > 1


def test_logo_prediction_only_when_worst_schedule_regresses():
    rows = [replace(_ROW, kernel_class="dense_gemm", group_id=str(i), candidate_id=str(j),
                    static_attrs=dict(ops=108e6 * ops, waves=waves),
                    duration_us=146. if i == 0 and j == 1 else timing)
            for i in range(4) for j, (ops, waves, timing) in enumerate([(100, 1, 130.), (95, 5, 126.)])]
    overlay = PhysicalCalibrator().fit(rows, _SKU, _PROFILE)
    fit = overlay.regime("dense_gemm")
    assert overlay.accepted and fit.decision == "prediction_only"
    assert fit.logo_smape < fit.baseline_logo_smape
    assert fit.logo_regret > fit.baseline_logo_regret + .002 and fit.max_group_regret > .05


def test_logo_rejects_no_gain_and_insufficient_groups():
    streams = [replace(_ROW, group_id=f"s{i}") for i in range(4)]
    fused = [replace(_ROW, group_id=f"f{i}", kernel_class="fused_epilogue_elemwise",
                     duration_us=103.3) for i in range(4)]
    for candidates in (fused, fused[:3]):
        overlay = PhysicalCalibrator().fit(streams + candidates, _SKU, _PROFILE)
        fit = overlay.regime("fused_epilogue_elemwise")
        assert fit.decision == "diagnostic" and not overlay.accepted
        assert overlay.rejection_reasons == ("LOGO_CV_REJECTED",)
        assert (fit.logo_smape is None) == (len(candidates) < 4)
