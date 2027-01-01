"""Calibrated planning, emission binding and deterministic offline reconstruction."""
from dataclasses import replace
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from selkie.backends.tpu_pallas.emit import emit
from selkie.backends.tpu_pallas.serve_adapter import _dense_schedules
from selkie.backends.tpu_pallas.xprof_calibrate import fit_live_logo_cv, predict_us
from selkie.lower.tpu_plan import lower_tpu_execution_plan, lower_tpu_model, verify_tpu_execution_plan
from selkie.lower.tpu_schedule import (dma_dense_candidates, ranking_enabled, score_tpu_schedule,
                                       select_tpu_schedule, winning_schedule_index)
from selkie.models.llama import decoder_fixture
from selkie.target import TPU_HARDWARE_PROFILES


PROFILE = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
MODEL = decoder_fixture(width=1024, layers=1)
RATES = dict(dma_read_gbs={"2": 1081., "4": 1569.}, hbm_read_gbs=700., mxu_bf16_tflops=600.,
             mxu_int8_tops=1100., dispatch_us=7., step_overhead_us=200.)
WORK = dict(m=8, n=4096, k=4096)


def rows(rates=RATES):
    return [dict(group_id=str(i), family="dense", variant="dma"+s if s else "legacy",
                 dma_slots=int(s) if s else None,
                 dev_ms=(200+b/(1000*rate)+b/(1000*PROFILE.tpu.vmem_gbs))/1000,
                 flops=0, bytes_accessed=b)
            for i, b in enumerate((1e8, 2e8, 5e8, 1e9, 2e9))
            for s, rate in [(None, rates["hbm_read_gbs"]), *rates["dma_read_gbs"].items()]]


CALIBRATION = fit_live_logo_cv(rows(), physical=RATES)


def projection(calibration, choices=()):
    plan = lower_tpu_execution_plan(MODEL, PROFILE, choices, calibration=calibration)
    return next(launch for launch in plan.launches if launch.op_ids == ("l0.gate_proj",))


def test_calibration_changes_choice():
    report = fit_live_logo_cv(rows(), physical=RATES)
    assert report["ranking"] == "enabled"
    assert projection(report).dma_slots == 4
    slower = dict(RATES, dma_read_gbs={"2": 1081., "4": 900.})
    assert projection(fit_live_logo_cv(rows(slower), physical=slower)).dma_slots == 2
    assert projection(dict(CALIBRATION, ranking="prediction_only")).implementation_id == "legacy"
    assert projection(fit_live_logo_cv(rows()[::3], physical=RATES)).dma_slots is None
    assert projection(dict(CALIBRATION, uncertainty=1.)).implementation_id == "legacy"


def test_uncertainty_is_relative_to_incumbent():
    dma = dma_dense_candidates(PROFILE)[1]
    legacy = replace(dma, dma_slots=None, implementation_id="legacy")
    assert winning_schedule_index([dma, legacy], [20., 100.], 1.) == 1
    assert winning_schedule_index([dma, legacy], [90., 100.], .10) == 1
    assert winning_schedule_index([dma, legacy], [89., 100.], .10) == 0


def test_ranking_requires_complete_held_out_evidence():
    local = CALIBRATION["families"]["dense"]
    assert ranking_enabled(CALIBRATION, "dense")
    invalid = [dict(decision="enabled"), dict(CALIBRATION, families={}),
               dict(CALIBRATION, diagnostic_only=True), dict(CALIBRATION, folds={}),
               dict(CALIBRATION, provenance="diagnostic_only_synthetic_sync")]
    for key in ("decision", "ranking", "provenance", "competing_groups", "competing_group_ids"):
        invalid.append(dict(CALIBRATION, families={"dense": {k: v for k, v in local.items() if k != key}}))
        invalid.append({k: v for k, v in CALIBRATION.items() if k != key} if key in CALIBRATION else {})
    for count in (True, 3, 6):
        invalid.append(dict(CALIBRATION, families={"dense": dict(local, competing_groups=count)}))
    for change in (dict(legal_schedules=1), dict(held_out_family="gdn"), dict(held_out_group="1"),
                   dict(provenance="xprof"), dict(all_legal=False)):
        folds = dict(CALIBRATION["folds"])
        folds["0"] = dict(folds["0"], **change)
        invalid.append(dict(CALIBRATION, folds=folds))
    for c in invalid:
        assert not ranking_enabled(c, "dense")
        assert projection(c).implementation_id == "legacy"
    renamed = [dict(r, variant="renamed", dma_slots=None) for r in rows()[1::3]]
    assert not ranking_enabled(fit_live_logo_cv(rows()[::3]+renamed, physical=RATES), "dense")
    illegal = rows()
    illegal[2]["vmem_limit_bytes"] = 512 << 10
    assert not ranking_enabled(fit_live_logo_cv(illegal, physical=RATES), "dense")


def test_synthetic_sync_cannot_enter_logo():
    for extra in (dict(provenance="diagnostic_only_synthetic_sync"),
                  dict(provenance="diagnostic_only_synthetic_sync", diagnostic_only=False),
                  dict(static_attrs=dict(provenance="synthetic-sync")), dict(provenance="xprof")):
        records = rows()
        records[0].update(extra)
        with pytest.raises(ValueError, match="unprofiled"):
            fit_live_logo_cv(records, physical=RATES)


def test_dma4_vmem_rejection():
    limited = replace(PROFILE, tpu=replace(PROFILE.tpu, mosaic_limit_bytes=512 << 10))
    best = select_tpu_schedule(dma_dense_candidates(limited), profile=limited,
                               calibration=CALIBRATION, workload=WORK)
    assert best.dma_slots == 2
    small = decoder_fixture(width=1024, layers=1, max_verify_m=1)
    plan = lower_tpu_execution_plan(small, limited, calibration=CALIBRATION)
    assert {l.dma_slots for l in plan.launches if l.dma_slots} == {2}
    verify_tpu_execution_plan(plan, limited)


def test_dma_depth_independent_of_buffers():
    schedule = projection(CALIBRATION).schedule
    assert schedule.dma_slots == 4 and schedule.buffers in (1, 2)
    assert replace(schedule, buffers=1).dma_slots == 4
    with pytest.raises(ValueError):
        replace(schedule, buffers=4)
    for invalid in (3, True, 4.):
        with pytest.raises(ValueError):
            replace(schedule, dma_slots=invalid)


def test_explicit_schedule_wins():
    original = lower_tpu_model(MODEL, PROFILE)
    assert lower_tpu_model(MODEL, PROFILE, original.choices, calibration=CALIBRATION) == original
    assert projection(CALIBRATION, original.choices).implementation_id == "legacy"
    selected = lower_tpu_model(MODEL, PROFILE, calibration=CALIBRATION)
    assert projection(None, selected.choices).dma_slots == 4


def test_dense_work_nonzero():
    for c in (None, CALIBRATION):
        stages = lower_tpu_execution_plan(MODEL, PROFILE, calibration=c).stages
        dense = [s for s in stages if s.family == "dense"]
        assert dense and all(s.matrix_ops >= 2*s.logical_m*s.logical_n*s.logical_k > 0 for s in dense)
    small, large = dma_dense_candidates(PROFILE)[0], dma_dense_candidates(PROFILE)[-4]
    work = dict(WORK, m=256)
    assert score_tpu_schedule(large, profile=PROFILE, calibration=RATES, workload=work) < (
        score_tpu_schedule(small, profile=PROFILE, calibration=RATES, workload=work))


def test_launch_charged_once():
    schedule = projection(CALIBRATION).schedule
    def score(launch):
        c = dict(CALIBRATION, step_overhead_us=launch,
                 families={"dense": {"variant_work_factors": {"dma4": 2.}}})
        return score_tpu_schedule(schedule, profile=PROFILE, calibration=c, workload=WORK)
    assert score(205) - score(5) == pytest.approx(200.)
    report = fit_live_logo_cv(rows(), physical=RATES)
    assert predict_us(dict(rows()[0], flops=0, bytes_accessed=0), report) == pytest.approx(200.)


def test_logo_no_group_leakage():
    original = rows()
    anchor = dict(group_id="0", sustained_dram_bw_gbs=54., mxu_pct=.23, duty_cycle=.2)
    baseline = fit_live_logo_cv(original, physical=RATES)
    changed = [dict(r, dev_ms=10*r["dev_ms"]) if r["group_id"] == "0" else r for r in original]
    altered = fit_live_logo_cv(changed, physical=RATES, anchors=[anchor]*100)
    assert baseline["folds"]["0"] == altered["folds"]["0"]
    assert baseline["cv_us"][:3] == altered["cv_us"][:3]
    assert len(altered["anchors"]) == 2 and altered["dma_read_gbs"] == RATES["dma_read_gbs"]
    assert altered["folds"]["1"] != baseline["folds"]["1"]


def test_precision_and_physical_bounds():
    records = [dict(r, precision="int8", family="w8a8_dense", bytes_accessed=0,
                    flops=1.1e12, dev_ms=1.2) for r in rows()]
    report = fit_live_logo_cv(records, physical=RATES)
    assert predict_us(records[0], report) == pytest.approx(1200)
    assert report["families"]["w8a8_dense"]["regimes"]["4/int8"][
        "effective_mxu_tflops"] == pytest.approx(1100)
    with pytest.raises(ValueError, match="physical"):
        fit_live_logo_cv(records, physical=dict(RATES, dma_read_gbs={"2": 1081, "4": 1585}))
    with pytest.raises(ValueError, match="unprofiled"):
        fit_live_logo_cv([dict(records[0], tier="tier1_diagnostic")], physical=RATES)


def test_canonical_reconstruction():
    c = json.loads(json.dumps(CALIBRATION))
    plan = lower_tpu_execution_plan(MODEL, PROFILE, calibration=c)
    c["dma_read_gbs"]["4"] = 100.
    verify_tpu_execution_plan(plan, PROFILE)
    assert plan == lower_tpu_execution_plan(MODEL, PROFILE, plan.portable.choices)
    i, launch = next((i, l) for i, l in enumerate(plan.launches) if l.op_ids == ("l0.gate_proj",))
    assert callable(emit(launch))
    assert launch.dma_slots == 4 and launch.dense_shape == (8, 4096, 1024)
    with pytest.raises(ValueError):
        emit(launch, dma_slots=2)
    forged = replace(launch, schedule=replace(launch.schedule, dma_slots=2))
    with pytest.raises(ValueError):
        verify_tpu_execution_plan(replace(plan, launches=(*plan.launches[:i], forged, *plan.launches[i+1:])), PROFILE)


def test_cached_plan_without_jax():
    subprocess.run([sys.executable, "-B", "-c", """
import sys, json
class Block:
    def find_spec(self, name, *args):
        assert name.split('.')[0] not in ('jax', 'jaxlib', 'libtpu', 'torch', 'mlx'), name
sys.meta_path.insert(0, Block())
from selkie.backends.tpu_pallas import learn, runtime, serve_adapter, probe_driver, dma_dense
from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
from selkie.models.llama import decoder_fixture
from selkie.target import TPU_HARDWARE_PROFILES
p = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
plan = lower_tpu_execution_plan(decoder_fixture(width=1024), p, calibration=json.loads(sys.argv[1]))
assert any(l.dma_slots == 4 for l in plan.launches)
verify_tpu_execution_plan(plan, p)
""", json.dumps(CALIBRATION)], check=True)


def test_serve_adapter_calibration_hook():
    weights = {i: SimpleNamespace(ndim=len(shape), shape=shape)
               for i, shape in enumerate(((4096, 4096), (60, 256), (8192,), (8, 256, 256)))}
    schedules = _dense_schedules(weights, profile=PROFILE, calibration=CALIBRATION)
    assert list(schedules) == [(4096, 4096)] and schedules[4096, 4096].dma_slots == 4
    assert not _dense_schedules(weights, profile=PROFILE, calibration=None)
    for c in (dict(decision="enabled"), dict(CALIBRATION, uncertainty=1.)):
        assert not _dense_schedules(weights, profile=PROFILE, calibration=c)


def test_logo_prices_directional_traffic_vmem_and_overlap():
    rates = dict(RATES, hbm_write_gbs=1100., hbm_rw_gbs=1300., dma_overlap_eff=.6)
    records = []
    candidates = dma_dense_candidates(PROFILE)[:2]
    for i, n in enumerate((2048, 4096, 8192, 16384)):
        work = dict(m=8, n=n, k=4096)
        for s in candidates:
            price = score_tpu_schedule(s, profile=PROFILE, calibration=rates, workload=work)
            records.append(dict(work, family="dense", group_id=str(i), variant=f"dma{s.dma_slots}",
                                dma_slots=s.dma_slots, bytes_accessed=n*4096*2, flops=16*n*4096,
                                dev_ms=price/1000))
    report = fit_live_logo_cv(records, physical=rates)
    for i, r in enumerate(records):
        fold = report["folds"][r["group_id"]]
        score = score_tpu_schedule(candidates[i%2], profile=PROFILE, calibration=fold, workload=r)
        assert report["cv_us"][i] == pytest.approx(score)
        assert report["cv_us"][i] == pytest.approx(r["dev_ms"]*1000)
    directional = dict(rows()[0], read_bytes=1e8, write_bytes=2e8, bytes_accessed=3e8,
                       flops=1e10, tiles=4, dma_slots=4, variant="dma4")
    price = predict_us(directional, report)
    assert price == pytest.approx(score_tpu_schedule(candidates[1], profile=PROFILE,
                                  calibration=report, workload=directional))
    assert price != pytest.approx(predict_us(dict(directional, buffers=1), report))


def test_illegal_legacy_tile_rejected_by_legality_and_logo():
    from dataclasses import replace
    from selkie.lower.tpu_schedule import legal_tpu_schedule, ranking_enabled

    dma4 = dma_dense_candidates(PROFILE)[1]
    bogus_legacy = replace(dma4, tile_m=65536, dma_slots=None, implementation_id="legacy")
    assert not legal_tpu_schedule(bogus_legacy, profile=PROFILE, workload=dict(m=8, n=4096, k=4096))
    records = []
    for i, n in enumerate((2048, 4096, 8192, 16384)):
        work = dict(m=8, n=n, k=4096)
        records.append(dict(work, family="dense", group_id=str(i), variant="legacy",
                            implementation_id="legacy", tile_m=65536, tile_n=256, tile_k=256,
                            bytes_accessed=n*4096*2, flops=16*n*4096, dev_ms=2.0))
        records.append(dict(work, family="dense", group_id=str(i), variant="dma4",
                            implementation_id="dma_dense", dma_slots=4,
                            tile_m=dma4.tile_m, tile_n=dma4.tile_n, tile_k=dma4.tile_k,
                            bytes_accessed=n*4096*2, flops=16*n*4096, dev_ms=1.0))
    report = fit_live_logo_cv(records, physical=RATES)
    assert not ranking_enabled(report, "dense")

