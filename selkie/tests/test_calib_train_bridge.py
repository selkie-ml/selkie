"""Offline receipt checks and synthetic counter-to-training replay on CPU."""
from copy import copy
from dataclasses import fields, replace
import json
import math

import pytest

from selkie.models import training_moe
from selkie import (
    ShardingPlan, TrainingConfig, auto_tune_training, cli, default_interconnect,
    resolve_profile, simulate_training,
)
from selkie.backends.cuda_cute.counter_capture import parse_cupti_records, parse_ncu_json
from selkie.backends.tpu_pallas.counter_capture import parse_xprof_trace
from selkie.counters import KernelCounterRecord, ResidualCalibrator, validate_counter_records
from selkie.hw_knowledge import hw_from_tpu_stage1_receipt
from selkie.lower.tpu_schedule import load_tpu_v1
from selkie.sim import MultiStreamSpec
from selkie.target import CalibrationCoeffs, REFERENCE_TARGET_PROFILES, TPU_HARDWARE_PROFILES
from selkie.train_sim import (TRAINING_FAMILY_ALIASES, TRAINING_OP_FAMILIES,
                              canonical_training_family, comm_transfer_ms,
                              training_comm_components_ms)


V6, M5 = "tpu_v6e_1", "m5_ultra_80c"
TARGETS = (V6, "a100_sm80", "l4_sm89", M5)
# Synthetic MoE (batch=4, seq=512, K=2) with local gate/up replay and retained LSEs.
PRE_CHANGE_STEP_MS = {
    "tpu_v6e_1": 10.922995673977095,
    "a100_sm80": 5.996858107387379,
    "l4_sm89": 18.69256493737211,
    "m5_ultra_80c": 11.921253227774926,
}
CFG = TrainingConfig(batch_size=4, seq_len=512)
FAMILIES = ("dense_gemm", "moe_gemm", "attention", "vector_norm_act", "ce_loss",
            "opt_pe6_adam", "comm_exposed", "sync_launch")
ALIASES = dict(dense="dense_gemm", moe="moe_gemm", attn="attention", norm="vector_norm_act",
               opt="opt_pe6_adam", allreduce="comm_exposed")


def test_legacy_stage1_rates_reconstruct_reference_exactly():
    mem = dict(hbm_read_gbs=682.46, vmem_4mib_gbs=3025.51)
    mxu = dict(mxu_bf16_tflops=117.52, mxu_s8_tops=209.93)
    expected = REFERENCE_TARGET_PROFILES["tpu_v5e_1"].hw
    read = hw_from_tpu_stage1_receipt
    assert read(dict(verdict="✓", **mem, **mxu)) == expected
    assert read(dict(verdict="✓", **mem), dict(verdict="✓", **mxu)) == expected
    assert read(dict(verdict="✓", arm2_ceilings=mem | mxu)) == expected
    assert read(dict(verdict="✓", arm2_ceilings=mem), dict(verdict="✓", arm2_ceilings=mxu)) == expected


# Distinct fixture rates make substitutions, projections and swapped fields visible.
HBM = dict(hbm_read_gbs=1400., hbm_write_gbs=1031., hbm_rw_gbs=1223.,
           dispatch_overhead_us=5.2, dispatch_intercept_us=.9)
VMEM = dict(vmem_bw_gbs=5111.)
MXU = dict(mxu_bf16_tflops=173., mxu_i8_tops=322., pallas_bf16_tflops=181., pallas_i8_tops=340.)
DMA = dict(dma_overlap_eff=1.25)
RATES = HBM | VMEM | MXU | DMA
LIVE = dict(verdict="✓", synthetic=False, mode="live", failure_reasons=[],
            target=dict(platform="tpu", num_devices=1, arch="v6e"))


def test_probe_ceilings_groups_and_split_reports_agree():
    read = hw_from_tpu_stage1_receipt
    mem = dict(hbm=HBM, vmem=VMEM, dma_overlap=dict(**DMA, parity=dict(passed=True)))
    mxu = dict(mxu=MXU, pallas=dict(passed=True, cases={"dot": dict(gate5="pass", mlir="pass")}))
    # The driver writes the intercept and Pallas rates in their respective groups.
    ceilings = {k: v for k, v in RATES.items() if k != "dispatch_intercept_us" and not k.startswith("pallas_")}
    hw = read(LIVE | mem | mxu | dict(ceilings=ceilings))
    assert hw == read(LIVE | dict(ceilings=RATES)) == read(LIVE | mem | mxu)
    assert hw == read(LIVE | mem, LIVE | mxu)
    assert hw == read(LIVE | dict(ceilings=HBM | VMEM | DMA), LIVE | dict(ceilings=MXU))
    hbm, vmem = hw.memory.main_level(), hw.memory.scratchpad()
    assert (hbm.read_gbs, hbm.write_gbs, hbm.rw_gbs) == (1400., 1031., 1223.)
    assert vmem.read_gbs == vmem.write_gbs == vmem.rw_gbs == 5111.
    assert vmem.dma_overlap_eff == 1.
    assert (hw.sync.issue_us, hw.sync.serial_drain_us) == (5.2, .9)
    atoms = {a.a_dtype: a for a in hw.atoms if a.a_dtype == a.b_dtype}
    assert (atoms["bf16"].resident_tops, atoms["bf16"].sustained_tops) == (181., 173.)
    assert (atoms["s8"].resident_tops, atoms["s8"].sustained_tops) == (340., 322.)


@pytest.mark.parametrize("geometry", [dict(arch="v6e"), dict(mxu_dim=256),
                                      dict(nominal_vmem_mib=64), dict(vmem_bytes=64 << 20)])
def test_v6e_geometry_and_dispatch_defaults(geometry):
    rates = dict(RATES, dma_overlap_eff=0.)
    del rates["dispatch_intercept_us"]
    report = dict(verdict="✓", target=geometry, ceilings=rates)
    hw = hw_from_tpu_stage1_receipt(report)
    assert hw.atoms[0].atom_k == 256
    assert hw.memory.main_level().full_hit_bytes == 32 << 30
    assert hw.memory.scratchpad().full_hit_bytes == 64 << 20
    assert hw.memory.scratchpad().alloc_cap_bytes == 16 << 20
    assert hw.memory.scratchpad().dma_overlap_eff == 0.
    assert hw.memory.host_level() is None
    fp32 = next(a for a in hw.atoms if a.tag == "fp32")
    assert fp32.sustained_tops == pytest.approx(rates["vmem_bw_gbs"] / 4000.)
    assert hw.sync.serial_drain_us == hw.sync.issue_us == 5.2
    rates["dispatch_intercept_us"] = 0.
    assert hw_from_tpu_stage1_receipt(report).sync.serial_drain_us == .001


def test_canonical_device_kind_geometry_host_omission_and_driver_identity():
    # Driver-valid v6e receipt without explicit mxu_dim resolves v6e geometry and omits host links.
    target = dict(device_kind="TPU v6e", platform="tpu", num_devices=1,
                  jax_version="0.12.1", jaxlib_version="0.12.1", TPU_ACCELERATOR_TYPE="v6e-1")
    hw = hw_from_tpu_stage1_receipt(dict(verdict="✓", synthetic=False, target=target, ceilings=RATES))
    assert hw.atoms[0].atom_k == 256
    assert hw.memory.main_level().full_hit_bytes == 32 << 30
    assert hw.memory.scratchpad().full_hit_bytes == 64 << 20
    assert hw.memory.host_level() is None
    # Contradictory explicit vmem_bytes or mxu_dim against device_kind is rejected.
    with pytest.raises(ValueError, match="vmem_bytes"):
        hw_from_tpu_stage1_receipt(dict(verdict="✓", target=target, ceilings=RATES), vmem_bytes=32 << 20)
    with pytest.raises(ValueError, match="mxu_dim"):
        hw_from_tpu_stage1_receipt(dict(verdict="✓", target=target | {"mxu_dim": 128}, ceilings=RATES))
    # Split receipts must reconcile overlapping driver/SDK identity fields.
    mem = dict(verdict="✓", target=target, ceilings=HBM | VMEM | DMA)
    mxu_ok = dict(verdict="✓", target=target, ceilings=MXU)
    assert hw_from_tpu_stage1_receipt(mem, mxu_ok) == hw
    for key, bad_val in (("jaxlib_version", "0.12.2"), ("TPU_ACCELERATOR_TYPE", "v6e-4")):
        with pytest.raises(ValueError, match=key):
            hw_from_tpu_stage1_receipt(mem, dict(verdict="✓", target=target | {key: bad_val}, ceilings=MXU))
    # Opaque labels with incidental "v5 " or arbitrary non-string *_version fields do not corrupt numeric geometry.
    opaque_target = dict(device_kind="opaque v5 lab unit", platform="tpu", num_devices=1,
                         mxu_dim=256, schema_version=2)
    hw_opaque = hw_from_tpu_stage1_receipt(dict(verdict="✓", target=opaque_target, ceilings=RATES))
    assert hw_opaque.atoms[0].atom_k == 256


@pytest.mark.parametrize("arch,maximum", [("v5e", 16), ("v6e", 48)])
def test_default_and_reference_vmem_limits(arch, maximum):
    sku = f"tpu_{arch}_1"
    table = load_tpu_v1(arch)
    assert TPU_HARDWARE_PROFILES[sku].tpu.mosaic_limit_bytes == table.default_vmem_limit_bytes == 16 << 20
    assert REFERENCE_TARGET_PROFILES[sku].tpu.mosaic_limit_bytes == table.max_vmem_limit_bytes == maximum << 20


@pytest.mark.parametrize("patch", [
    dict(verdict="✗"), dict(verdict="pass"), dict(synthetic=True), dict(mode="synthetic"), dict(mode="mock"),
    dict(failure_reasons=["bad"]), dict(errors=["bad"]), dict(failures=["bad"]), dict(error="bad"),
    dict(target=dict(num_devices=2)), dict(num_devices=2), dict(static_profile_ref=dict(synthetic=True)),
    dict(hbm=dict(errors=["bad"])), dict(vmem=dict(mode="mock")), dict(mxu=dict(verdict="✗")),
    dict(ceilings=dict(RATES, failure_reasons=["bad"])), dict(pallas=dict(passed=False)),
    dict(pallas=dict(cases={"dot": dict(gate5="fail", mlir="pass")})),
    dict(pallas=dict(cases={"dot": dict(gate5="pass", mlir="fail")})),
    *[{key: dict(parity=dict(passed=False))} for key in ("dma_overlap", "ragged_moe", "gated_deltanet")],
    *[{key: []} for key in ("target", "static_profile_ref", "arm2_ceilings", "ceilings", "hbm", "vmem",
                            "mxu", "dma_overlap", "pallas", "ragged_moe", "gated_deltanet")],
    dict(pallas=dict(cases=[])), dict(pallas=dict(cases={"dot": []})), dict(dma_overlap=dict(parity=[])),
    dict(hbm=dict(hbm_write_gbs=1032.)), dict(dma_overlap=dict(dma_overlap_eff=1.1)),
    dict(vmem=dict(vmem_4mib_gbs=5000.)), dict(mxu=dict(mxu_s8_tops=300.)),
])
def test_invalid_receipt_cannot_hide_behind_valid_ceilings(patch):
    good = LIVE | dict(ceilings=RATES)
    with pytest.raises(ValueError):
        hw_from_tpu_stage1_receipt(good | patch)
    with pytest.raises(ValueError):
        hw_from_tpu_stage1_receipt(good, good | patch)


def test_invalid_top_level_receipt():
    with pytest.raises(ValueError):
        hw_from_tpu_stage1_receipt([])


@pytest.mark.parametrize("field", [*RATES, "alu_tops"])
def test_receipt_rejects_invalid_rates(field):
    invalid = [-1., math.nan, math.inf, True]
    if field not in {"dispatch_intercept_us", "dma_overlap_eff"}:
        invalid.append(0.)
    for value in invalid:
        rates = dict(RATES)
        options = {} if field != "alu_tops" else dict(alu_tops=value)
        if not options:
            rates[field] = value
        with pytest.raises(ValueError):
            hw_from_tpu_stage1_receipt(LIVE | dict(ceilings=rates), **options)


@pytest.fixture(scope="module")
def spec():
    return training_moe()


def _accounting(base, report):
    assert report.step_ms == sum(ms for _, ms in report.breakdown_ms)
    assert report.step_ms == report.fwd_ms + report.bwd_ms + report.remat_ms + report.opt_ms + report.comm_exposed_ms
    assert 0 <= report.comm_exposed_ms <= report.comm_total_ms
    assert 0 <= report.comm_overlap_pct <= 100
    assert report.sharding_plan.comm_exposed_ms == dict(report.breakdown_ms)["comm_exposed"] == report.comm_exposed_ms
    for field in fields(report):
        if field.name.endswith(("_flops", "_bytes")) or field.name == "fits_mem":
            assert getattr(report, field.name) == getattr(base, field.name)
    assert report.tok_per_s == pytest.approx(report.batch_size * report.seq_len * 1000 / report.step_ms)


@pytest.mark.parametrize("sku", TARGETS)
@pytest.mark.parametrize("chips", [1, 2])
def test_unit_and_mixed_training_coefficients(spec, sku, chips):
    profile = resolve_profile(sku)
    layout = dict(sharding=ShardingPlan(dp=chips), interconnect=default_interconnect(profile, chips))
    base = simulate_training(spec, profile, CFG, **layout)
    if chips == 1:
        assert base.step_ms == PRE_CHANGE_STEP_MS[sku]
    unit = CalibrationCoeffs(profile.key)
    assert base == simulate_training(spec, profile, CFG, coeffs=None, **layout)
    assert base == simulate_training(spec, profile, CFG, coeffs=unit, **layout)
    assert tuple(k for k, _ in base.breakdown_ms) == TRAINING_OP_FAMILIES == FAMILIES
    betas = dict(zip(FAMILIES, (.5, 1.35, .8, 1.1, 1.2, .9, 1.15, .75), strict=True))
    coeffs = replace(unit, family_beta=tuple(betas.items()))
    report = simulate_training(spec, profile, CFG, coeffs=coeffs, **layout)
    _accounting(base, report)
    for family, ms in base.breakdown_ms:
        if family != "comm_exposed" or chips == 1:
            assert dict(report.breakdown_ms)[family] == pytest.approx(ms * betas[family])
    if chips > 1:
        assert comm_transfer_ms(report) == pytest.approx(comm_transfer_ms(base) * betas["comm_exposed"])
    assert report.step_ms != base.step_ms
    assert base == simulate_training(spec, profile, CFG, **layout)


def test_communication_calibration_respects_physical_overlap_and_pipeline_idle(spec):
    profile = resolve_profile(V6)
    # 1. Slow FSDP link with beta=1.35 cannot hide more time than available fwd+bwd compute.
    slow_link = replace(default_interconnect(profile, 2), intra_bw_gbs=10., overlap_eff=1.)
    fsdp = ShardingPlan(fsdp=2, zero_stage=3)
    base_fsdp = simulate_training(spec, profile, CFG, sharding=fsdp, interconnect=slow_link)
    scaled_fsdp = simulate_training(spec, profile, CFG, sharding=fsdp, interconnect=slow_link,
                                    coeffs=CalibrationCoeffs(profile.key, family_beta=(("comm_exposed", 1.35),)))
    _accounting(base_fsdp, scaled_fsdp)
    hidden = scaled_fsdp.comm_total_ms - scaled_fsdp.comm_exposed_ms
    assert hidden <= scaled_fsdp.fwd_ms + scaled_fsdp.bwd_ms + scaled_fsdp.remat_ms + 1e-12
    assert comm_transfer_ms(scaled_fsdp) == pytest.approx(1.35 * comm_transfer_ms(base_fsdp))
    # 2. Pipeline parallelism with beta=0.5 cannot shrink total comm below mandatory pipeline idle.
    pp_cfg = replace(CFG, micro_batches=2)
    pp_plan = ShardingPlan(pp=2)
    pp_link = default_interconnect(profile, 2)
    base_pp = simulate_training(spec, profile, pp_cfg, sharding=pp_plan, interconnect=pp_link)
    scaled_pp = simulate_training(spec, profile, pp_cfg, sharding=pp_plan, interconnect=pp_link,
                                  coeffs=CalibrationCoeffs(profile.key, family_beta=(("comm_exposed", .5),)))
    _accounting(base_pp, scaled_pp)
    bubble = scaled_pp.sharding_plan.pp_bubble_frac
    mandatory_idle = (scaled_pp.fwd_ms + scaled_pp.bwd_ms + scaled_pp.remat_ms) * bubble / (1. - bubble)
    assert scaled_pp.comm_total_ms >= mandatory_idle - 1e-12
    assert comm_transfer_ms(scaled_pp) == pytest.approx(.5 * comm_transfer_ms(base_pp))


def test_reentrant_none_coeffs_is_isolated_from_outer_tuning(spec):
    profile = resolve_profile(V6)
    base = simulate_training(spec, profile, CFG)
    coeffs = CalibrationCoeffs(profile.key, family_beta=(("dense_gemm", 1.3), ("moe_gemm", 1.3)))
    nested_results = []

    def policies():
        nested_results.append(simulate_training(spec, profile, CFG))
        nested_results.append(simulate_training(spec, profile, CFG, coeffs=None))
        yield "none"

    tuned = auto_tune_training(spec, profile, CFG, chips=1, remat_policies=policies(),
                               allow_offload=False, coeffs=coeffs)
    assert tuned and tuned[0].step_ms > base.step_ms
    assert nested_results == [base, base]


@pytest.mark.parametrize("family", FAMILIES)
def test_each_training_family_and_its_alias_scale_time(spec, family):
    profile = resolve_profile(V6)
    layout = dict(sharding=ShardingPlan(dp=2), interconnect=default_interconnect(profile, 2))
    base = simulate_training(spec, profile, CFG, **layout)
    assert canonical_training_family(family) == family
    coeffs = CalibrationCoeffs(profile.key, family_beta=((family, 1.2),))
    report = simulate_training(spec, profile, CFG, coeffs=coeffs, **layout)
    _accounting(base, report)
    assert dict(report.breakdown_ms)[family] == pytest.approx(1.2 * dict(base.breakdown_ms)[family])
    assert report.step_ms > base.step_ms
    for alias, canonical in ALIASES.items():
        if canonical == family:
            assert canonical_training_family(alias) == TRAINING_FAMILY_ALIASES[alias] == family
            aliased = replace(coeffs, family_beta=((alias, 1.2),))
            assert report == simulate_training(spec, profile, CFG, coeffs=aliased, **layout)


def test_training_family_normalization():
    assert canonical_training_family(" DENSE ") == "dense_gemm"
    assert canonical_training_family(" MoE_GEMM ") == "moe_gemm"
    assert canonical_training_family("CustomKernel") == "CustomKernel"


@pytest.mark.parametrize("run", [simulate_training, auto_tune_training])
def test_invalid_training_coefficients(spec, run):
    key = resolve_profile(V6).key
    with pytest.raises(TypeError):
        run(spec, V6, CFG, coeffs={})
    with pytest.raises(ValueError):
        run(spec, V6, CFG, coeffs=CalibrationCoeffs(replace(key, device_uuid="other")))
    with pytest.raises(ValueError):
        run(spec, V6, CFG, coeffs=CalibrationCoeffs(key, family_beta=(("dense", .9), ("dense_gemm", 1.2))))


def test_auto_tuning_calibrates_candidates_and_restores_defaults(spec):
    profile = resolve_profile(V6)
    options = dict(chips=2, remat_policies=("selective_moe",), allow_offload=False, top_k=2)
    base = auto_tune_training(spec, profile, CFG, **options)
    coeffs = CalibrationCoeffs(profile.key, family_beta=(("moe", 1.3), ("opt", 1.25)))
    tuned = auto_tune_training(spec, profile, CFG, coeffs=coeffs, **options)
    assert tuned and tuned[0].step_ms > base[0].step_ms
    for report in tuned:
        cfg = replace(CFG, micro_batches=report.micro_batches)
        plan = dict(remat=report.remat_plan, sharding=report.sharding_plan)
        assert report == simulate_training(spec, profile, cfg, coeffs=coeffs, **plan)
        _accounting(simulate_training(spec, profile, cfg, **plan), report)
    assert auto_tune_training(spec, profile, CFG, **options) == base


def _observations(report):
    """Synthetic totals in microseconds with a known timing bias in each family."""
    return {family: 1200 * ms for family, ms in report.breakdown_ms if ms > 0}


def _xprof(observations):
    return json.dumps({"op_profile": {"ops": [
        dict(name=f"step/{family}", kernel_family=family, self_time_us=us, occurrences=2)
        for family, us in observations.items()
    ]}})


@pytest.mark.parametrize("sku,source", [
    (V6, "xprof"), (M5, "apple"),
    *[(sku, source) for sku in ("a100_sm80", "l4_sm89") for source in ("cupti", "ncu")],
])
def test_parse_validate_fit_and_replay_training(spec, sku, source):
    profile = resolve_profile(sku)
    base = simulate_training(spec, profile, CFG)
    obs = _observations(base)
    if source == "xprof":
        records = parse_xprof_trace(_xprof(obs))
    elif source == "cupti":
        payload = json.dumps({"activities": [
            dict(kernel_name=k, start_ns=0, end_ns=round(t * 1000)) for k, t in obs.items()
        ]})
        records = parse_cupti_records(payload, hw_or_profile=profile)
    elif source == "ncu":
        payload = json.dumps({"kernels": [dict(name=k, duration_us=t) for k, t in obs.items()]})
        unproven = parse_ncu_json(payload, hw_or_profile=profile)
        assert all(r.capture_mode == "hot_isolated_invalid" and r.perturbation_pct is None
                   and not r.per_iter_flush and not r.flush_bytes for r in unproven)
        accepted, rejected = validate_counter_records(unproven, profile)
        assert not accepted and len(rejected) == len(obs)
        records = parse_ncu_json(payload, hw_or_profile=profile, cache_control_all=True,
                                 perturbation_pct=.5)
        assert all(r.capture_mode == "cold_flushed_micro" and r.perturbation_pct == .5
                   and r.per_iter_flush and r.flush_bytes == 2 * profile.cache_bytes for r in records)
    else:
        records = [KernelCounterRecord(k, k, "in_situ_whole_graph", t, vendor="apple") for k, t in obs.items()]
    accepted, rejected = validate_counter_records(records, profile)
    assert len(accepted) == len(obs) and not rejected
    cal = ResidualCalibrator(profile)
    report = cal.attribute_training(records, spec, CFG)
    assert report.total_pred_us == pytest.approx(base.step_ms * 1000)
    assert {r.classification for r in report.residuals} == {"calibratable_rate"}
    update = cal.fit_training_overlay(accepted, spec, CFG)
    assert update.accepted and update.after_mape_pct < update.before_mape_pct
    assert set(update.family_scales) == set(obs)
    assert all(1 < scale <= 1.30 for scale in update.family_scales.values())
    replay = simulate_training(spec, profile, CFG, coeffs=update.updated_coeffs)
    _accounting(base, replay)
    observed_ms = sum(r.gpu_us for r in records) / 1000
    assert abs(replay.step_ms - observed_ms) < abs(base.step_ms - observed_ms)
    fitted = ResidualCalibrator(profile, update.updated_coeffs).attribute_training(records, spec, CFG)
    assert fitted.per_family_mape_pct == pytest.approx(update.after_mape_pct)
    assert fitted.total_pred_us == pytest.approx(1000 * replay.step_ms)


def test_training_predictions_honor_replay_layout_and_coefficients(spec):
    profile = resolve_profile(V6)
    layout = dict(sharding=ShardingPlan(dp=2), interconnect=default_interconnect(profile, 2))
    # Attention has a replayable save even when the router pins the MoE input.
    cfg = replace(CFG, remat_policy="selective_attn")
    coeffs = CalibrationCoeffs(profile.key, family_beta=(("allreduce", 1.3), ("moe", .8)))
    replay = simulate_training(spec, profile, cfg, coeffs=coeffs, **layout)
    assert replay.remat_ms > 0 and replay.comm_exposed_ms > 0
    cal = ResidualCalibrator(profile)
    pred = cal.predict_training_physics(spec, CFG, remat=replay.remat_plan, coeffs=coeffs, **layout)
    assert {k: v.pred_us for k, v in pred.items()} == {k: 1000 * ms for k, ms in replay.breakdown_ms}


def test_training_validation_exclusions_and_alias_upgrade(spec):
    profile = resolve_profile(V6)
    base = CalibrationCoeffs(profile.key, family_beta=(("attn", .85), ("custom", 1.1)))
    cal = ResidualCalibrator(profile, base)
    pred = cal.predict_training_physics(spec, CFG)

    def record(alias):
        us = pred[ALIASES[alias]].pred_us * 1.2
        return KernelCounterRecord(alias, alias, "in_situ_whole_graph", us)

    records = [record("attn"), record("dense"), replace(record("dense"), capture_mode="hot_isolated_invalid"),
               replace(record("moe"), stack_spill_gbs=100)]
    report = cal.attribute_training(records, spec, CFG)
    assert report.mirage_rejected_count == report.pathology_count == 1
    accepted, rejected = validate_counter_records(records, profile)
    assert len(rejected) == 1 and rejected[0][0] == records[2]
    with pytest.raises(TypeError):
        cal.fit_training_overlay([records[0]], spec, CFG)
    with pytest.raises(PermissionError):
        cal.fit_training_overlay([copy(accepted[0])], spec, CFG)
    update = cal.fit_training_overlay(accepted, spec, CFG,
                                      excluded_families={r.kernel_family for r, _ in rejected})
    assert update.accepted and set(update.family_scales) == {"attention"}
    assert update.excluded_mirage_ops == ("dense",)
    assert update.excluded_pathology_ops == ("moe",)
    betas = dict(update.updated_coeffs.family_beta)
    assert betas == pytest.approx({"attention": .85 * update.family_scales["attention"], "custom": 1.1})
    assert cal.base_coeffs == base
    replay = simulate_training(spec, profile, CFG, coeffs=update.updated_coeffs)
    assert dict(replay.breakdown_ms)["attention"] * 1000 > pred["attention"].pred_us


@pytest.mark.parametrize("chips", [1, 2])
def test_training_cli_profile_to_simulation(tmp_path, capsys, spec, chips):
    profile = resolve_profile(V6)
    link = default_interconnect(profile, chips)
    cfg = replace(CFG, micro_batches=2) if chips == 2 else CFG
    base = simulate_training(spec, profile, cfg, interconnect=link)
    trace = tmp_path / "trace.json"
    trace.write_text(_xprof(_observations(base)), encoding="utf-8")
    args = ["--target", V6, "--batch-size", "4", "--seq-len", "512", "--json"]
    if chips > 1:
        args.extend(["--chips", str(chips), "--micro-batches", "2"])
    assert cli.main(["profile", str(trace), "--model", "training_moe",
                     "--training", "--calibrate", *args]) == 0
    output = capsys.readouterr().out
    data = json.loads(output)
    assert data["report"]["total_pred_us"] == pytest.approx(1000 * base.step_ms)
    assert data["calibration"]["accepted"]
    raw = data["calibration"]["updated_coeffs"]
    coeffs = CalibrationCoeffs.from_dict(raw)
    expected = simulate_training(spec, profile, cfg, interconnect=link, coeffs=coeffs)
    assert expected.step_ms > base.step_ms
    path = tmp_path / "calibration.json"
    command = ["train-sim", "training_moe", "--coeffs", str(path), *args]
    for payload in (output, json.dumps(raw)):
        path.write_text(payload, encoding="utf-8")
        assert cli.main(command) == 0
        assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(expected.to_dict()))
    policy = "selective_moe"
    best = auto_tune_training(spec, profile, replace(cfg, remat_policy=policy), interconnect=link,
                              remat_policies=(policy,), coeffs=coeffs)[0]
    assert cli.main([*command, "--auto-tune", "--remat", policy]) == 0
    assert json.loads(capsys.readouterr().out)["best"] == json.loads(json.dumps(best.to_dict()))


def test_profile_cli_training_arguments_and_legacy_inference(tmp_path, capsys):
    trace = tmp_path / "records.json"
    record = KernelCounterRecord("attn", "attn", "in_situ_whole_graph", 5300)
    trace.write_text(json.dumps([record.to_dict()]), encoding="utf-8")
    args = ["profile", str(trace), "--target", M5, "--json"]
    assert cli.main([*args, "--training"]) == 1
    assert "--model" in json.loads(capsys.readouterr().out)["error"]
    assert cli.main([*args, "--training", "--model", "training_moe", "--chips", "0"]) == 1
    assert "--chips" in json.loads(capsys.readouterr().out)["error"]
    assert cli.main([*args, "--multistream", "--m", "16", "--ctx", "2048", "--calibrate"]) == 0
    data = json.loads(capsys.readouterr().out)
    cal = ResidualCalibrator(resolve_profile(M5), runtime="m4_direct")
    assert data["report"] == cal.attribute([record], MultiStreamSpec(16, ctx=2048, max_ctx=2048)).to_dict()
    assert data["calibration"]["accepted"] and set(data["calibration"]["family_scales"]) == {"attn"}


def test_training_op_name_does_not_override_family_and_whole_graph_excluded(spec):
    profile = resolve_profile(V6)
    cal = ResidualCalibrator(profile)
    pred = cal.predict_training_physics(spec, CFG)
    # op_name collides with "attention", but kernel_family is "dense" -> must match dense_gemm.
    tricky = KernelCounterRecord("attention", "dense", "in_situ_whole_graph", pred["dense_gemm"].pred_us * 1.15)
    report = cal.attribute_training([tricky], spec, CFG)
    row, = report.residuals
    assert row.kernel_family == "dense_gemm" and row.pred_us == pytest.approx(pred["dense_gemm"].pred_us)
    accepted, _ = validate_counter_records([tricky], profile)
    update = cal.fit_training_overlay(accepted, spec, CFG)
    assert update.accepted and set(update.family_scales) == {"dense_gemm"}
    assert 1. < update.family_scales["dense_gemm"] < 1.16
    # Whole-graph capture named "adam" must NOT calibrate opt_pe6_adam.
    whole = KernelCounterRecord("adam", "adam", "in_situ_whole_graph", pred["opt_pe6_adam"].pred_us * 1.2,
                                granularity="whole_graph")
    wg_rep = cal.attribute_training([whole], spec, CFG)
    assert wg_rep.residuals[0].classification == "unmatched"
    wg_acc, _ = validate_counter_records([whole], profile)
    wg_upd = cal.fit_training_overlay(wg_acc, spec, CFG)
    assert not wg_upd.accepted and wg_upd.family_scales == {}


def test_calibration_pins_sharding_and_distinguishes_raw_collective_duration(spec):
    # 1. Two-chip batch=2 seq=128 with 25% cheaper MoE stays pinned to baseline sharding during replay.
    v6 = resolve_profile(V6)
    cfg = TrainingConfig(batch_size=2, seq_len=128)
    link2 = default_interconnect(v6, 2)
    base = simulate_training(spec, v6, cfg, interconnect=link2)
    obs = {k: 1000. * ms * (.75 if k == "moe_gemm" else 1.) for k, ms in base.breakdown_ms if ms > 0}
    recs = [KernelCounterRecord(f"op/{k}", k, "in_situ_whole_graph", us) for k, us in obs.items()]
    acc, _ = validate_counter_records(recs, v6)
    upd = ResidualCalibrator(v6).fit_training_overlay(acc, spec, cfg, interconnect=link2)
    assert upd.accepted and upd.after_mape_pct < upd.before_mape_pct

    # 2. Accurate raw CUPTI allreduce duration (== allreduce component, NOT FSDP gather) produces 0% error.
    a100 = resolve_profile("a100_sm80")
    a100_link = default_interconnect(a100, 2)
    cal = ResidualCalibrator(a100)
    for plan in (ShardingPlan(dp=2), ShardingPlan(fsdp=2, zero_stage=1)):
        a100_base = simulate_training(spec, a100, CFG, sharding=plan, interconnect=a100_link)
        comps = training_comm_components_ms(spec, a100, CFG, sharding=plan, interconnect=a100_link)
        ar_us = 1000. * comps["allreduce"]
        assert ar_us > 0
        if plan.fsdp == 2:
            assert comps["allgather"] > 0 and comps["transfer"] > comps["allreduce"]
        accurate = KernelCounterRecord("ncclAllReduce", "allreduce", "in_situ_whole_graph", ar_us, vendor="nvidia")
        acc_rep = cal.attribute_training([accurate], spec, CFG, sharding=plan, interconnect=a100_link)
        assert acc_rep.residuals[0].classification == "clean_fit"
        assert abs(acc_rep.residuals[0].rel_err) < 1e-9
        # Original record family ("allreduce") is preserved across report round-trips!
        assert acc_rep.records[0].kernel_family == "allreduce"
        acc_valid, _ = validate_counter_records(acc_rep.records, a100)
        assert not cal.fit_training_overlay(acc_valid, spec, CFG, sharding=plan, interconnect=a100_link).accepted
        # Slower raw allreduce (+20%) fits cleanly and scales transfer time.
        slow = replace(accurate, gpu_us=ar_us * 1.2)
        slow_valid, _ = validate_counter_records([slow], a100)
        slow_upd = cal.fit_training_overlay(slow_valid, spec, CFG, sharding=plan, interconnect=a100_link)
        assert slow_upd.accepted and 1.10 < slow_upd.family_scales["comm_exposed"] <= 1.25
    # Mixing raw collective and exposed stall measurements is rejected.
    dp2 = ShardingPlan(dp=2)
    dp_base = simulate_training(spec, a100, CFG, sharding=dp2, interconnect=a100_link)
    ar_rec = KernelCounterRecord("ncclAllReduce", "allreduce", "in_situ_whole_graph",
                                 1000. * training_comm_components_ms(spec, a100, CFG, sharding=dp2,
                                                                     interconnect=a100_link)["allreduce"],
                                 vendor="nvidia")
    exposed_rec = KernelCounterRecord("stall", "comm_exposed", "in_situ_whole_graph",
                                      1000. * dp_base.comm_exposed_ms)
    with pytest.raises(ValueError, match="cannot mix"):
        cal.attribute_training([ar_rec, exposed_rec], spec, CFG, sharding=dp2, interconnect=a100_link)

    # 3. Nonlinear exposed communication fitting (2 v6e chips, DP, 80 GB/s link, exact beta=1.1).
    dp_link80 = replace(default_interconnect(v6, 2), intra_bw_gbs=80.)
    true_coeffs = CalibrationCoeffs(v6.key, family_beta=(("comm_exposed", 1.1),))
    target_rep = simulate_training(spec, v6, CFG, sharding=dp2, interconnect=dp_link80, coeffs=true_coeffs)
    exp_recs = [KernelCounterRecord(f"op/{k}", k, "in_situ_whole_graph", 1000. * ms)
                for k, ms in target_rep.breakdown_ms if ms > 0]
    exp_valid, _ = validate_counter_records(exp_recs, v6)
    exp_upd = ResidualCalibrator(v6).fit_training_overlay(exp_valid, spec, CFG, sharding=dp2, interconnect=dp_link80)
    assert exp_upd.accepted and exp_upd.after_mape_pct < exp_upd.before_mape_pct
    assert exp_upd.family_scales["comm_exposed"] == pytest.approx(1.1, abs=.02)


def test_cli_rejects_unaccepted_coeffs_and_multidevice_traces(tmp_path, capsys, spec):
    profile = resolve_profile(V6)
    base = simulate_training(spec, profile, CFG)
    # Rejected / malformed calibration envelopes must fail train-sim --coeffs.
    valid_coeffs = CalibrationCoeffs(profile.key, family_beta=(("dense_gemm", 1.15),)).to_dict()
    for bad_payload in (
        dict(calibration=dict(accepted=False, rejection_reason="No improvement", updated_coeffs=valid_coeffs)),
        dict(calibration=dict(updated_coeffs=valid_coeffs)),
        dict(calibration="corrupt"),
        dict(calibration=dict(accepted=True)),
    ):
        path = tmp_path / "bad_calib.json"
        path.write_text(json.dumps(bad_payload), encoding="utf-8")
        assert cli.main(["train-sim", "training_moe", "--target", V6,
                         "--batch-size", "4", "--seq-len", "512", "--coeffs", str(path), "--json"]) == 1
        err = json.loads(capsys.readouterr().out)["error"]
        assert err

    # Multi-plane XSpace, nested by_program, top-level CUDA list with deviceId, and NCU CSV multi-device all rejected.
    dense_us = dict(base.breakdown_ms)["dense_gemm"] * 1000.
    bad_traces = [
        ("two_tpus.json", json.dumps({"xspace": {"planes": [
            {"name": "/device:TPU:0", "lines": [{"events": [
                {"name": "dense_0", "kernel_family": "dense", "self_time_us": dense_us}]}]},
            {"name": "/device:TPU:1", "lines": [{"events": [
                {"name": "dense_1", "kernel_family": "dense", "self_time_us": dense_us}]}]},
        ]}})),
        ("by_prog.json", json.dumps({"by_program": {"p0": {"planes": [
            {"name": "/device:TPU:0", "lines": [{"events": [{"name": "d0", "self_time_us": dense_us}]}]},
            {"name": "/device:TPU:1", "lines": [{"events": [{"name": "d1", "self_time_us": dense_us}]}]},
        ]}}})),
        ("cuda_list.json", json.dumps([
            {"name": "gemm0", "kernel_family": "dense", "duration_us": dense_us, "deviceId": 0},
            {"name": "gemm1", "kernel_family": "dense", "duration_us": dense_us, "deviceId": 1},
        ])),
        ("ncu_multi.csv",
         "Kernel Name,Process ID,Context,gpu__time_duration.sum [us]\n"
         f"gemm0,100,1,{dense_us}\n"
         f"gemm1,100,2,{dense_us}\n"),
    ]
    for fname, content in bad_traces:
        p = tmp_path / fname
        p.write_text(content, encoding="utf-8")
        assert cli.main(["profile", str(p), "--target", V6, "--model", "training_moe",
                         "--training", "--batch-size", "4", "--seq-len", "512", "--json"]) == 1
        assert "multi-device" in json.loads(capsys.readouterr().out)["error"]

    # Multi-context nvidia op_ids rejected, while arbitrary XProf HLO paths are NOT falsely rejected.
    cal = ResidualCalibrator(profile)
    r0 = KernelCounterRecord("k0", "dense", "in_situ_whole_graph", dense_us, vendor="nvidia", op_ids=("1/0/1/10",))
    r1 = KernelCounterRecord("k1", "dense", "in_situ_whole_graph", dense_us, vendor="nvidia", op_ids=("1/1/1/11",))
    with pytest.raises(ValueError, match="multi-device"):
        cal.attribute_training([r0, r1], spec, CFG)
    xprof_paths = KernelCounterRecord("ffn", "dense", "in_situ_whole_graph", dense_us, vendor="google",
                                      op_ids=("model/layer0/ffn/up", "model/layer1/ffn/up"))
    assert cal.attribute_training([xprof_paths], spec, CFG).residuals[0].classification == "clean_fit"
