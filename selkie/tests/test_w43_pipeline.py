"""CPU checks for staged allocation, alignment, residency and tuning identity."""
from dataclasses import asdict, replace
from hashlib import sha256
import json

import pytest

from selkie.algebra.layout import Layout, LayoutView, Shape, Stride
from selkie.lower import contraction_schedule as cs
from selkie.lower.async_pipeline import (
    check_async_copy_alignment, pipeline_digest, plan_pipeline, validate_pipeline,
)
from selkie.lower.atom_repack import atom_digest, build_atom_spec
from selkie.lower.contraction_ir import (
    CodecPackLayout, ContractionSchedule, ContractionSpec, EpilogueSpec,
)
from selkie.lower.tpu_schedule import resolve_vmem_limit
from selkie.target import TPU_HARDWARE_PROFILES, replace_profile_consistent


Q4 = CodecPackLayout("q4_g64", scale_dtype="f16")
SPEC = ContractionSpec(32, 512, 4096, Q4)
DUAL = replace(SPEC, rhs_up_layout=Q4, epilogue=EpilogueSpec("dual_swiglu"))
TILE = (32, 64, 128)
L4 = cs.get_target_descriptor("l4_sm89")
MIG = cs.get_target_descriptor("b300_mig_sm103")
FULL = cs.get_target_descriptor("b300_full_sm103")


@pytest.mark.parametrize("arch", ["apple9", "apple10"])
def test_threadgroup(arch):
    assert plan_pipeline(SPEC, TILE, arch, stages=1, fixed_bytes=3584).valid
    assert not plan_pipeline(SPEC, TILE, arch, stages=1, fixed_bytes=3585).valid
    assert not plan_pipeline(SPEC, (8, 16, 64), arch, stages=2).valid
    assert plan_pipeline(SPEC, TILE, arch).stages == 1


@pytest.mark.parametrize("spec,target,stage,ceiling", [
    (SPEC, "gfx942", 12800, 2), (DUAL, "gfx942", 17408, 1),
    (SPEC, L4, 12800, 3), (DUAL, L4, 17408, 2),
])
def test_staging_cliffs(spec, target, stage, ceiling):
    for s in range(1, ceiling + 2):
        plan = plan_pipeline(spec, TILE, target, stages=s)
        assert plan.rhs_multiplier == (2 if spec is DUAL else 1)
        assert (plan.stage_bytes, plan.total_sram_bytes) == (stage, stage*s)
        assert plan.valid == (s <= ceiling)
        if plan.valid:
            validate_pipeline(plan)
        else:
            with pytest.raises(ValueError, match="SRAM"):
                validate_pipeline(plan)
    auto = plan_pipeline(spec, TILE, target, latency_cycles=500, interval_cycles=75)
    assert auto.valid and auto.stages == ceiling


def test_opt_in_and_occupancy():
    assert plan_pipeline(SPEC, TILE, L4, stages=4, opt_in=True).valid
    assert plan_pipeline(DUAL, TILE, "sm89", stages=3, sram_cap_bytes=101376).valid
    assert not plan_pipeline(SPEC, TILE, L4, stages=1, sram_cap_bytes=101377).valid
    assert not plan_pipeline(DUAL, TILE, "gfx942", stages=2).valid
    assert not plan_pipeline(SPEC, TILE, "gfx942", stages=2, barrier_bytes=4608).valid
    assert plan_pipeline(DUAL, TILE, "gfx942", stages=2, concurrent_rhs=False).valid
    assert plan_pipeline(SPEC, TILE, L4, latency_cycles=51, interval_cycles=50).stages == 3
    assert plan_pipeline(SPEC, TILE, L4, min_occ=2).stages == 1
    assert not plan_pipeline(SPEC, TILE, L4, min_occ=2, stages=2).valid
    assert plan_pipeline(replace(SPEC, k=128), TILE, L4).stages == 1
    plan = plan_pipeline(SPEC, TILE, L4, stages=2, fixed_bytes=10, reservation_bytes=6,
                         barrier_bytes=16, epilogue_bytes=27000)
    assert (plan.stage_bytes, plan.total_sram_bytes) == (12816, 27136)


def test_b300():
    assert (MIG.active_cores, MIG.l2_bytes) == (18, 15_859_712)
    assert (FULL.active_cores, FULL.l2_bytes) == (148, 128 << 20)
    assert MIG.dram_gbs == pytest.approx(FULL.dram_gbs * 18 / 148)
    for target in (MIG, FULL):
        assert (target.sram_cap_bytes, target.sram_pool_bytes, target.reserved_sram_bytes) == (
            232448, 233472, 1024)
        for payload in (231424, 231425):
            plan = plan_pipeline(SPEC, TILE, target, stages=1, stage_a=False, stage_b=False,
                                 fixed_bytes=payload)
            assert plan.valid == (payload == 231424)
            assert plan.reservation_bytes == 1024
        assert plan_pipeline(SPEC, TILE, target, tmem_columns=512).valid
        overflow = plan_pipeline(SPEC, TILE, target, tmem_columns=513)
        assert not overflow.valid and "TMEM" in overflow.rejection_reason
    for s in (2, 3):
        plan = plan_pipeline(SPEC, (128, 128, 256), MIG, stages=s)
        assert plan.stage_bytes * s == (167936 if s == 2 else 251904)
        assert plan.total_sram_bytes == s * 83968 + 1024
        assert plan.valid == (s == 2)
    assert not plan_pipeline(SPEC, TILE, arch="sm103", partition="1g.34gb", stages=3).valid


def test_vmem_limits():
    for arch in ("v5e", "tpu_v5e", "tpu_v5e_1", "v6e", "tpu_v6e", "tpu_v6e_4"):
        assert resolve_vmem_limit(arch) == 16_777_216
    for limit in (32 << 20, 48 << 20):
        assert resolve_vmem_limit("v6e", limit) == limit
    for invalid in (False, True, 0, -1, 1.5, "10", (48 << 20) + 1):
        with pytest.raises(ValueError):
            resolve_vmem_limit("v6e", invalid)
    with pytest.raises(ValueError):
        resolve_vmem_limit("v5e", (16 << 20) + 1)
    profile = replace_profile_consistent(TPU_HARDWARE_PROFILES["tpu_v6e_1"], shared_bytes=8 << 20)
    assert resolve_vmem_limit(profile) == 8 << 20
    with pytest.raises(ValueError):
        resolve_vmem_limit(profile, 9 << 20)


@pytest.mark.parametrize("target", ["tpu_v5e", "tpu_v6e_1"])
def test_tpu_pipeline(target):
    assert plan_pipeline(SPEC, TILE, target, latency_cycles=100).stages == 2
    assert plan_pipeline(SPEC, TILE, target, stages=2).valid
    assert not plan_pipeline(SPEC, TILE, target, stages=3).valid
    assert plan_pipeline(SPEC, TILE, target, stages=3, allow_experimental_stages=True).valid
    size = 16 << 20
    boundary = plan_pipeline(SPEC, TILE, target, stages=1, epilogue_bytes=size)
    assert not boundary.valid and "VMEM" in boundary.rejection_reason
    assert plan_pipeline(SPEC, TILE, target, stages=1, epilogue_bytes=size - 256).valid
    override = plan_pipeline(SPEC, TILE, target, epilogue_bytes=size, configured_vmem_bytes=32 << 20)
    assert override.valid == ("v6e" in target)


@pytest.mark.parametrize("kind", ["cp_async", "tma"])
def test_alignment(kind):
    shape = Shape((2, 128))
    for base, offset, stride, legal in ((16, 0, 128, True), (8, 0, 128, False),
                                        (16, 8, 128, False), (16, 0, 136, False)):
        view = LayoutView(shape, Layout(shape, Stride((stride, 1)), offset), 4096, base)
        assert check_async_copy_alignment(view, copy_kind=kind)[0] == legal
        plan = plan_pipeline(SPEC, TILE, L4, copy_kind=kind, copy_view=view)
        assert plan.valid == legal
        if not legal:
            assert "align" in plan.rejection_reason
    assert not plan_pipeline(SPEC, TILE, L4, copy_kind=kind, base_align_bytes=8).valid
    valid = plan_pipeline(SPEC, TILE, L4, copy_kind=kind, base_align_bytes=16)
    with pytest.raises(ValueError, match="align"):
        validate_pipeline(valid, base_align_bytes=8)
    assert not check_async_copy_alignment(view, copy_kind=kind, lanes=8)[0]
    box = LayoutView(shape, Layout(shape, Stride((128, 1))), 2048, 128)
    assert check_async_copy_alignment(box, copy_kind="tma", lanes=128)[0]
    assert not check_async_copy_alignment(replace(box, base_align_bytes=16),
                                          copy_kind="tma", lanes=128)[0]


@pytest.mark.parametrize("codec,dtype,size", [
    ("q4_g64", "f16", 36), ("q4_g64", "bf16", 36), ("q4_g64", "f32", 40),
    ("awq_u4", "f16", 35), ("nvfp4", None, 36), ("fp8", "e8m0", 66),
    ("fp8", "f32", 72), ("bf16", None, 128), ("fp16", None, 128),
])
def test_rhs_accounting(codec, dtype, size):
    spec = replace(SPEC, rhs_layout=CodecPackLayout(codec, scale_dtype=dtype))
    assert cs._rhs_work(spec, L4, 32, 64)[0] == 32 * size
    assert plan_pipeline(spec, (16, 32, 64), L4, stage_a=False).stage_bytes == 32 * size
    assert plan_pipeline(spec, TILE, L4, dequant_site="sram").stage_bytes == 24576
    assert plan_pipeline(replace(spec, lhs_dtype="f32"), TILE, L4, stage_b=False).stage_bytes == 16384


def test_schedule_identity_and_residency():
    s = ContractionSchedule("REG_VEC", 4, 64, 32, 1, 4)
    base = cs.ScheduleCandidate(s)
    assert base.schedule_id == "21e1d0ddbf8d453a36e097ed3986e1a52a0b0cca2c9f26513354ff70e8df2372"
    atom = build_atom_spec("sm89_lop3_col4", 512, 4096)
    plans = [plan_pipeline(SPEC, (4, 64, 32), L4, stages=i, atom=atom) for i in (1, 2)]
    assert plans[0].atom_digest == atom_digest(atom)
    raw = json.dumps(asdict(plans[0]), sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert pipeline_digest(plans[0]) == sha256(raw.encode()).hexdigest()
    choices = [replace(base, pipeline_plan=p) for p in plans]
    assert len({base.schedule_id, replace(base, atom_digest="x").schedule_id,
                *(c.schedule_id for c in choices)}) == 4
    report = cs.CompilerResourceReport(32, 0, 0)
    plan = plan_pipeline(SPEC, (4, 64, 32), L4, fixed_bytes=25000)
    cost = cs.estimate_schedule_cost(SPEC, s, L4, compiler_report=report, pipeline_plan=plan)
    assert cost.feasible and cost.lds_bytes == plan.total_sram_bytes and cost.resident_tgs_core == 1
    invalid = replace(plan, valid=False, rejection_reason="invalid test plan")
    assert not cs.estimate_schedule_cost(SPEC, s, L4, pipeline_plan=invalid).feasible
    overflow = replace(plan_pipeline(SPEC, (4, 64, 32), MIG), tmem_columns=513)
    assert "TMEM" in cs.estimate_schedule_cost(SPEC, s, MIG, pipeline_plan=overflow).reject_reason
    opts = dict(candidates=choices, cache=cs.MicroAutotuneCache())
    winner = cs.autotune_contraction(SPEC, L4, timer_fn=lambda _: 10, **opts)
    hit = cs.autotune_contraction(SPEC, L4, timer_fn=pytest.fail, **opts)
    assert hit.cache_hit and hit.winner == winner.winner
    for candidate in choices:
        result = cs.autotune_contraction(SPEC, L4, timer_fn=lambda _: 10, cache=opts["cache"],
                                         candidates=[candidate])
        assert result.request_id == cs.build_cache_key(
            SPEC, L4, pipeline_digest=pipeline_digest(candidate.pipeline_plan))[0]
    assert cs.autotune_contraction(SPEC, L4, timer_fn=pytest.fail, **opts).cache_hit
    assert not cs.estimate_schedule_cost(replace(SPEC, lhs_dtype="f32"), s, L4,
                                         pipeline_plan=plan).feasible


def test_cache_isolation():
    def key(spec=SPEC, **kwargs):
        return cs.build_cache_key(spec, L4, **kwargs)[0]

    f32 = replace(SPEC, lhs_dtype="f32")
    up = replace(DUAL, rhs_up_layout=CodecPackLayout("bf16"))
    assert len({key(), key(f32), key(replace(SPEC, epilogue=EpilogueSpec(out_dtype="f32"))),
                key(DUAL), key(up), key(atom_digest="a"), key(pipeline_digest="p")}) == 7
    assert cs.build_cache_key(up, L4)[1]["rhs_up_codec"] == "bf16"
    cache = cs.MicroAutotuneCache()
    options = dict(cache=cache, timer_fn=lambda _: 100, candidates=[
        cs.ScheduleCandidate(ContractionSchedule("REG_VEC", 4, 64, 32, 1, 4))])
    assert not cs.autotune_contraction(SPEC, L4, **options).cache_hit
    assert cache.lookup(key()) and cache.lookup(key(f32)) is None
    assert not cs.autotune_contraction(f32, L4, **options).cache_hit
    assert cs.autotune_contraction(f32, L4, **options).cache_hit
