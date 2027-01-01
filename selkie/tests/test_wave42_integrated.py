"""CPU integration of contraction search, timing, source generation and routing."""
from dataclasses import replace
from importlib import import_module
from inspect import signature

import numpy as np
import pytest

from selkie.codegen.contraction_emitter import emit_contraction, make_bindings
from selkie.lower import contraction_schedule as cs
from selkie.lower.contraction_ir import (
    CodecKind, CodecPackLayout, ContractionFamily, ContractionSchedule, ContractionSpec,
    EpilogueSpec, bitwise_equal_f32, ordered_f32_ulp_diff, reference_contract,
)
from selkie.lower.kink_detector import ParetoPoint, detect_pareto_kinks
from selkie.tests.test_contraction_emitter import AWQ, BF, MX, NV, UZ, _inputs, _run_pallas


TARGETS = {
    "cuda_cute": ("cuda", "l4_sm89"),
    "rocm_hip": ("hip", "gfx942"),
    "metal4": ("metal", "m5_ultra_apple10"),
    "tpu_pallas": ("pallas", "tpu_v6e_1"),
}
VEC, MMA, NAX = ContractionFamily
Q4 = CodecPackLayout("q4_g64")
VECTOR = ContractionSchedule(VEC, 4, 32, 64, 1, 4)
MATRIX = ContractionSchedule(MMA, 16, 64, 32, 1, 4, "sram")


@pytest.fixture(params=TARGETS)
def backend(request):
    name = request.param
    target, profile = TARGETS[name]
    dispatch = import_module(f"selkie.backends.{name}.contraction_dispatch").dispatch_contraction
    return target, cs.get_target_descriptor(profile), dispatch


def _resolve(result):
    assert result.mode == "matrix_core_delegate" and result.program is None
    module, _, symbol = result.delegate_ref.rpartition(".")
    assert symbol == result.target_symbol
    fn = getattr(import_module(module), symbol)
    signature(fn).bind_partial(**dict(result.delegate_kwargs))
    return fn


@pytest.mark.parametrize("k,split", [(1, 8), (33, 8), (73, 2), (2304, 4), (2304, 1)])
def test_kink_to_vector_dispatch(backend, k, split):
    target, profile, dispatch = backend
    report = detect_pareto_kinks([ParetoPoint(1, 1, 100), ParetoPoint(4, 2, 50),
                                  ParetoPoint(8, 2, 95)])
    batch, = report.flagged_batches
    spec = ContractionSpec(batch, 35, k, AWQ, rhs_up_layout=MX, epilogue=EpilogueSpec("dual_swiglu"))
    legal = cs.ScheduleCandidate(replace(VECTOR, bm=batch, split_k=split))
    spill = replace(legal, schedule=replace(legal.schedule, bm=2))
    overflow = replace(legal, schedule=replace(legal.schedule, bm=8))
    choices = [spill, legal, overflow]
    reports = {spill.schedule_id: cs.CompilerResourceReport(24, 1, 0),
               overflow.schedule_id: cs.CompilerResourceReport(profile.max_regs + 1, 0, 0)}
    shortlist = cs.build_stratified_shortlist(spec, profile, choices, compiler_reports=reports)
    assert [e.candidate for e in shortlist] == [legal]
    cache = cs.MicroAutotuneCache()
    result = cs.autotune_contraction(spec, profile, cache=cache, candidates=choices,
                                     compiler_reports=reports, timer_fn=lambda e: 111)
    hit = cs.autotune_contraction(spec, profile, cache=cache, candidates=reversed(choices),
                                  compiler_reports=reports, timer_fn=pytest.fail)
    assert hit.cache_hit and hit.request_id == result.request_id == cs.build_cache_key(spec, profile)[0]
    assert hit.winner == result.winner == shortlist[0]
    assert hit.winner_receipt == result.winner_receipt
    schedule = hit.winner.schedule
    route = dispatch(spec, schedule, arch=profile.arch)
    program = emit_contraction(spec, schedule, target, arch=profile.arch)
    assert route.mode == "reg_vec" and route.program == program
    assert program.schedule_id == hit.winner_receipt.schedule_id
    assert program.numerics_id == hit.winner.numerics_id == spec.digest()
    assert len(program.launches) == hit.winner_receipt.launches
    active = min(split, 1 << ((k - 1) // 32).bit_length())
    assert program.workspace_bytes == hit.winner_receipt.workspace_bytes == (
        8 * active * batch * spec.n if split > 1 else 0)
    for launch in program.launches:
        assert launch.bindings == make_bindings(spec, schedule, stage=launch.stage)
    if target == "cuda":
        assert "float(int(q) - zero)" in program.source and "k % 13" in program.source
        assert "const uint8_t *zeros" in program.source


@pytest.mark.parametrize("native_ns", [99, 100, 101])
def test_q4_native_competition(backend, native_ns):
    _, profile, dispatch = backend
    spec = ContractionSpec(4, 2048, 2304, Q4)
    vec = cs.ScheduleCandidate(VECTOR)
    native = cs.ScheduleCandidate(MATRIX, implementation_id="certified_q4")
    others = [cs.ScheduleCandidate(replace(MATRIX, bm=bm, bn=bn))
              for bm in (4, 8) for bn in (32, 64, 128)]
    choices = [vec, *others, native]
    shortlist = cs.build_stratified_shortlist(spec, profile, choices, max_candidates=2)
    assert [e.candidate for e in shortlist] == [vec, native]
    assert shortlist == cs.build_stratified_shortlist(spec, profile, reversed(choices), max_candidates=2)
    cache = cs.MicroAutotuneCache()

    def timer(e):
        return native_ns if e.candidate == native else 100 if e.candidate == vec else 300

    # Introducing a challenger must invalidate prior coverage even if the winner is still legal.
    cs.autotune_contraction(spec, profile, candidates=[vec], cache=cache, timer_fn=timer)
    result = cs.autotune_contraction(spec, profile, candidates=choices, cache=cache, timer_fn=timer)
    assert not result.cache_hit
    assert result.winner.candidate == (native if native_ns < 100 else vec)
    route = dispatch(spec, result.winner.schedule, arch=profile.arch)
    if native_ns < 100:
        _resolve(route)
    else:
        assert route.mode == "reg_vec"
    blocked = {native.schedule_id: cs.CompilerResourceReport(40, 4, 0)}
    retry = cs.autotune_contraction(spec, profile, candidates=choices, compiler_reports=blocked,
                                    cache=cache, timer_fn=timer)
    assert retry.winner.candidate == vec
    assert native.schedule_id not in {r.schedule_id for r in retry.receipts}
    duplicate = replace(native, compiler_report=blocked[native.schedule_id])
    for pool in ([vec, native, duplicate], [duplicate, native, vec]):
        assert [e.candidate for e in cs.build_stratified_shortlist(spec, profile, pool)] == [vec]


def test_large_tile_delegate(backend):
    target, profile, dispatch = backend
    spec = ContractionSpec(16, 4096, 2304, Q4)
    default = cs.build_stratified_shortlist(spec, profile)
    assert any(e.schedule.bm >= 16 for e in default)
    for bm in (16, 32):
        schedule = replace(VECTOR, bm=bm)
        matrix = replace(schedule, family=MMA)
        cost = cs.estimate_schedule_cost(spec, schedule, profile)
        assert not cost.feasible and "REG_VEC" in cost.reject_reason
        with pytest.raises(ValueError, match="REG_VEC"):
            dispatch(spec, schedule, arch=profile.arch)
        assert cs.estimate_schedule_cost(spec, matrix, profile).feasible
        result = cs.autotune_contraction(spec, profile, cache=cs.MicroAutotuneCache(),
                                         candidates=[cs.ScheduleCandidate(matrix)], timer_fn=lambda e: 10)
        assert result.winner_receipt.family == MMA
        route = dispatch(spec, result.winner.schedule, arch=profile.arch)
        assert route == dispatch(spec, matrix, arch=profile.arch)
        fn = _resolve(route)
        if target == "cuda":
            assert "selkie_q4_g64_linear" in fn(**dict(route.delegate_kwargs))
        if target == "hip":
            assert dict(route.delegate_kwargs)["name"] == "q4_g64_gemm"
        if target == "pallas":
            assert dict(route.delegate_kwargs)["codec"] == "q4_g64"


@pytest.mark.parametrize("layout", [*(CodecPackLayout(c) for c in CodecKind), MX, AWQ, UZ, NV])
def test_native_eligibility_matches_dispatch(backend, layout):
    target, profile, dispatch = backend
    spec = ContractionSpec(16, 64, 2304, layout)
    for family in profile.eligible_families:
        schedule = replace(MATRIX, family=family)
        cost = cs.estimate_schedule_cost(spec, schedule, profile)
        if cost.feasible:
            route = dispatch(spec, schedule, arch=profile.arch)
            _resolve(route)
        else:
            with pytest.raises(ValueError, match=cost.reject_reason):
                dispatch(spec, schedule, arch=profile.arch)
    if layout.codec == CodecKind.AWQ_U4:
        assert all(e.schedule.dispatch_family == VEC for e in cs.build_stratified_shortlist(spec, profile))
        with pytest.raises(ValueError, match="awq_u4"):
            dispatch(spec, MATRIX)
    if target == "cuda" and layout in (MX, CodecPackLayout("nvfp4")):
        route = dispatch(spec, MATRIX, arch="sm_103a")
        assert _resolve(route)(**dict(route.delegate_kwargs))


def test_cache_isolates_layout_and_epilogue():
    spec = ContractionSpec(4, 33, 73, AWQ, rhs_up_layout=BF, epilogue=EpilogueSpec("dual_swiglu"))
    variants = [spec, replace(spec, rhs_layout=replace(AWQ, group_size=11)),
                replace(spec, rhs_layout=replace(AWQ, order="linear")),
                replace(spec, rhs_up_layout=MX), replace(spec, lhs_dtype="fp16"),
                replace(spec, epilogue=replace(spec.epilogue, out_dtype="f32"))]
    target = cs.get_target_descriptor("l4_sm89")
    assert len({cs.build_cache_key(s, target)[0] for s in variants}) == len(variants)


@pytest.mark.parametrize("layout", [*(CodecPackLayout(c) for c in CodecKind), MX, AWQ, UZ, NV])
def test_pallas_72_leaves_against_unsplit_oracle(layout):
    spec = ContractionSpec(2, 5, 2304, layout, lhs_dtype="f32", epilogue=EpilogueSpec(out_dtype="f32"))
    for kind in ("none", "dual_swiglu"):
        if kind == "dual_swiglu":
            spec = replace(spec, epilogue=replace(spec.epilogue, kind=kind), rhs_up_layout=AWQ)
        arrays, expected, _ = _inputs(spec, VECTOR)
        for split in (1, 2, 4, 8):
            schedule = replace(VECTOR, split_k=split)
            assert spec.split_partition(schedule) == (split, 128 // split)
            _run_pallas(emit_contraction(spec, schedule, "pallas"), arrays)
            assert ordered_f32_ulp_diff(arrays["out"], expected) == 0
            assert bitwise_equal_f32(arrays["out"], expected)


def test_argmax_first_global_column_after_split_merge():
    spec = ContractionSpec(1, 35, 2304, BF, lhs_dtype="f32", out_aux_dtype="i32",
                           epilogue=EpilogueSpec("argmax_partial", stage="stage1"))
    x = np.ones((1, spec.k), np.float32)
    w = np.zeros((spec.n, spec.k), np.float32)
    w[[3, 6, 33, 34], 0] = 2
    w[1, 0], w[1, -1] = 5, -6
    expected, indices = reference_contract(spec, x, w, schedule=VECTOR)
    assert indices.tolist() == [[3, 33]]
    arrays = dict(x=x, w=(w.view(np.uint32) >> 16).astype(np.uint16))
    _run_pallas(emit_contraction(spec, replace(VECTOR, split_k=8), "pallas"), arrays)
    assert np.array_equal(arrays["indices"], indices)
    assert bitwise_equal_f32(arrays["out"], expected)
