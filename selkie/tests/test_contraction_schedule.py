"""CPU regression tests for resource cliffs, shortlist ordering and timing."""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
import json
import re
from statistics import median
import time

import pytest

from selkie.lower import contraction_schedule as cs
from selkie.lower.contraction_ir import (
    CodecKind, CodecPackLayout, ContractionFamily, ContractionSchedule, ContractionSpec,
    EpilogueKind, EpilogueSpec, FP8Format, NumericContract,
)


VEC, MMA, NAX = ContractionFamily
MI = cs.get_target_descriptor("gfx942")
L4 = cs.get_target_descriptor("l4_sm89")
FULL = cs.get_target_descriptor("b300_full_sm103")
MIG = cs.get_target_descriptor("b300_mig_sm103")
M5 = cs.get_target_descriptor("m5_ultra_apple10")
TAG = "gfx942_pass4_q4_tg8"
LAYOUT = CodecPackLayout(CodecKind.Q4_G64)
SPEC = ContractionSpec(4, 4096, 4096, LAYOUT)
VECTOR = ContractionSchedule(VEC, 4, 64, 32, 1, 4)
MATRIX = ContractionSchedule(MMA, 8, 128, 32, 1, 4, "sram")


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def test_profiles():
    expected = {
        "gfx942": ("gfx942", 304, 32, 64, 4, 256),
        "l4_sm89": ("sm89", 58, 48, 32, 8, 255),
        "b300_mig_sm103": ("sm103", 18, 227, 32, 8, 255),
        "b300_full_sm103": ("sm103", 148, 227, 32, 8, 255),
        "m5_ultra_apple10": ("apple10", 80, 16, 32, 8, 128),
        "m4_max_apple9": ("apple9", 40, 16, 32, 8, 128),
        "tpu_v6e_1": ("tpu_v6e", 1, 16384, 32, 1, 256),
        "tpu_v5e_1": ("tpu_v5e", 1, 16384, 32, 1, 256),
    }
    assert cs.TARGET_DESCRIPTORS.keys() == expected.keys()
    for name, (arch, cores, kib, wave, quantum, limit) in expected.items():
        t = cs.get_target_descriptor(name)
        assert (t.name, t.arch, t.active_cores, t.sram_cap_bytes) == (name, arch, cores, kib * 1024)
        assert (t.wave_size, t.reg_quantum, t.max_regs) == (wave, quantum, limit)
        assert t.is_tpu == name.startswith("tpu")
        assert t.eligible_families == ((VEC, MMA, NAX) if t in (M5, MIG, FULL) else (VEC, MMA))
        assert set(t.dequant_costs) == set(CodecKind)
        assert all(0 < t.wave_bw_table[i] <= 1 for i in range(1, t.max_waves_simd + 1))
        assert t.default_toolchain_id
    assert (MIG.full_vs_mig, FULL.full_vs_mig) == ("mig", "full")
    for t in (MIG, FULL):
        assert (t.sram_cap_bytes, t.sram_pool_bytes, t.reserved_sram_bytes) == (232448, 233472, 1024)
    assert MIG.dram_gbs < FULL.dram_gbs and MIG.l2_gbs < FULL.l2_gbs
    assert (MI.min_regs, MI.max_waves_simd, MI.max_waves_core, MI.max_tgs_core) == (4, 8, 32, 16)
    assert all(t.rf_words_simd == 16384 and t.simds_core == 4 for t in (MI, L4, FULL, MIG))


def test_register_quantum_and_scoped_measurement():
    schedule = replace(VECTOR, waves_tg=8)

    def occupancy(regs, target=MI, tag=TAG):
        return cs.compute_residency(schedule, target, regs_per_thread=regs, variant_tag=tag)

    assert occupancy(59).reg_quantum_rounded == 60
    assert occupancy(60) == cs.Residency(60, 2, 4, "physical")
    assert occupancy(64) == cs.Residency(64, 1, 2, "override")
    # Four 64-lane waves at 64 registers fit exactly, absent the measurement.
    assert 64 * MI.wave_size * 4 == MI.rf_words_simd
    for tag in ("default", "other_kernel", TAG + "_v2"):
        assert occupancy(64, tag=tag) == cs.Residency(64, 2, 4, "physical")
    for other in (replace(MI, name="other"), replace(MI, arch="other")):
        assert occupancy(64, other).waves_per_simd == 4
    assert occupancy(65).residency_source == "physical"
    assert cs.compute_residency(VECTOR, MI, regs_per_thread=32, lds_bytes=16385).resident_tgs_core == 1
    oversized = replace(VECTOR, waves_tg=17)
    assert not cs.estimate_schedule_cost(SPEC, oversized, MI).feasible


@pytest.mark.parametrize("target", [FULL, MIG, L4, MI], ids=lambda t: t.name)
@pytest.mark.parametrize("active", [1, None])
def test_core_boundary_and_partial_round(target, active):
    cores = target.active_cores
    report = cs.CompilerResourceReport(60, 0, 0, active_waves=active)

    def score(grid):
        return cs.estimate_schedule_cost(replace(SPEC, n=grid * VECTOR.bn), VECTOR, target,
                                         compiler_report=report)

    first, next_grid = score(cores), score(cores + 1)
    assert (first.grid_tgs, next_grid.grid_tgs) == (cores, cores + 1)
    assert next_grid.t_mem_us > first.t_mem_us
    assert next_grid.total_us > first.total_us
    r = first.resident_tgs_core
    assert (next_grid.full_waves, next_grid.tail_tgs) == divmod(2, r)
    if active == 1:
        assert r == 1
        assert next_grid.wave_tail_factor > first.wave_tail_factor == 1
    else:
        # At R > 1 these grids fit in the same batch. The padding ratio
        # falls even though the busiest core now has twice as much work.
        assert r > 1
        assert first.wave_tail_factor == r
        assert next_grid.wave_tail_factor == cores * r / (cores + 1)
    boundary, tail = score(cores * r), score(cores * r + 1)
    assert tail.wave_tail_factor > boundary.wave_tail_factor == 1
    assert tail.t_mem_us > boundary.t_mem_us


def test_apple_matrix_fragments():
    for bm, regs in ((4, 98), (8, 116), (16, 152)):
        schedule = replace(MATRIX, bm=bm)
        assert cs.estimate_registers(schedule, SPEC, M5) == regs
        cost = cs.estimate_schedule_cost(SPEC, schedule, M5)
        assert cost.regs_per_thread == regs
        assert cost.reg_overflow == (bm == 16)
        assert cost.reg_overflow_amount == (24 if bm == 16 else 0)
        assert cost.feasible == (bm != 16)
    assert cs.estimate_schedule_cost(SPEC, replace(MATRIX, family=NAX, bm=16), M5).feasible


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("split", [1, 2, 4, 8])
def test_split_workspace_and_shared_pipeline(dual, split):
    spec = replace(SPEC, k=257)
    if dual:
        spec = replace(spec, epilogue=EpilogueSpec(EpilogueKind.DUAL_SWIGLU), rhs_up_layout=LAYOUT)
    cost = cs.estimate_schedule_cost(spec, replace(VECTOR, split_k=split), L4)
    expected = 8 * split * (2 if dual else 1) * spec.m * spec.n if split > 1 else 0
    assert cost.split_k_traffic_bytes == expected
    assert (cost.t_merge_us > 0) == (split > 1)
    assert cost.lds_bytes == cost.t_lds_us == 0
    assert cost.t_deq_us > 0
    tile = cost.t_math_us + cost.t_deq_us
    assert cost.total_us == pytest.approx(L4.issue_us + cost.t_merge_us + max(tile, cost.t_mem_us)
                                          + (1 - L4.overlap_mem) * min(tile, cost.t_mem_us))


@pytest.mark.parametrize("schedule", [MATRIX, replace(MATRIX, family=NAX), replace(VECTOR, stage_b="sram")])
def test_overlapped_pipeline(schedule):
    cost = cs.estimate_schedule_cost(SPEC, schedule, FULL)
    assert cost.lds_bytes > 0 and cost.t_lds_us > 0
    low, high = sorted((cost.t_math_us, cost.t_deq_us))
    tile = high + (1 - FULL.overlap_pipe) * low + cost.t_lds_us
    assert cost.total_us == pytest.approx(FULL.issue_us + max(tile, cost.t_mem_us)
                                          + (1 - FULL.overlap_mem) * min(tile, cost.t_mem_us))
    plain = replace(SPEC, rhs_layout=CodecPackLayout(CodecKind.BF16))
    assert cs.estimate_schedule_cost(plain, schedule, FULL).t_deq_us == 0


@pytest.mark.parametrize("m", [4, 16])
@pytest.mark.parametrize("name", cs.TARGET_DESCRIPTORS)
def test_family_first_then_quotas_and_refill(m, name):
    t = cs.get_target_descriptor(name)
    spec = replace(SPEC, m=m)
    choices = cs.enumerate_default_candidates(spec, t)
    results = cs.build_stratified_shortlist(spec, t, choices)
    assert len(results) == len({x.schedule_id for x in results}) == 8
    families = [x.schedule.family for x in results]
    assert tuple(families[:len(t.eligible_families)]) == t.eligible_families
    quota = {f: 3 if f == VEC else 2 for f in t.eligible_families}
    assert Counter(families[:sum(quota.values())]) == quota
    assert all(x.feasible for x in results)
    if m == 4:
        assert any(x.schedule.family == VEC and x.schedule.bm == m for x in results)
    assert results == cs.build_stratified_shortlist(spec, t, reversed(choices + choices))
    assert cs.build_stratified_shortlist(spec, t, max_candidates=2) == results[:2]


def test_enumeration_argmax_and_cap():
    spec = replace(SPEC, epilogue=EpilogueSpec(EpilogueKind.ARGMAX_PARTIAL), out_aux_dtype="i32")
    final = cs.enumerate_default_candidates(spec, FULL)
    assert final and all(c.schedule.split_k == 1 for c in final)
    stage1 = replace(spec, epilogue=replace(spec.epilogue, stage="stage1"))
    all_choices = cs.enumerate_default_candidates(stage1, FULL)
    for c in all_choices:
        stage1.validate_schedule(c.schedule)
    vector = [c.schedule for c in all_choices if c.schedule.family == VEC]
    assert {s.bm for s in vector} == {1, 2, 4, 8}
    assert {s.bn for s in vector} == {s.bk for s in vector} == {32, 64}
    assert {s.split_k for s in vector} == {1, 2, 4, 8}
    assert len(vector) == len(all_choices)
    plain = cs.enumerate_default_candidates(SPEC, FULL)
    assert {c.schedule.bm for c in plain if c.schedule.family == MMA} == {4, 8, 16}
    invalid = [cs.ScheduleCandidate(replace(VECTOR, bn=16)), cs.ScheduleCandidate(replace(VECTOR, split_k=2))]
    assert not cs.build_stratified_shortlist(spec, FULL, invalid)
    assert not cs.build_stratified_shortlist(spec, L4, [cs.ScheduleCandidate(replace(MATRIX, family=NAX))])
    for cap in (0, 9, True, 2.5):
        with pytest.raises(ValueError):
            cs.build_stratified_shortlist(spec, FULL, max_candidates=cap)


def test_anchor_and_near_tie_diversity():
    choices = [cs.ScheduleCandidate(replace(VECTOR, bm=1), implementation_id=str(i)) for i in range(4)]
    different = cs.ScheduleCandidate(replace(VECTOR, bm=1, bk=64))
    anchor = cs.ScheduleCandidate(replace(VECTOR, bn=512))
    choices.extend((different, anchor))
    picked = cs.build_stratified_shortlist(SPEC, L4, choices, max_candidates=4)
    assert {x.schedule.bk for x in picked[:2]} == {32, 64}
    assert picked[3].schedule_id == anchor.schedule_id


def test_numerical_firewall():
    relaxed = replace(SPEC, approx_firewall=False)
    assert cs.is_strict_ulp(SPEC) and cs.is_strict_ulp(relaxed)
    assert not cs.is_strict_ulp(replace(relaxed, numeric=NumericContract()))
    assert not cs.is_strict_ulp(relaxed, strict_ulp=False)
    variants = [cs.ScheduleCandidate(MATRIX, is_approximate=True),
                cs.ScheduleCandidate(MATRIX, numerics_id="other")]
    assert any(c.is_approximate for c in cs.enumerate_default_candidates(relaxed, FULL, include_approximate=True))
    for spec in (SPEC, relaxed):
        assert not cs.build_stratified_shortlist(spec, FULL, variants)
        assert not cs.estimate_schedule_cost(spec, MATRIX, FULL, strict_ulp_safe=False).feasible
        assert not cs.estimate_schedule_cost(spec, MATRIX, FULL, is_approximate=True).feasible
    with pytest.raises(ValueError, match="approx_firewall"):
        cs.build_stratified_shortlist(SPEC, FULL, variants, strict_ulp=False)
    assert len(cs.build_stratified_shortlist(relaxed, FULL, variants, strict_ulp=False)) == 2
    cache = cs.MicroAutotuneCache()
    result = cs.autotune_contraction(relaxed, FULL, cache=cache, timer_fn=lambda _: 1,
                                     candidates=variants, strict_ulp=False)
    assert result.winner and len(result.receipts) == 2
    for candidate in variants:
        record = dict(schema=1, coverage="complete", request_id=result.request_id,
                      schedule_id=candidate.schedule_id, numerics_id=candidate.numerics_id,
                      is_approximate=candidate.is_approximate)
        assert not cache.store(result.request_id, record, strict_ulp=True)
        assert cache.store(result.request_id, record, strict_ulp=False)
        assert cache.lookup(result.request_id, strict_ulp=True) is None
        assert cache.lookup(result.request_id, strict_ulp=False) == record


@pytest.mark.parametrize("field", ["regs", "spill_bytes", "lds_bytes", "active_waves", "acc_regs"])
def test_report_invalid(field):
    for invalid in (-1, False, True, 1.5):
        with pytest.raises(ValueError):
            replace(cs.CompilerResourceReport(60, 0, 0), **{field: invalid})


@pytest.mark.parametrize("report,reason", [
    (cs.CompilerResourceReport(60, 1, 0), "spill_bytes_nonzero"),
    (cs.CompilerResourceReport(60, 0, MI.sram_cap_bytes + 1), "lds_exceeds_sram_cap"),
    (cs.CompilerResourceReport(60, 0, 0, 0), "zero_active_waves"),
])
def test_compiler_gates(report, reason):
    assert cs.check_compiler_report(report, MI) == (False, reason)
    cost = cs.estimate_schedule_cost(SPEC, VECTOR, MI, compiler_report=report)
    assert not cost.feasible and cost.reject_reason == reason
    c = cs.ScheduleCandidate(VECTOR)
    assert not cs.build_stratified_shortlist(SPEC, MI, [replace(c, compiler_report=report)])
    assert not cs.build_stratified_shortlist(SPEC, MI, [c], compiler_reports={c.schedule_id: report})


def test_compiler_residency_feedback():
    spec = replace(SPEC, n=MI.active_cores * 64 * 4)
    schedule = replace(VECTOR, waves_tg=8)

    def score(regs, active=None, acc=None):
        report = cs.CompilerResourceReport(regs, 0, 0, active, acc)
        return cs.estimate_schedule_cost(spec, schedule, MI, variant_tag=TAG, compiler_report=report)

    before, after = score(60), score(64)
    assert before.residency_source == after.residency_source == "compiler_report"
    assert (before.waves_per_simd, after.waves_per_simd) == (4, 2)
    assert (before.resident_tgs_core, after.resident_tgs_core) == (2, 1)
    assert after.total_us > before.total_us
    assert score(60, 2).waves_per_simd == score(60, acc=128).waves_per_simd == 2
    assert score(60, 16).waves_per_simd == 4


def test_cache_key_canonical_and_isolated():
    spec = replace(SPEC, rhs_layout=CodecPackLayout(CodecKind.FP8), approx_firewall=False)
    key, payload = cs.build_cache_key(spec, FULL)
    assert payload == dict(numerics_id=spec.digest(), arch="sm103", active_cores=148, full_vs_mig="full", codec="fp8",
                           lhs_dtype="bf16", out_dtype="bf16", rhs_up_codec=None,
                           atom_digest="", pipeline_digest="",
                           fp8_format="e4m3fn", m_bucket=4, n=4096, k=4096, epilogue="none",
                           strict_ulp=True, split_policy="default_1248",
                           toolchain_id=FULL.default_toolchain_id)
    assert key == digest(payload) == cs.build_cache_key(spec, FULL)[0]
    changed = [
        cs.build_cache_key(spec, replace(FULL, arch="sm89")),
        cs.build_cache_key(spec, replace(FULL, active_cores=18)),
        cs.build_cache_key(spec, replace(FULL, full_vs_mig="mig")),
        cs.build_cache_key(replace(spec, rhs_layout=CodecPackLayout(CodecKind.NVFP4)), FULL),
        cs.build_cache_key(replace(spec, rhs_layout=replace(spec.rhs_layout, fp8_format=FP8Format.E4M3FNUZ)), FULL),
        cs.build_cache_key(replace(spec, m=5), FULL),
        cs.build_cache_key(replace(spec, n=4097), FULL),
        cs.build_cache_key(replace(spec, k=4097), FULL),
        cs.build_cache_key(replace(spec, epilogue=EpilogueSpec(EpilogueKind.BIAS)), FULL),
        cs.build_cache_key(replace(spec, lhs_dtype="f32"), FULL),
        cs.build_cache_key(replace(spec, epilogue=EpilogueSpec(out_dtype="f32")), FULL),
        cs.build_cache_key(spec, FULL, atom_digest="a" * 64),
        cs.build_cache_key(spec, FULL, pipeline_digest="b" * 64),
        cs.build_cache_key(spec, FULL, strict_ulp=False),
        cs.build_cache_key(spec, FULL, split_policy="single"),
        cs.build_cache_key(spec, FULL, toolchain_id="v2"),
    ]
    assert len({key, cs.build_cache_key(spec, MIG)[0], *(other for other, _ in changed)}) == len(changed) + 2
    for other, data in changed:
        assert other == digest(data)
        assert len((data.items() - payload.items()) - {("numerics_id", data["numerics_id"])}) == 1
    dual = replace(spec, epilogue=EpilogueSpec("dual_swiglu"), rhs_up_layout=LAYOUT)
    gate, a = cs.build_cache_key(dual, FULL)
    up, b = cs.build_cache_key(replace(dual, rhs_up_layout=spec.rhs_layout), FULL)
    assert gate == digest(a) != digest(b) == up
    assert a["rhs_up_codec"] == "q4_g64"
    assert b == dict(a, rhs_up_codec="fp8", numerics_id=b["numerics_id"])
    assert cs.build_cache_key(SPEC, L4)[1]["fp8_format"] is None
    assert [cs.m_bucket(i) for i in range(1, 66)] == list(range(1, 66))
    for invalid in (True, 0, -1, 1.5, "1"):
        with pytest.raises(ValueError):
            cs.m_bucket(invalid)


def test_candidate_identity():
    c = cs.ScheduleCandidate(VECTOR)
    expected = dict(asdict(VECTOR), is_approximate=False, variant_tag="default",
                    implementation_id="", numerics_id="leaf32_rne_v1")
    assert c.schedule_id == digest(expected)
    assert replace(c, compiler_report=cs.CompilerResourceReport(64, 0, 0)).schedule_id == c.schedule_id
    updates = dict(family=MMA, bm=2, bn=128, bk=64, split_k=2, waves_tg=8,
                   stage_b="sram", dequant_site="sram", variant_tag=TAG,
                   implementation_id="v2", is_approximate=True, numerics_id="other")
    for key, value in updates.items():
        new = (replace(c, schedule=replace(VECTOR, **{key: value})) if hasattr(VECTOR, key)
               else replace(c, **{key: value}))
        assert new.schedule_id == digest({**expected, key: value}) != c.schedule_id


def test_receipt_ids_and_integer_ties():
    with pytest.raises(ValueError, match="schedule_id"):
        cs.TimingReceipt()
    for invalid in ("", "g" * 64, "a" * 63, "a" * 65, None, 1):
        with pytest.raises(ValueError, match="schedule_id"):
            cs.TimingReceipt(schedule_id=invalid)
    a, b = sorted((cs.estimate_schedule_cost(SPEC, s, FULL) for s in (VECTOR, MATRIX)),
                  key=lambda x: x.schedule_id)
    split = cs.estimate_schedule_cost(SPEC, replace(VECTOR, split_k=2), FULL)
    estimates = {x.schedule_id: x for x in (a, b, split)}
    fast = cs.TimingReceipt(b.schedule_id, median_ns=100, workspace_bytes=8, launches=2)
    slow = replace(fast, schedule_id=a.schedule_id, median_ns=102)
    split_receipt = replace(slow, schedule_id=split.schedule_id)
    failed = replace(fast, status="error", median_ns=0)

    def choose(first, second):
        for order in ([first, second, failed], [failed, second, first]):
            assert cs.select_winner_deterministic(order, estimates) == first

    choose(slow, fast)
    choose(fast, replace(slow, median_ns=103))
    choose(replace(slow, median_ns=110), replace(fast, mad_ns=5))
    choose(replace(split_receipt, workspace_bytes=4, launches=3), fast)
    choose(replace(split_receipt, launches=1), fast)
    choose(fast, split_receipt)
    huge = 10 ** 20
    choose(replace(fast, median_ns=huge), replace(slow, median_ns=huge + huge // 50 + 1))
    assert cs.select_winner_deterministic([failed], estimates) is None


def test_callback_feedback_and_attribution():
    choices = [cs.ScheduleCandidate(VECTOR, implementation_id=k)
               for k in ("spill", "lds", "error", "ok")]
    reports = {"spill": cs.CompilerResourceReport(60, 8, 0),
               "lds": cs.CompilerResourceReport(60, 0, MI.sram_cap_bytes + 1),
               "ok": cs.CompilerResourceReport(64, 0, 0, 2)}

    def timer(estimate):
        key = estimate.candidate.implementation_id
        if key == "error":
            raise RuntimeError("launch failed")
        return 10, reports[key]

    cache = cs.MicroAutotuneCache()
    result = cs.autotune_contraction(SPEC, MI, cache=cache, timer_fn=timer, candidates=choices)
    assert result.winner.schedule_id == choices[-1].schedule_id
    assert result.winner.residency_source == "compiler_report"
    assert result.winner.waves_per_simd == 2
    assert result.winner_receipt.compiler_report == reports["ok"]
    assert {r.schedule_id for r in result.receipts} == {c.schedule_id for c in choices}
    assert {r.status for r in result.receipts} == {"rejected_spill", "rejected_lds", "error", "ok"}
    assert all(re.fullmatch("[0-9a-f]{64}", r.schedule_id) for r in result.receipts)
    assert all(r.request_id == result.request_id for r in result.receipts)
    rejected = cs.autotune_contraction(SPEC, MI, cache=cache, timer_fn=timer, candidates=choices,
                                       compiler_reports={result.winner.schedule_id: reports["spill"]})
    assert rejected.hit_source == "fallback" and rejected.winner is None
    assert not rejected.cache_hit and len(rejected.receipts) == 3


def test_changed_compiler_report_requires_new_timing():
    cache = cs.MicroAutotuneCache()
    c = cs.ScheduleCandidate(replace(VECTOR, waves_tg=8), variant_tag=TAG)
    results = []
    for regs in (60, 64, 64):
        report = cs.CompilerResourceReport(regs, 0, 0)
        results.append(cs.autotune_contraction(
            SPEC, MI, cache=cache, candidates=[c], timer_fn=lambda e: e.regs_per_thread,
            compiler_reports={c.schedule_id: report}))
    assert [r.hit_source for r in results] == ["tuned", "tuned", "ram"]
    assert [r.winner.waves_per_simd for r in results] == [4, 2, 2]
    assert [r.winner_receipt.median_ns for r in results] == [60, 64, 64]


def test_warmups_replays_and_ram_latency():
    calls = Counter()
    cache = cs.MicroAutotuneCache()

    def timer(estimate):
        calls[estimate.schedule_id] += 1
        return (999, 888, 100, 104, 101, 98, 97)[calls[estimate.schedule_id] - 1]

    result = cs.autotune_contraction(SPEC, FULL, cache=cache, timer_fn=timer)
    assert result.hit_source == "tuned" and not result.cache_hit and result.coverage == "complete"
    assert len(calls) == len(result.receipts) == 8 and set(calls.values()) == {7}
    for receipt in result.receipts:
        assert (receipt.warmups, receipt.replays) == (2, 5)
        assert receipt.samples_ns == (100, 104, 101, 98, 97)
        assert (receipt.median_ns, receipt.mad_ns) == (100, 2)
    timings = []
    for _ in range(50):
        start = time.monotonic_ns()
        hit = cs.autotune_contraction(SPEC, FULL, cache=cache, timer_fn=pytest.fail)
        timings.append(time.monotonic_ns() - start)
        assert hit.cache_hit and hit.hit_source == "ram"
        assert (hit.winner, hit.winner_receipt) == (result.winner, result.winner_receipt)
    assert median(timings) < 1_000_000


@pytest.mark.parametrize("kwargs", [dict(budget_ms=v) for v in (0, -1, 201, True, float("nan"))]
                         + [dict(warmups=-1), dict(warmups=False), dict(replays=0), dict(replays=1.2)])
def test_invalid_tuning_limits(kwargs):
    with pytest.raises(ValueError):
        cs.autotune_contraction(SPEC, MI, cache=cs.MicroAutotuneCache(), timer_fn=pytest.fail, **kwargs)


def test_slow_callback_stops_before_next_replay():
    def slow(_):
        time.sleep(.04)
        return 40_000_000

    cache = cs.MicroAutotuneCache()
    result = cs.autotune_contraction(SPEC, MI, cache=cache, timer_fn=slow, budget_ms=120.)
    assert result.elapsed_ms < 200 and result.coverage == "partial"
    assert len(result.receipts) == 1 and result.receipts[0].status == "budget_exceeded"
    assert result.winner is None and cache.lookup(result.request_id) is None


def test_partial_result_preserves_complete_winner(tmp_path, monkeypatch):
    cache = cs.MicroAutotuneCache(tmp_path)
    complete = cs.autotune_contraction(SPEC, L4, cache=cache, timer_fn=lambda _: 50,
                                       candidates=[cs.ScheduleCandidate(VECTOR)])
    key = complete.request_id
    saved = cache.lookup(key)
    assert not cache.store(key, dict(saved, coverage="partial"))
    now = 0
    monkeypatch.setattr(cs.time, "monotonic_ns", lambda: now)

    def timer(_):
        nonlocal now
        now += 60_000_000
        return 60_000_000

    # An explicit different candidate set forces a fresh search under the same key.
    candidates = [cs.ScheduleCandidate(MATRIX), cs.ScheduleCandidate(replace(MATRIX, bm=4))]
    for directory in (tmp_path, None):
        fresh = cs.MicroAutotuneCache(directory)
        partial = cs.autotune_contraction(SPEC, L4, cache=fresh, timer_fn=timer,
                                          candidates=candidates, warmups=0, replays=1, budget_ms=60.)
        assert partial.coverage == "partial" and partial.winner and len(partial.receipts) == 1
        assert fresh.lookup(key)["coverage"] == ("complete" if directory else "partial")
    assert cs.MicroAutotuneCache(tmp_path).lookup(key)["schedule_id"] == complete.winner.schedule_id


def test_disk_cache_roundtrip_and_validation(tmp_path, monkeypatch):
    directory = tmp_path / "records"
    original = cs.os.replace
    replacements = []

    def checked_replace(src, dst):
        assert src.parent == dst.parent == directory and src != dst
        assert json.loads(src.read_text())["schema"] == 1
        replacements.append(dst)
        original(src, dst)

    monkeypatch.setattr(cs.os, "replace", checked_replace)
    cache = cs.MicroAutotuneCache(directory)
    report = cs.CompilerResourceReport(48, 0, 128)
    result = cs.autotune_contraction(SPEC, MI, cache=cache, timer_fn=lambda _: (12, report))
    key = result.request_id
    path = directory / f"{key}.json"
    assert replacements == list(directory.iterdir()) == [path]
    hit = cs.autotune_contraction(SPEC, MI, cache=cs.MicroAutotuneCache(directory), timer_fn=pytest.fail)
    assert hit.cache_hit and hit.hit_source == "disk"
    assert hit.winner == result.winner and hit.winner_receipt == result.winner_receipt
    record = json.loads(path.read_text())
    for changes in (dict(request_id="a" * 64), dict(schedule_id="invalid"), dict(schema=True),
                    dict(schema=2), dict(coverage="missing"), dict(numerics_id="unsafe"),
                    dict(is_approximate=True)):
        path.write_text(json.dumps(dict(record, **changes)))
        assert cs.MicroAutotuneCache(directory).lookup(key) is None
    for bad in ("{", "[]", json.dumps(dict(record, schedule_id="a" * 64))):
        path.write_text(bad)
        retry = cs.autotune_contraction(SPEC, MI, cache=cs.MicroAutotuneCache(directory), timer_fn=lambda _: 23)
        assert not retry.cache_hit and retry.winner_receipt.median_ns == 23


def test_read_only_cache_degrades_to_ram(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        raise PermissionError("read-only")

    # Exercise a write failure even when tests run with elevated privileges.
    monkeypatch.setattr(cs.os, "replace", denied)
    cache = cs.MicroAutotuneCache(tmp_path)
    result = cs.autotune_contraction(SPEC, MI, cache=cache, timer_fn=lambda _: 10)
    assert result.winner and not list(tmp_path.iterdir())
    hit = cs.autotune_contraction(SPEC, MI, cache=cache, timer_fn=pytest.fail)
    assert hit.cache_hit and hit.hit_source == "ram"
