"""Offline superpage and unpack decisions from synthetic measurements."""
from dataclasses import replace

import pytest

from selkie.contracts import OrderPolicy
from selkie.hw_knowledge import HardwareKnowledge, UnpackLaw
from selkie.lower.hw_solver import select_superpage_arena, select_unpack_mode
from selkie.target import REFERENCE_TARGET_PROFILES


PAGE = 2 << 20
PROFILE = next(iter(REFERENCE_TARGET_PROFILES.values()))
HW = PROFILE.knowledge
EXACT = UnpackLaw("q4_g64", 8, "lazy_f4", reg_l1_gbs=60., rel_speedup=1.2)
RELAXED = replace(EXACT, mode="lazy_h4", exact_order=False, reg_l1_gbs=80., rel_speedup=1.5)
MEASURED = replace(
    HW,
    memory=replace(HW.memory, superpage_bytes=PAGE, va_preserves_superpage=True,
                   mmu_tlb_sensitive=True),
    execution=replace(HW.execution, unpack_laws=(EXACT, RELAXED)),
)


def test_hardware_measurements_round_trip_and_legacy_defaults():
    data = MEASURED.to_dict()
    assert HardwareKnowledge.from_dict(data) == MEASURED
    for name in ("superpage_bytes", "va_preserves_superpage", "mmu_tlb_sensitive"):
        del data["memory"][name]
    del data["execution"]["unpack_laws"]
    legacy = HardwareKnowledge.from_dict(data)
    assert legacy.memory.superpage_bytes == 0
    assert not legacy.memory.va_preserves_superpage
    assert not legacy.memory.mmu_tlb_sensitive
    assert legacy.execution.unpack_laws == ()
    assert UnpackLaw.from_dict(dict(codec="q4_g64", max_rows=8, mode="lazy_f4")) == (
        UnpackLaw("q4_g64", 8, "lazy_f4", exact_order=True, reg_l1_gbs=0., rel_speedup=1.))


@pytest.mark.parametrize("memory", [
    dict(superpage_bytes=0), dict(va_preserves_superpage=False), dict(mmu_tlb_sensitive=False),
])
def test_superpage_requires_all_hardware_capabilities(memory):
    hw = replace(MEASURED, memory=replace(MEASURED.memory, **memory))
    assert not select_superpage_arena(hw, n_buffers=2, total_bytes=PAGE).enabled


@pytest.mark.parametrize("buffers, size, enabled", [(1, PAGE, False), (2, PAGE-1, False), (2, PAGE, True)])
def test_superpage_thresholds(buffers, size, enabled):
    profile = replace(PROFILE, hw=MEASURED)
    decision = select_superpage_arena(profile, n_buffers=buffers, total_bytes=size)
    assert (decision.enabled, decision.superpage_bytes, decision.min_buffers) == (enabled, PAGE, 2)
    assert select_superpage_arena(MEASURED, n_buffers=buffers, total_bytes=size,
                                  stream_count=4).enabled is enabled


@pytest.mark.parametrize("policy, expected", [
    (OrderPolicy.EXACT, EXACT), (OrderPolicy.ORDERED, RELAXED), (OrderPolicy.BOUNDED, RELAXED),
])
def test_unpack_order_at_row_limit(policy, expected):
    decision = select_unpack_mode(replace(PROFILE, hw=MEASURED), codec="q4_g64", rows=8, order=policy)
    assert (decision.mode, decision.exact_order, decision.rel_speedup) == (
        expected.mode, expected.exact_order, expected.rel_speedup)


def test_unpack_prefers_lower_traffic_on_speed_tie():
    cheaper = replace(EXACT, mode="rb2_h4", reg_l1_gbs=40.)
    execution = replace(MEASURED.execution, unpack_laws=(EXACT, RELAXED, cheaper))
    assert select_unpack_mode(replace(MEASURED, execution=execution),
                              codec="q4_g64", rows=1).mode == cheaper.mode


@pytest.mark.parametrize("codec, rows", [("unknown", 8), ("q4_g64", 9)])
def test_unpack_falls_back_without_eligible_law(codec, rows):
    decision = select_unpack_mode(MEASURED, codec=codec, rows=rows)
    assert (decision.mode, decision.codec, decision.rows, decision.exact_order,
            decision.rel_speedup) == ("stock_f32", codec, rows, True, 1.)
