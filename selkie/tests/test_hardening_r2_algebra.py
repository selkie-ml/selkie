"""Regression coverage for stochastic proofs, memory ordering and resource accounting."""

from dataclasses import replace
from functools import partial
import math

import pytest

from selkie.algebra import fidelity as f, resource_fabric as rf, timeline as tl, verify as v
from selkie.lower import execution_plan as ep
from selkie.tests.test_compile_scaling import LIMIT, _count
from selkie.tests.test_hardening_algebra import (
    _memory_dependency, _timeline_fabric, _verification_fabric, _visit,
)


STATE = f.SlotSlice(1, "episode_rw", 0, 8)
CACHE = rf.MemoryTier("cache", 2, "hw_cache", "chip_shared", 1024, 1024, 200, 200, 200,
                      persisting_cap_bytes=256)


def _verify(*nodes):
    dag = f.StochasticTransitionDAG(nodes, committed_slots=frozenset({STATE.slot_id}))
    return v.verify_formal_ir(dag, _timeline_fabric(), None)


@pytest.mark.parametrize("mask", [frozenset(), frozenset({0})])
def test_committed_write_couples_only_ancestor_rows(mask):
    node = f.StochasticNode("write", state_writes=(STATE,), ancestor_mask=mask,
                            row_coupling_axes=frozenset({1}))
    assert _verify(replace(node, ancestor_mask=frozenset({1}))).ok
    assert "prefix_invariant_violation" in _verify(node).codes


def test_declared_commit_requires_ancestry_even_without_coupling():
    writer = f.StochasticNode("write", state_writes=(STATE,))
    assert not v.check_stochastic_dag(f.StochasticTransitionDAG((writer,)))
    assert _verify(replace(writer, ancestor_mask=frozenset({0}))).ok
    assert not _verify(writer).ok


@pytest.mark.parametrize("available,kind", [(False, "none"), (False, "shadow_copy"), (True, "cursor_only")])
def test_non_idempotent_draft_requires_available_shadow_copy(available, kind):
    draft = f.StochasticNode("draft", state_writes=(STATE,), is_draft_only=True,
                             is_non_idempotent_state=True, has_rollback=True, rollback_kind="shadow_copy")
    assert not v.check_stochastic_dag(f.StochasticTransitionDAG((draft,)))
    bad = replace(draft, has_rollback=available, rollback_kind=kind)
    violations = v.check_stochastic_dag(f.StochasticTransitionDAG((bad,)))
    assert "non_idempotent_cursor_rollback" in {error.code for error in violations}


@pytest.mark.parametrize("mode", ["rejection", "coupled"])
def test_pairwise_verification_preserves_invalid_draft(mode):
    rng = f.RngDomain("shared", "gumbel_field") if mode == "coupled" else f.RngDomain("none", "none")
    draft = f.StochasticNode("draft", is_draft_only=True, rng_domain=rng,
                             has_rollback=True, rollback_kind="shadow_copy")
    target = f.StochasticNode("target", ("draft",), rng_domain=rng, verify_mode=mode)
    assert f.effective_verify_fidelity(draft, target, mode).kind == "P"
    invalid = replace(draft, fidelity=f.Fidelity.bottom("missing proof"))
    assert _verify(invalid, target).effective_fidelity.kind == "BOTTOM"
    assert f.effective_verify_fidelity(invalid, target, mode).kind == "BOTTOM"
    check = f.check_coupled_verify_typing if mode == "coupled" else f.check_reject_verify_typing
    assert check(invalid, target)


@pytest.mark.parametrize("intervals,complete", [
    (((0, 8),), True), (((4, 8), (0, 4)), True), (((0, 5), (3, 8)), True),
    (((0, 3), (4, 8)), False), (((0, 4), (4, 7)), False),
])
def test_exact_restoration_uses_interval_union(intervals, complete):
    approx = f.StochasticNode("approx", fidelity=f.Fidelity.approx(0.2), state_writes=(STATE,))
    writes = tuple(replace(STATE, offset=lo, nbytes=hi - lo) for lo, hi in intervals)
    exact = f.StochasticNode("exact", ("approx",), state_writes=writes)
    report = v.verify_formal_ir(f.StochasticTransitionDAG((approx, exact)), _timeline_fabric(), None)
    assert report.ok is complete
    assert ("unverified_approx_kv_commit" in report.codes) is not complete


@pytest.mark.parametrize("sequential,join_offset", [(True, None), (False, None), (False, 5), (False, 9)])
def test_exact_restoration_requires_complete_cover_on_each_path(sequential, join_offset):
    span = replace(STATE, offset=5)
    approx = f.StochasticNode("approx", fidelity=f.Fidelity.approx(0.2), state_writes=(span,))
    left = f.StochasticNode("left", ("approx",), state_writes=(replace(span, nbytes=4),))
    right = f.StochasticNode("right", ("left" if sequential else "approx",),
                             state_writes=(replace(span, offset=9, nbytes=4),))
    writes = () if join_offset is None else (replace(span, offset=join_offset, nbytes=4),)
    exit_node = f.StochasticNode("exit", ("right",) if sequential else ("left", "right"),
                                 state_writes=writes)
    dag = f.StochasticTransitionDAG((exit_node, right, left, approx))
    report = v.verify_formal_ir(dag, _timeline_fabric(), None)
    assert report.ok is sequential
    assert ("unverified_approx_kv_commit" in report.codes) is not sequential


@pytest.mark.parametrize("flag", ["cross_tg_write", "is_blit"])
def test_read_only_tag_cannot_hide_inferred_unwiped_episode_write(flag):
    read = _visit("visit", slot_slices=(replace(STATE, coherence="read_only"),), wipes_on_exit=False)
    assert not v.check_static_isolation_timeline(tl.TimelineGraph((read,)))
    graph = tl.TimelineGraph((replace(read, **{flag: True}),))
    assert "static_isolation_violation" in v.verify_formal_ir(None, _verification_fabric(), graph).codes


@pytest.mark.parametrize("pins,scratch,allowed", [(0, 64, False), (1, 64, False),
                                                  (256, 0, True), (257, 0, False)])
def test_cache_pins_never_grant_scratch_capacity(pins, scratch, allowed):
    graph = tl.TimelineGraph((), pinned_bytes_by_pool=((2, pins),), scratch_bytes_by_pool=((2, scratch),))
    report = v.verify_formal_ir(None, _timeline_fabric(CACHE), graph)
    assert report.ok is allowed
    assert ("pin_exceeds_controllable_capacity" in report.codes) is not allowed


@pytest.mark.parametrize("tax,benefit", [(math.nan, 1), (math.inf, 1), (-math.inf, 1),
                                         (1, math.nan), (1, math.inf), (1, -math.inf), (2, 1)])
def test_pin_profitability_requires_finite_values(tax, benefit):
    graph = tl.TimelineGraph((), pinned_bytes_by_pool=((2, 1),))
    check = partial(v.verify_formal_ir, None, _timeline_fabric(CACHE), graph)
    assert check(eviction_tax_by_pool={2: 1}, saved_benefit_by_pool={2: 2}).ok
    assert not check(eviction_tax_by_pool={2: tax}, saved_benefit_by_pool={2: benefit}).ok


@pytest.mark.parametrize("private,group,outer,left,right", [
    (96, 64, 128, 127, 128), (64, 128, 64, 0, 64), (64, 128, 128, 0, 1),
])
@pytest.mark.parametrize("read,code", [(True, "noncoh_read_without_l1_invalidate"),
                                       (False, "cache_line_false_sharing")])
def test_every_cache_geometry_contributes_once(private, group, outer, left, right, read, code):
    fabric = _timeline_fabric(
        replace(CACHE, tier_id="private", pool_id=1, scope="core_private", cache_line_bytes=private),
        replace(CACHE, tier_id="group", pool_id=3, scope="group_shared", cache_line_bytes=group),
        replace(CACHE, cache_line_bytes=outer),
    )
    span = f.SlotSlice(1, "scratch_temp", left, 1, "noncoherent_l1")
    a = _visit("a", engine_id="gpu", is_concurrent_epoch=True, write_slices=(span,))

    def check(offset):
        slices = (replace(span, offset=offset),)
        b = replace(a, op_id="b", lane_id="other", write_slices=() if read else slices,
                    slot_slices=slices if read else ())
        return v.verify_formal_ir(None, fabric, tl.TimelineGraph((a, b)))

    assert check(384).ok
    assert check(right).codes == (code,)


def test_zero_scope_barrier_cannot_order_distinct_lanes():
    fabric = _verification_fabric()
    assert v.verify_formal_ir(None, fabric, _memory_dependency(rf.Scope.DEVICE, "barrier")).ok
    graph = _memory_dependency(rf.Scope.NONE, "barrier")
    report = v.verify_formal_ir(None, fabric, graph)
    assert "concurrent_read_write_race" in report.codes
    assert "insufficient_sync_scope" in report.codes


@pytest.mark.parametrize("peak", [100, 110])
@pytest.mark.parametrize("dependency,lead", [("load", 0), ("compute", 0), ("compute", 1e-10)])
def test_weight_reuse_at_simultaneous_completion(dependency, lead, peak):
    size = 114688
    duration = size / 100000
    fabric = _timeline_fabric(replace(CACHE, full_hit_bytes=2**20, partial_hit_tail_bytes=2**20))
    fabric = replace(fabric, engines=(replace(fabric.engines[0], peak_read_gbs=peak),))
    load = _visit("load", engine_id="gpu", dram_bytes=size,
                  weight_slices=(f.SlotSlice(1, "weight_ro", 0, size),))
    compute = _visit("compute", engine_id="gpu", lane_id="other", solo_compute_us=duration - lead)
    reader = replace(load, op_id="reader", lane_id="third")
    nodes = (load, compute, reader) if peak == 100 else (compute, load, reader)
    graph = tl.TimelineGraph(nodes, (tl.SyncEdge(dependency, "reader", rf.Scope.DEVICE),))
    assert v.verify_formal_ir(None, fabric, graph).ok
    report = tl.evaluate_timeline(graph, fabric)
    transfers = 2 if lead else 1
    assert report.dram_bytes_total == size * transfers
    assert report.reused_weight_bytes == (0 if lead else size)
    assert report.makespan_us == pytest.approx(duration * transfers)


def test_exact_pin_packing_preserves_integer_order_above_binary64_precision():
    items = (tl.PinItem("low", 1, 2**53), tl.PinItem("high", 1, 2**53 + 1))
    plan = tl.solve_pin_packing(items, 1)
    assert plan.pinned_ids == ("high",)
    assert plan.net_benefit == 2**53 + 1


def test_rounded_aggregate_demand_does_not_bypass_subset_cap():
    bus = rf.SharedBus("bus", 100, marginal_conc_kappa=0.0)
    demands = (100.0, 1e-15, 1e-15)
    _, rates = bus.water_fill(demands)
    assert math.fsum(rates[1:]) <= bus.subset_cap(demands[1:])
    assert rates[1:] == pytest.approx((5e-16, 5e-16), rel=1e-12, abs=0)


@pytest.mark.parametrize("demand,retention,cap", [(1.0, 1e-309, 1.5), (0.25, 5e-324, 1.125)])
def test_subnormal_retention_still_allocates_finite_bandwidth(demand, retention, cap):
    bus = rf.SharedBus("bus", cap)
    efficiency, rates = bus.water_fill((1.0, demand), retentions=(1.0, retention))
    assert efficiency == pytest.approx(cap / (1.0 + demand))
    assert rates == pytest.approx((1.0, cap - 1.0))


def _disjoint_plan(count):
    slots = (ep.BufferSlot(0, "control", ep.StorageClass.CTRL_IO, 256),
             ep.BufferSlot(1, "data", ep.StorageClass.SCRATCH_TEMP, 128 * count))
    ops = tuple(ep.LaunchNode(str(i), "k", (1, 1, 1), (1, 1, 1), 0,
                              (ep.BufferBinding(0, 1, 128 * i, ep.AccessMode.WRITE, 4),))
                for i in range(count))
    epoch = ep.EpochStep(0, True, ep.BarrierKind.NONE, (), ops)
    return ep.build_execution_plan(1, slots, (epoch,), (ep.KernelArtifactRef("k", "k", "k"),),
                                   rcb_slot=0, out_slot=0, auto_barriers=False)


def test_line_aliasing_preserves_overlaps_and_binding_atomicity():
    plan = _disjoint_plan(3)
    epoch, = plan.epochs
    first, second, third = epoch.ops
    atomic = ep.BufferBinding(0, 1, 124, ep.AccessMode.ATOMIC_ADD, 4)
    mixed = replace(first, bindings=(atomic, ep.BufferBinding(1, 1, 128, ep.AccessMode.WRITE, 4)))
    peer = replace(second, bindings=(replace(atomic, byte_offset=0),))
    overlap = replace(third, bindings=(replace(atomic, byte_offset=128),))
    modified = replace(plan, epochs=(replace(epoch, ops=(mixed, peer, overlap)),))
    errors = v.check_execution_plan_line_aliasing(modified)
    assert errors == (v.Violation("cache_line_false_sharing", "2", "slot 1 shares line 1 with 0"),)


def test_disjoint_line_alias_checks_scale_linearly():
    def events(count):
        run = partial(v.check_execution_plan_line_aliasing, _disjoint_plan(count))
        assert not run()
        steps, errors = _count(run)
        assert not errors
        return steps

    small, large = events(32), events(256)
    print(f"Line checker events {small} to {large}, growth {large / small:.3f}x")
    assert large / small <= LIMIT, (small, large, large / small)
