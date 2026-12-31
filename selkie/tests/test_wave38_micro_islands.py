"""CPU-only tests of micro-island planning and launch contracts."""
import ast
from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import median, quantiles
import sys
from time import perf_counter_ns

import pytest

from selkie.algebra.resource_fabric import (
    EngineNode, MemoryTier, ResourceFabricGraph, Scope, SharedBus,
)
from selkie.algebra.ring import RingProtocol, RingRole
from selkie.cli import _imports, _layer
from selkie.lower import barrier_coalesce as bc, micro_islands as mi
from selkie.lower.execution_ir import BarrierKind
from selkie.lower.fusion_cost import KernelFootprint, load_fusion_cost_profile
from selkie.target import SYNTHETIC_M5U_PROFILE
from .test_w35_dag_scheduler import READ, _build, _epoch, _op


LOCAL = mi.MicroIslandTier.TIER1_INTRA_WG
PERSISTENT = mi.MicroIslandTier.TIER3_PERSISTENT
APPLE = mi.apple10_profile()
L4 = mi.l4_sm89_profile()
MI300X = mi.mi300x_gfx942_profile()
B300 = mi.b300_sm103_profile()
OCC = mi.IslandOccupancy(32, 0, 0, 0, 0, 0, 10, "binary", True)
LEAN = mi.IslandWorkload(1, 15_859_712, 0, 88, 8, 1., 99.328, 91.136, 0.1,
                         cooperative_dispatch=True)
BARRIER = mi.TileAtomicBarrier(0, mi.SyncScope.DEVICE, 88, 0, 4, 1)
RING = RingProtocol(2, 3)


def _spec(smem=0, grid=88):
    return mi.MicroIslandSpec(
        source_digest="source", engine_id="gpu", tier=LOCAL, sync_scope=mi.SyncScope.WORKGROUP,
        first_epoch=0, stop_epoch=2, op_ids=("a", "b"), grid=(grid, 1, 1), threads=(128, 1, 1),
        tg_mem_bytes=smem, max_live_regs=40, tile_accesses=(), smem_allocations=(),
        local_barriers=(), device_barriers=(), entry_fence=BarrierKind.NONE,
        exit_fence=BarrierKind.DEVICE_RAW, exit_owner=0, footprint=None,
        occupancy=replace(OCC, dynamic_smem_bytes=smem), workload=None)


POOL = replace(_spec(), tier=PERSISTENT, sync_scope=mi.SyncScope.DEVICE,
               workload=LEAN, device_barriers=(BARRIER,), rings=(RING,))


def _reject(code, spec, profile=L4, **kwargs):
    with pytest.raises(mi.IslandVerificationError) as exc:
        mi.verify_island_contract(spec, profile, **kwargs)
    assert exc.value.code == code


def _oracle(n, candidates, cuts, edges):
    # Compute transitive closure independently of the contraction implementation.
    reach = [[False] * n for _ in range(n)]
    for u, v in edges:
        reach[u][v] = True
    for k in range(n):
        for u in range(n):
            for v in range(n):
                reach[u][v] |= reach[u][k] and reach[k][v]

    legal = []
    for c in candidates:
        inside = range(c.start, c.stop)
        if c.saving_ns <= 0 or not c.is_convex or any(c.start < x < c.stop for x in cuts):
            continue
        if any(reach[u][w] and reach[w][v] for w in range(n) if w not in inside
               for u in inside for v in inside):
            continue
        legal.append(c)

    def enumerate_gains(first):
        yield 0
        for c in legal:
            if c.start >= first:
                for rest in enumerate_gains(c.stop):
                    yield c.saving_ns + rest

    return max(enumerate_gains(0))


def test_randomized_partition_matches_exhaustive_oracle():
    rng = Random(381)
    for case in range(300):
        n = rng.randrange(3, 10)
        ops = tuple(map(str, range(n)))
        cuts = {i for i in range(1, n) if rng.random() < 0.15}
        if case % 5 == 0:
            edges = [(0, n - 1), (n - 1, 1)]
        else:
            edges = [(u, v) for v in range(n) for u in range(v) if rng.random() < 0.3]
        candidates = [mi.IntervalCandidate(0, 2, LOCAL, 4, "first")]
        for i in range(16):
            start = rng.randrange(n - 1)
            stop = rng.randint(start + 2, min(n, start + 8))
            candidates.append(mi.IntervalCandidate(
                start, stop, rng.choice((LOCAL, PERSISTENT)), rng.randint(-1, 5), str(i),
                is_convex=rng.random() > 0.1))
        plan = mi.partition_micro_islands(ops, candidates, dag_edges=edges, hard_cuts=cuts)
        assert plan.total_saving_ns == _oracle(n, candidates, cuts, edges), case
        assert plan.total_saving_ns == sum(row[3] for row in plan.selected_intervals)
        assert plan.total_saving_us == plan.total_saving_ns / 1000
        assert plan.quotient_acyclic


def test_selector_tie_order_and_singleton_precedence():
    rows = {4: [mi.IntervalCandidate(start, 4, tier, 9, name) for start, tier, name in (
        (2, PERSISTENT, "a"), (0, LOCAL, "b"), (2, LOCAL, "z"), (2, LOCAL, "c"))]}
    for _ in range(2):
        assert mi.select_island_intervals(4, rows) == (9, ((2, 4, LOCAL, 9, "c"),))
        rows[4].reverse()
    rows[3] = [mi.IntervalCandidate(0, 3, PERSISTENT, 9, "keep")]
    assert mi.select_island_intervals(4, rows) == (9, ((0, 3, PERSISTENT, 9, "keep"),))
    assert mi.select_island_intervals(4, rows, allowed_lengths=(4,))[1][0][-1] == "b"
    rows[4].extend((mi.IntervalCandidate(0, 5, LOCAL, 100, "wrong-stop"),
                    mi.IntervalCandidate(6, 8, LOCAL, 100, "outside"),
                    mi.IntervalCandidate(3, 4, LOCAL, 0, "zero-saving")))
    assert mi.select_island_intervals(4, rows) == (9, ((0, 3, PERSISTENT, 9, "keep"),))
    # Singleton precedence keeps (0, 2) on a tie; a zero-saving interval at j=3 must not replace it.
    zero_tie = {
        2: [mi.IntervalCandidate(0, 2, LOCAL, 9, "pos")],
        3: [mi.IntervalCandidate(0, 3, PERSISTENT, 9, "winner"),
            mi.IntervalCandidate(2, 3, LOCAL, 0, "a-zero-tie")],
    }
    assert mi.select_island_intervals(3, zero_tie) == (9, ((0, 2, LOCAL, 9, "pos"),))


def test_selector_prepriced_timing():
    rng = Random(38)
    n = 1500
    rows = [[mi.IntervalCandidate(stop - length, stop, rng.choice((LOCAL, PERSISTENT)),
                                  rng.randrange(1, 10_000), str(length))
             for length in mi.DEFAULT_TIER1_LENGTHS if length <= stop]
            for stop in range(n + 1)]
    assert sum(map(len, rows)) == 16_434
    for _ in range(20):
        mi.select_island_intervals(n, rows)
    elapsed = []
    for _ in range(200):
        start = perf_counter_ns()
        result = mi.select_island_intervals(n, rows)
        elapsed.append((perf_counter_ns() - start) / 1e6)
    assert result[0] == sum(c[3] for c in result[1]) > 0
    percentiles = quantiles(elapsed, n=100, method="inclusive")
    p50, p95, p99 = median(elapsed), percentiles[94], percentiles[98]
    print(f"N=1500 DP p50={p50:.6f} ms p95={p95:.6f} ms p99={p99:.6f} ms")
    assert p95 < 1.0


def test_wave40_hard_cuts_isolate_ops():
    rows = [[mi.IntervalCandidate(i, j, LOCAL, (j - i) ** 2, f"{i}-{j}")
             for i in range(j - 1)] for j in range(8)]
    cuts = (2, 3, 5)
    gain, selected = mi.select_island_intervals(7, rows, hard_cuts=cuts)
    assert gain == 12
    assert [(a, b) for a, b, *_ in selected] == [(0, 2), (3, 5), (5, 7)]
    plan = mi.partition_micro_islands(tuple("abcdefg"), sum(rows, []), hard_cuts=cuts)
    assert plan.tier2_ops == ("c",)
    assert ("0-7", "HARD_CUT") in plan.rejected


def test_nonconvex_island_and_joint_quotient_cycle():
    # In tape order a,b,w the path a -> w -> b leaves and re-enters [0,2).
    edges = ((0, 2), (2, 1))
    assert not mi.is_quotient_convex(0, 2, edges)
    assert not mi.is_quotient_convex(0, 2, {0: (2,), 2: (1,)})
    assert not mi.verify_quotient_acyclic(3, [(0, 2)], edges)
    ops = ("a", "b", "w")
    _reject("INVALID_DAG", _spec(), dag_edges=edges)
    candidate = mi.IntervalCandidate(0, 2, LOCAL, 10, "cycle")
    plan = mi.partition_micro_islands(ops, [candidate], dag_edges=edges)
    assert plan.tier2_ops == ops and plan.rejected == (("cycle", "NON_CONVEX_ISLAND"),)
    _reject("NON_CONVEX_ISLAND", _spec(), dag_edges=edges, all_op_ids=ops)
    _reject("NON_CONVEX_ISLAND", _spec(), dag_edges=((0, 1), (1, 2)), all_op_ids=("a", "w", "b"))
    # Individually convex blocks can still form a cycle together.
    edges = ((0, 2), (3, 1))
    blocks = [(0, 2), (2, 4)]
    assert all(mi.is_quotient_convex(a, b, edges) for a, b in blocks)
    assert not mi.verify_quotient_acyclic(4, blocks, edges)
    with pytest.raises(mi.IslandVerificationError, match="INVALID_DAG"):
        mi.verify_quotient_acyclic(2, [(0, 2)], [(0, 1), (1, 0)])


def test_apple10_limits():
    mi.verify_island_contract(_spec(16_384, 480), APPLE)
    _reject("APPLE10_TG_CAP", _spec(16_385, 240), APPLE)
    _reject("APPLE10_PREEMPTION_CLIFF", _spec(28_752, 320), APPLE)
    _reject("APPLE10_GRID_CAP", _spec(16_384, 481), APPLE)
    _reject("APPLE10_DEVICE_BARRIER", replace(_spec(), device_barriers=(BARRIER,)), APPLE)


@pytest.mark.parametrize("change", [
    dict(nbytes=0), dict(nbytes=65_537), dict(is_bulk_activation=True),
    dict(participants=0), dict(uses_atomic_uint=False),
])
def test_atomic_reduction_handoff(change):
    handoff = mi.CoherentReductionHandoff(0, 65_536, 4)
    mi.verify_island_contract(replace(_spec(), reduction_handoff=handoff), APPLE)
    _reject("INVALID_REDUCTION_HANDOFF",
            replace(_spec(), reduction_handoff=replace(handoff, **change)), APPLE)


@pytest.mark.parametrize("profile,cap", [(L4, 49_152), (MI300X, 32_768), (B300, 231_424)])
def test_smem_caps(profile, cap):
    mi.verify_island_contract(_spec(cap), profile)
    _reject("TG_MEM_CAP", _spec(cap + 1), profile)


def test_tmem_cap():
    mi.verify_island_contract(replace(_spec(), occupancy=replace(OCC, tmem_cols=512)), B300)
    _reject("TMEM_CAP", replace(_spec(), occupancy=replace(OCC, tmem_cols=513)), B300)


@pytest.mark.parametrize("profile,workload,occ,reason", [
    (APPLE, LEAN, OCC, "APPLE10_PLAIN_IO_NONCOHERENT"),
    (mi.b300_mig18_sm103_profile(), LEAN, OCC, "SM103_SMALL_MIG"),
    (replace(B300, pdl_overlap_us=2., raw_barrier_us=1.), LEAN, OCC, "PDL_DOMINATES"),
    (MI300X, replace(LEAN, crosses_xcd=True), OCC, "UNCERTIFIED_PLAIN_IO"),
    (replace(MI300X, has_coherent_plain_device_io=True),
     replace(LEAN, crosses_xcd=True), OCC, "UNCERTIFIED_CROSS_XCD"),
    (replace(L4, has_device_acq_rel=False), LEAN, OCC, "NO_DEVICE_ACQ_REL"),
    (replace(L4, l2_frac=0), LEAN, OCC, "UNKNOWN_L2_BUDGET"),
    (L4, replace(LEAN, weight_bytes=738_328_576), OCC, "WEIGHTS_EXCEED_L2"),
    (L4, replace(LEAN, other_live_l2_bytes=L4.l2_bytes), OCC, "LIVE_SET_EXCEEDS_L2"),
    (L4, replace(LEAN, batch=9), OCC, "BATCH_CROSSOVER"),
    (L4, replace(LEAN, batch=4), OCC, "SM89_BATCH_CROSSOVER"),
    (L4, LEAN, replace(OCC, certified=False), "UNCERTIFIED_BINARY"),
    (L4, LEAN, replace(OCC, lmem_spill_load_bytes=4), "SPILL"),
    (L4, LEAN, replace(OCC, lmem_spill_store_bytes=4), "SPILL"),
    (L4, LEAN, replace(OCC, active_blk_per_core=1), "OCCUPANCY"),
    (L4, replace(LEAN, cooperative_dispatch=False), OCC, "NO_RESIDENT_PROGRESS"),
    (replace(L4, progress_certified=False), LEAN, OCC, "NO_RESIDENT_PROGRESS"),
    (L4, replace(LEAN, grid_tgs=581), OCC, "GRID_EXCEEDS_RESIDENCY"),
    (L4, replace(LEAN, baseline_us=100., persistent_us=97.), OCC, "INSUFFICIENT_SAVING"),
    (L4, replace(LEAN, noise_us=9.), OCC, "INSUFFICIENT_SAVING"),
    (L4, replace(LEAN, delta_t_sync_us=1., num_boundaries=4), OCC, "UNIFIED_INEQUALITY_NEGATIVE"),
    (L4, replace(LEAN, baseline_us=float("nan")), OCC, "INVALID_INPUT"),
    (L4, replace(LEAN, predicted_b_star=float("inf")), OCC, "INVALID_INPUT"),
    (L4, replace(LEAN, m_io_us_per_batch=-1.), OCC, "INVALID_INPUT"),
    (L4, LEAN, replace(OCC, regs_per_thread=None), "INVALID_INPUT"),
    (replace(L4, l2_bytes=-1), LEAN, OCC, "INVALID_INPUT"),
])
def test_admission_gate(profile, workload, occ, reason):
    assert mi.can_emit_tier3_persistent(profile, workload, occ) == (False, reason)


@pytest.mark.parametrize("batch", [2, 3, 4])
def test_sm89_measured_batch_limit(batch):
    w = replace(LEAN, batch=batch)
    if batch < 4:
        assert mi.can_emit_tier3_persistent(L4, w, OCC) == (False, "SM89_BATCH_NOT_CERTIFIED")
    assert mi.can_emit_tier3_persistent(L4, w, OCC, allow_measured_override=True)[0] == (batch < 4)


def test_measured_lean_comparison():
    w = replace(LEAN, delta_t_sync_us=1.38, delta_t_grid_us=4.8,
                m_io_us_per_batch=0., num_boundaries=32)
    assert mi.can_emit_tier3_persistent(L4, w, OCC) == (False, "UNIFIED_INEQUALITY_NEGATIVE")
    assert mi.can_emit_tier3_persistent(L4, w, OCC, allow_measured_override=True) == (
        True, "CERTIFIED")
    assert mi.can_emit_tier3_persistent(
        L4, replace(w, persistent_us=99.), OCC, allow_measured_override=True
    ) == (False, "INSUFFICIENT_SAVING")


def test_allocation_union_and_war_proof():
    slots = [[(0, 32), (1, 96)], [(2, 64)], [(3, 128)]]
    allocs, peak = mi.build_smem_union_allocations(slots)
    assert peak == mi.compute_smem_union_bytes((128, 64, 128), (0, 1)) == 128
    assert [a.offset for a in allocs] == [0, 32, 0, 0]
    assert allocs[2].requires_war_barrier and allocs[2].war_barrier_after_stage == 0
    assert allocs[3].requires_war_barrier and allocs[3].war_barrier_after_stage == 1
    spec = replace(_spec(128), smem_allocations=allocs, local_barriers=(0, 1))
    mi.verify_island_contract(spec, L4)
    _reject("MISSING_WAR_BARRIER", replace(spec, local_barriers=(1,)))
    _reject("MISSING_WAR_BARRIER", replace(
        spec, smem_allocations=allocs[:-1] + (replace(allocs[-1], war_barrier_after_stage=None),)))
    _reject("SMEM_OVERFLOW", replace(_spec(127), smem_allocations=allocs))
    # Omit all reuse annotations and deliberately reverse allocation order.
    early = mi.SmemUnionAllocation(0, 8, 64, 0, 2)
    late = mi.SmemUnionAllocation(1, 0, 16, 3, 4)
    spec = replace(spec, smem_allocations=(late, early), local_barriers=(0, 3))
    _reject("MISSING_WAR_BARRIER", spec)
    mi.verify_island_contract(replace(spec, local_barriers=(1,)), L4)
    _reject("LIVE_SMEM_ALIAS", replace(spec, smem_allocations=(early, replace(late, start_stage=1))))


@pytest.mark.parametrize("write_a,write_b", [(True, False), (False, True), (True, True)])
def test_affine_tile_ownership(write_a, write_b):
    a = mi.TileAccess("a", 0, 0, 16, 16, 4, write_a)
    b = mi.TileAccess("b", 0, 0, 16, 16, 4, write_b, (0, 1, 2, 3))
    spec = replace(_spec(), tile_accesses=(a, b))
    mi.verify_island_contract(spec, L4)
    for unsafe in (replace(b, owner_wg_map=(1, 0, 2, 3)), replace(b, offset=1),
                   replace(b, stride=32)):
        _reject("CROSS_WG_HAZARD", replace(spec, tile_accesses=(a, unsafe)))


def test_tile_owner_bounds_and_read_only_aliases():
    read = mi.TileAccess("a", 0, 0, 16, 0, 2, False)
    spec = replace(_spec(grid=2), tile_accesses=(read,))
    mi.verify_island_contract(spec, L4)
    for owners in ((0,), (0, 2), (0, -1), (0, float("nan"))):
        bad = replace(read, owner_wg_map=owners)
        _reject("INVALID_TILE_OWNER", replace(spec, tile_accesses=(bad,)))
    _reject("CROSS_WG_HAZARD", replace(spec, tile_accesses=(replace(read, is_write=True),)))


def test_resource_accounting_and_predicted_occupancy():
    spec = replace(_spec(96), occupancy=replace(OCC, static_smem_bytes=32, dynamic_smem_bytes=64))
    p = load_fusion_cost_profile(SYNTHETIC_M5U_PROFILE)
    fp = KernelFootprint(88, 128, 96, 32, 0, 0, 0, 0., False)
    spec = replace(spec, footprint=fp)
    mi.verify_island_contract(spec, APPLE, cost_profile=p)
    _reject("OCCUPANCY", spec, APPLE, cost_profile=replace(p, max_threads_per_core=128))
    _reject("REG_OVERFLOW", spec, APPLE, cost_profile=replace(p, max_regs_per_thread=39))
    _reject("REG_OVERFLOW", replace(spec, max_live_regs=31))
    _reject("SMEM_MISMATCH", replace(spec, tg_mem_bytes=95))
    _reject("TIER1_DEVICE_BARRIER", replace(spec, device_barriers=(BARRIER,)))
    _reject("SPILL", replace(_spec(), occupancy=replace(OCC, lmem_spill_load_bytes=1)))
    _reject("OCCUPANCY", replace(_spec(), occupancy=replace(OCC, active_blk_per_core=1)))
    _reject("UNCERTIFIED_BINARY", replace(_spec(), occupancy=replace(OCC, certified=False)))
    _reject("INVALID_INPUT", replace(spec, footprint=replace(fp, flops=float("nan"))))
    _reject("INVALID_INPUT", replace(spec, grid=(1, 0, 1)))
    _reject("INVALID_INPUT", replace(spec, op_ids=()))
    _reject("INVALID_INPUT", replace(spec, threads=(-1, 1, 1)))
    _reject("INVALID_INPUT", replace(spec, stop_epoch=spec.first_epoch))


def test_resident_progress_and_fabric():
    mi.verify_island_contract(POOL, L4)
    main = MemoryTier("dram", 0, "main", "device_main", 1024, 1024, 1., 1., 1.)
    engine = EngineNode("gpu", "gpu", 1, 58, True, Scope.DEVICE, Scope.TG)
    fabric = ResourceFabricGraph("test", (main,), (engine,), SharedBus("bus", 1.))
    assert mi.can_emit_tier3_persistent(L4, LEAN, OCC, engine_node=engine) == (
        False, "NO_RESIDENT_PROGRESS")
    _reject("FORWARD_PROGRESS_FAILED", POOL, fabric=fabric)
    _reject("FORWARD_PROGRESS_FAILED", replace(POOL, engine_id="unknown"), fabric=fabric)
    good = replace(engine, forward_progress_scope=Scope.DEVICE)
    mi.verify_island_contract(POOL, L4, fabric=replace(fabric, engines=(good,)))
    host = replace(fabric, engines=(replace(good, kind="pool"),))
    for spec in (POOL, _spec()):
        _reject("INCOMPATIBLE_ENGINE", spec, fabric=host)
    _reject("FORWARD_PROGRESS_FAILED", replace(_spec(), engine_id="unknown"), fabric=fabric)
    _reject("GRID_EXCEEDS_RESIDENCY", replace(POOL, grid=(83, 7, 1)))
    _reject("GRID_MISMATCH", replace(POOL, grid=(87, 1, 1)))
    _reject("MISSING_WORKLOAD", replace(POOL, workload=None))


@pytest.mark.parametrize("second", [
    replace(BARRIER, generation=1), replace(BARRIER, generation=0),
    replace(BARRIER, generation=float("inf")), replace(BARRIER, generation=2, waits_for_generation=2),
    replace(BARRIER, generation=2, after_stage=0),
])
def test_generation_order(second):
    first = replace(BARRIER, after_stage=1)
    _reject("CYCLIC_BARRIER_GENERATION", replace(POOL, device_barriers=(first, second)))


@pytest.mark.parametrize("bad", [
    replace(RING, reset_parity_on_tile=True), replace(RING, release_on_exit=False),
    replace(RING, dup_arrive=True),
    replace(RING, roles=(RingRole("producer"), RingRole("a", ("b",)), RingRole("b", ("a",)))),
])
def test_ring_credit_counterexamples(bad):
    _reject("RING_CREDIT_VIOLATION", replace(POOL, rings=(RING, bad)))


def test_coalesced_device_barrier_checks():
    spec = replace(POOL, tier=mi.MicroIslandTier.TIER2_COALESCED)
    mi.verify_island_contract(spec, L4)
    _reject("NESTED_WAIT", replace(spec, nested_wait=True))
    nested = replace(BARRIER, holds_prior_credit=True, waits_on_other_team=True)
    _reject("NESTED_WAIT", replace(spec, device_barriers=(nested,)))
    _reject("INVALID_INPUT", replace(spec, device_barriers=(replace(BARRIER, participants=89),)))


def test_exit_epoch_is_independent_of_grid_owner():
    tape = _build((_epoch(0, _op("a")), _epoch(1, _op("b", access=READ)), _epoch(2, _op("c"))))
    spec = replace(POOL, source_digest=tape.plan_digest, exit_owner=87)
    for contract in (spec, replace(spec, exit_epoch=2)):
        mi.verify_island_contract(contract, L4)
        schedule = bc.coalesce_boundaries(tape, (contract,))
        assert bc.verify_coalesced_boundaries(tape, schedule)["enclosed_edges"] == 1
    bad = replace(spec, exit_epoch=1)
    _reject("INVALID_EXIT_EPOCH", bad)
    with pytest.raises(ValueError, match="successor"):
        bc.coalesce_boundaries(tape, (bad,))


def test_nested_wait_and_exit_owner():
    _reject("NESTED_WAIT", replace(POOL, nested_wait=True))
    nested = replace(BARRIER, holds_prior_credit=True, waits_on_other_team=True)
    _reject("NESTED_WAIT", replace(POOL, device_barriers=(nested,)))
    for count, owner in ((0, 0), (2, 0), (1, -1), (1, 88)):
        _reject("INVALID_EXIT_OWNER", replace(POOL, exit_owner_count=count, exit_owner=owner))


def test_micro_island_import_isolation():
    tree = ast.parse(Path(mi.__file__).read_text())
    for line, target in _imports(tree, "selkie.lower"):
        root = target.partition(".")[0]
        assert root in sys.stdlib_module_names | {"numpy", "selkie"}, (line, target)
        if root == "selkie":
            assert _layer(target) <= 3, (line, target)
