"""CPU checks for static expert compaction, cleanup and ordered projection."""
from dataclasses import asdict, fields, replace
from hashlib import sha256
from itertools import product
from pathlib import Path
import pickle
import re

import numpy as np
import pytest

from selkie.contracts import VerificationError
from selkie.ir import AccessMode
from selkie.lower import compact_tiles as ct, execution_plan as ep
from selkie.lower.execution_ir import RuntimeOwners
from selkie.lower.fusion_cost import load_fusion_cost_profile, load_fusion_cost_profile_from_table
from selkie.target import nvidia_profile_from_table
from . import test_execution_plan as legacy


ROOT = Path(__file__).resolve().parents[1]
MI = load_fusion_cost_profile_from_table(ROOT / "tables" / "amd_gfx942_mi300x.json")


def test_capacity_witness():
    plan = ct.plan_tiles(512, 128, 8)
    assert tuple(f.name for f in fields(plan)) == ("rows", "E", "K", "bm", "cut", "runs")
    assert plan.route_capacity == 4096 and plan.small_runs_max == plan.runs == 128
    assert plan.n_large_max == ct.max_large_tiles(4096, 128, 16, 8) == 376
    experts = np.repeat(np.arange(128), [17] * 120 + [257] * 8)
    routes = ct.compact_and_partition_routes(experts, 4096, 128, 8)
    assert routes.header == (128, 0, 376, 4096, 0, 1)
    assert routes.large_tiles[:, 2].sum() == 4096
    assert routes.large_tiles.dtype == np.uint32 and routes.large_tiles.strides == (12, 4)
    assert tuple(routes.large_tiles[-1]) == (127, 256, 1)
    tape, wipe = ct.build_tile_tape(plan)
    ct.verify(plan, tape, wipe_contract=wipe)


@pytest.mark.parametrize("bm,cut", list(product((16, 32), (4, 6, 8))))
def test_capacity_and_boundaries(bm, cut):
    for counts in product((0, 1, cut - 1, cut, cut + 1, bm - 1, bm, bm + 1, 2 * bm + 1), repeat=3):
        r = sum(counts)
        u = ct.max_small_runs(3, r)
        capacity = ct.max_large_tiles(r, 3, bm, cut)
        actual = sum((n + bm - 1) // bm for n in counts if n > cut)
        assert actual <= capacity <= u + (r - u) // bm
    sizes = [cut - 1, cut, cut + 1, bm - 1, bm, bm + 1]
    ids = np.repeat(np.arange(6), sizes)
    np.random.default_rng(3).shuffle(ids)
    routes = ct.compact_and_partition_routes(ids, len(ids), 6, 1, bm, cut)
    np.testing.assert_array_equal(routes.small_runs, [0, 1])
    np.testing.assert_array_equal(routes.large_tiles, [
        (2, 0, cut + 1), (3, 0, bm - 1), (4, 0, bm), (5, 0, bm), (5, bm, 1)])
    np.testing.assert_array_equal(routes.run_lengths, sizes)
    np.testing.assert_array_equal(routes.sorted_routes, np.argsort(ids, kind="stable"))
    np.testing.assert_array_equal(routes.inverse_perm[routes.sorted_routes], np.arange(len(ids)))
    _check_projection(ids[:, None], 6, bm=bm, cut=cut)


def _dense(x, weights, ids, scales, active):
    out = np.zeros((len(x), weights.shape[-1]), np.float64)
    for i in range(active):
        for rank, expert in enumerate(ids[i]):
            out[i] += (x[i].astype(np.float64) @ weights[expert]) * float(scales[i, rank])
    return out


def _check_projection(ids, E, *, active=None, scratch=None, **kwargs):
    rows, k = ids.shape
    active = rows if active is None else active
    rng = np.random.default_rng(15)
    # Dyadic inputs keep the reference exactly representable in FP32.
    x = rng.integers(-6, 7, (rows, 5)).astype(np.float32)
    weights = rng.integers(-6, 7, (E, 5, 7)).astype(np.float32)
    scales = rng.integers(1, 8, ids.shape).astype(np.float32) / 8
    x[active:] = scales[active:] = np.nan
    if scratch is None:
        plan = ct.plan_tiles(rows, E, k, profile=MI, **kwargs)
        scratch = np.empty(ct.CompactedTileTable.from_plan(plan, 7).nbytes, np.uint8)
        scratch.view(np.float32).fill(np.nan)
    result, state = ct.execute_compacted_moe_ref(
        x, weights, ids, scales, active_rows=active, E=E, K=k, scratch=scratch, **kwargs)
    assert result.dtype == np.float32 and np.isfinite(result).all()
    assert state.wiped and not scratch.any() and np.isfinite(state.projected).all()
    assert not state.projected[active * k:].any() and not result[active:].any()
    np.testing.assert_array_equal(result, _dense(x, weights, ids, scales, active))
    return state.partition


@pytest.mark.parametrize("skew", [False, True])
def test_poisoned_full_and_skew(skew):
    ids = np.arange(512).reshape(64, 8) % (8 if skew else 256)
    routes = _check_projection(ids, 256)
    if skew:
        assert routes.header == (8, 0, 32, 512, 0, 1)
        assert np.all(routes.run_lengths == 64)
    else:
        assert routes.header == (256, 256, 0, 512, 1, 0)
        assert np.all(routes.run_lengths == 2)


@pytest.mark.parametrize("active", [0, 1])
def test_empty_and_single(active):
    ids = np.full((8, 8), -1)
    ids[:active] = np.arange(8)
    routes = _check_projection(ids, 16, active=active)
    assert routes.header == (8 * active, 8 * active, 0, 8 * active, active, 0)
    assert not routes.inverse_perm[8 * active:].any()
    assert not ct.compact_and_partition_routes([], 0, 8, 8).large_tiles.size


def test_reuse_smaller_top_k_and_inactive_tail():
    rows = 64 * 8
    table = ct.CompactedTileTable.from_plan(ct.plan_tiles(rows, 128, 8), 7)
    arena = np.empty(table.nbytes, np.uint8)
    arena.view(np.float32).fill(1e3)
    ids = np.arange(rows * 8).reshape(rows, 8) % 128
    out, state = ct.execute_compacted_moe_ref(
        np.full((rows, 1), 1e3), np.ones((128, 1, 7)), ids, np.ones_like(ids),
        active_rows=rows, E=128, K=8, scratch=arena)
    assert np.all(state.projected == 1e3) and np.all(out == 8e3)
    assert not arena.view(np.uint64).any()
    ids = np.full((rows, 4), 1000)
    ids[0] = [5, 2, 1, 0]
    routes = _check_projection(ids, 128, active=1, scratch=arena)
    assert routes.header == (4, 4, 0, 4, 1, 0)
    assert not arena.view(np.uint64).any()


def test_shuffled_straddling_replays():
    rng = np.random.default_rng(10)
    ids = np.column_stack((np.zeros(64, int), np.ones(64, int),
                           2 + np.arange(64) % 16, 18 + np.arange(64) % 16))
    routes = _check_projection(ids, 34)
    assert routes.header == (34, 32, 8, 256, 1, 1)
    x = rng.normal(size=(64, 11)).astype(np.float32)
    weights = rng.normal(size=(34, 11, 6)).astype(np.float32)
    scales = rng.normal(size=ids.shape).astype(np.float32)
    schedules = {tuple(rng.permutation(40)) for _ in range(20)}
    assert len(schedules) == 20
    results = set()
    for schedule in schedules:
        out, state = ct.execute_compacted_moe_ref(x, weights, ids, scales, active_rows=64,
                                                   E=34, K=4, tile_schedule=schedule)
        assert state.wiped
        results.add(out.tobytes())
    assert len(results) == 1
    np.testing.assert_allclose(out, _dense(x, weights, ids, scales, 64), atol=4e-6, rtol=1e-5)
    for bad in ([0] * 40, range(39), range(1, 41), np.arange(40, dtype=float)):
        with pytest.raises(VerificationError):
            ct.execute_compacted_moe_ref(x, weights, ids, scales, active_rows=64, E=34, K=4,
                                         tile_schedule=bad)


def test_uniform_gate_keeps_stock_digest():
    stock = legacy._build(legacy._epoch(0, legacy.OUTPUT))
    digest = "a7ed0cd3a692297d425584032573df56fde85a8e7f73a70331e386fe6d7411bf"
    assert ep.compute_plan_digest(stock) == digest
    dead = ct.uniform_dead_expert_fraction(128, 8, 64)
    assert dead == (1 - 8 / 128) ** 64 == 0.01607539635095263
    assert ct.uniform_dead_expert_fraction(8, 9, 64) == 0.
    assert MI.dram_read_gbs == pytest.approx(4524.8665)
    all_weights = 128 * 2506752 / (1000 * MI.dram_read_gbs)
    assert round(all_weights, 3) == 70.911 and dead * all_weights < 2
    # The sampled workload used a rounded mean of 126.03 live experts.
    assert all_weights * (126.03 / 128) + 2 == pytest.approx(71.822, abs=.003)
    assert round(70.911 / 71.822, 3) == .987
    assert round(ct.tile_us(ct.plan_tiles(64, 128, 8), None, MI, 2.), 3) == 71.771
    for bm in (16, 32):
        assert ct.select_compacted_tile_plan(64, 1, 128, 8, profile=MI, bm=bm) is None
    assert ep.compute_plan_digest(stock) == digest
    for b in (1, 4, 16):
        plan = ct.select_compacted_tile_plan(b, 1, 128, 8, profile=MI, weight_codec="q4_g64")
        assert plan == ct.plan_tiles(b, 128, 8)
        ct.verify(plan, profile=MI)
        price = ct.tile_us(plan, None, MI, 2.)
        assert ct.select_compacted_tile_plan(b, 1, 128, 8, profile=MI, baseline_us=price) is None
        assert ct.select_compacted_tile_plan(b, 1, 128, 8, profile=MI, baseline_us=price / 2) is None
        assert ct.source_key(plan, "a") != ct.source_key(plan, "b")
        assert ct.source_key(plan) != ct.source_key(replace(plan, cut=4))


@pytest.mark.parametrize("codec,size", [("q4_g64", 2506752), ("bf16", 9437184), ("nvfp4", 2654208)])
def test_actual_codec_and_padded_compute(codec, size, monkeypatch):
    calls = []
    dispatch = ct.select_moe_dispatch

    def trace(*args, **kwargs):
        calls.append(kwargs["weight_codec"])
        return dispatch(*args, **kwargs)

    monkeypatch.setattr(ct, "select_moe_dispatch", trace)
    plan = ct.plan_tiles(32, 8, 2)
    counts = [0, 1, 8, 9, 16, 17, 0, 0]
    assert ct.tile_us(plan, counts, MI, 2., weight_codec=codec) == pytest.approx(
        2. + 5 * size / (1000 * MI.dram_read_gbs) + size / (1000 * MI.l2_gbs))
    slow = replace(MI, vector_tflops=1., matrix_tops=1.)
    assert ct.tile_us(plan, counts, slow, 2., weight_codec=codec) == pytest.approx(
        2. + (9 + 4 * 16) * 2 * 4718592 / 1e6)
    ct.select_compacted_tile_plan(4, 1, 128, 8, profile=MI, weight_codec=codec)
    assert len(calls) >= 3 and set(calls) == {codec}


def test_flattened_profile_preserves_codec_dispatch():
    profile = nvidia_profile_from_table("b300_sm103")
    costs = load_fusion_cost_profile(profile)
    plan = ct.plan_tiles(64, 8, 1)
    counts = [64] + [0] * 7
    assert ct.tile_us(plan, counts, costs, 1.5, weight_codec="nvfp4") == ct.tile_us(
        plan, counts, profile, 1.5, weight_codec="nvfp4")


def test_wider_tile_needs_residency_and_strict_win():
    counts = [64] * 8 + [0] * 120
    cliff = replace(MI, tg_mem_bytes=49152)
    args = (64, 1, 128, 8)
    with pytest.raises(VerificationError):
        ct.plan_tiles(64, 128, 8, 32)
    with pytest.raises(VerificationError, match="residency"):
        ct.plan_tiles(64, 128, 8, 32, profile=cliff)
    best = ct.select_compacted_tile_plan(*args, profile=MI, bm=32, counts=counts)
    assert best.bm == 32
    ct.verify(best, profile=MI)
    with pytest.raises(VerificationError):
        ct.verify(best, profile=cliff)
    assert ct.select_compacted_tile_plan(*args, profile=cliff, bm=32, counts=counts).bm == 16
    assert ct.select_compacted_tile_plan(1, 1, 128, 8, profile=MI, bm=32).bm == 16


@pytest.mark.parametrize("args", [(0, 8, 1), (True, 8, 1), (1, 0, 1), (1, 8, 9),
                                  (2**31, 8, 2), (1, 8, 1, 64), (1, 8, 1, 128),
                                  (1, 8, 1, 8), (1, 8, 1, 16., 8), (1, 8, 1, 16, 5)])
def test_invalid_geometry(args):
    with pytest.raises(VerificationError):
        ct.plan_tiles(*args)


def test_invalid_inputs():
    plan = ct.plan_tiles(4, 2, 1)
    for ids, active in [([-1], 1), ([2], 1), ([1.], 1), ([0], 2), ([1], True)]:
        with pytest.raises(VerificationError):
            ct.compact_and_partition_routes(ids, active, 2, 1)
    for counts in ([0, -1], [5, 0], [1, 4], [0., 2.], [1], [True, False]):
        with pytest.raises(VerificationError):
            ct.tile_us(plan, counts, MI, 2.)
    for cost in (float("nan"), float("inf"), -1, True):
        with pytest.raises(VerificationError):
            ct.tile_us(plan, [1, 1], MI, cost)
    with pytest.raises(VerificationError):
        ct.CompactedTileTable.from_plan(ct.plan_tiles(2**32 - 1, 1, 1), 2**32 - 1)


def test_aligned_table_and_full_cleanup():
    plan = ct.plan_tiles(512, 128, 8)
    table = ct.CompactedTileTable.from_plan(plan, hidden_dim=33, slot_id=9)
    assert table.slot.storage is ep.StorageClass.SCRATCH_TEMP and table.slot.wipe_on_exit
    assert table.slot.align == 128 and table.nbytes % 128 == 0
    end = 0
    for name, words in (("header", 6), ("counts", 128), ("offsets", 129), ("inverse_perm", 4096),
                        ("sorted_routes", 4096), ("run_experts", 128), ("small_runs", 128),
                        ("large_tiles", 376 * 3), ("projected", 4096 * 64)):
        region = getattr(table, name)
        assert region.offset == end and region.offset % 128 == 0
        assert region.nbytes == (words * 4 + 127) // 128 * 128
        end += region.nbytes
    assert end == table.nbytes
    wipe = table.wipe_contract()
    ct.verify(plan, table, wipe_contract=wipe)
    for invalid in (replace(table, offsets=table.offsets._replace(offset=1)),
                    replace(table, counts=table.header),
                    replace(table, slot=replace(table.slot, wipe_on_exit=False)),
                    replace(table, slot=replace(table.slot, storage=ep.StorageClass.EPISODE_RW)),
                    replace(table, slot=replace(table.slot, nbytes=end - 128))):
        with pytest.raises(VerificationError):
            ct.verify(plan, invalid)
    for invalid in (replace(wipe, mil_tmp_wiped=False), replace(wipe, wipe_spans=()),
                    replace(wipe, wipe_spans=((9, 0, end - 128),))):
        with pytest.raises(VerificationError):
            ct.verify(plan, table, wipe_contract=invalid)


def _edited(tape, index, **changes):
    epochs = list(tape.epochs)
    epochs[index] = replace(epochs[index], **changes)
    tape = replace(tape, epochs=tuple(epochs))
    return replace(tape, plan_digest=ep.compute_plan_digest(tape))


def test_invalid_proof_atomic_or_grid():
    plan = ct.plan_tiles(4, 128, 8)
    tape, wipe = ct.build_tile_tape(plan, hidden_dim=7)
    ct.verify(plan, tape, wipe_contract=wipe)
    writers = tape.epochs[1]
    proof, = writers.partition_proofs
    wrong = replace(proof, run_length_owners=(0,) * 32)
    gather, = tape.epochs[2].ops
    bindings = (*gather.bindings[:2], replace(gather.bindings[2], access=AccessMode.ATOMIC_ADD))
    for bad in (_edited(tape, 1, partition_proofs=(wrong,)),
                _edited(tape, 1, partition_proofs=()),
                _edited(tape, 2, ops=(replace(gather, bindings=bindings),)),
                _edited(tape, 2, ops=(replace(gather, grid=(1, 1, 1)),))):
        with pytest.raises(VerificationError):
            ct.verify(plan, bad, wipe_contract=wipe)
    with pytest.raises(VerificationError):
        ct.verify(plan, tape)


def test_serial_counter_guards_are_separate_from_partitioned_writers():
    profile = nvidia_profile_from_table("b300_sm103")
    plan = ct.plan_tiles(1, 128, 8)
    tape, wipe = ct.build_tile_tape(plan, device_conditionals=True, profile=profile)
    ct.verify(plan, tape, profile=profile, wipe_contract=wipe)
    for epoch in tape.epochs[1:3]:
        op, = epoch.ops
        assert not epoch.concurrent and not epoch.partition_proofs
        assert op.conditional.predicate == "device_counter"
        assert op.conditional.trip_count(None) == 1
        assert tape.slots[op.conditional.counter_slot].wipe_on_exit
    guard = replace(op.conditional, predicate="rcb_active_m")
    wrong = _edited(tape, 2, ops=(replace(op, conditional=guard),))
    with pytest.raises(VerificationError):
        ct.verify(plan, wrong, profile=profile, wipe_contract=wipe)


@pytest.mark.parametrize("n,cut", [(8, 8), (1, 16), (16, 16), (17, 16)])
def test_runtime_and_concrete_classification(n, cut):
    slot = ep.BufferSlot(0, "scratch", ep.StorageClass.SCRATCH_TEMP, n * 128)
    owners = tuple(int(i > cut) for i in range(1, n + 1))
    runtime = ep.PartitionProof("runs", 0, 0, n * 128, 128, (0, 1), (),
                                source_op_id="classify", cutoff=cut, run_length_owners=owners)
    witness = replace(runtime, element_owners=(owners[-1],) * n, run_length_owners=(),
                      route_experts=(0,) * n, run_starts=(0,), run_lengths=(n,),
                      run_experts=(0,), inverse_perm=tuple(range(n)))
    for proof in (runtime, witness):
        ep.verify_partition_proof(proof, slot, prior_op_ids={"classify"})
        for bad in (replace(proof, cutoff=0), replace(proof, cutoff=17), replace(proof, nbytes=0)):
            with pytest.raises(VerificationError):
                ep.verify_partition_proof(bad, slot, prior_op_ids={"classify"})


def test_runtime_owners_cutoff_16():
    tape, _ = ct.build_tile_tape(ct.plan_tiles(1, 128, 8))
    kernels = (replace(tape.kernels[0], classify_cutoff=16), *tape.kernels[1:])
    tracker = RuntimeOwners(tape.slots, kernels)
    tracker.step(tape.epochs[0])
    writers = tape.epochs[1]
    proof, = writers.partition_proofs
    pairs = tracker.step(replace(writers, partition_proofs=(replace(proof, cutoff=16),)))
    assert len(pairs) == 1 and next(iter(pairs)).writers == ("small", "large")


def test_conditional_digest_and_repr():
    from . import test_w31_b300_core_ir as cuda_tests

    cond = ep.BoundedConditional("WHILE", 1, 6, 6)
    assert cond.predicate == "rcb_active_m" and "predicate" not in asdict(cond)
    assert repr(cond) == "BoundedConditional(kind='WHILE', first_row=1, max_iters=6, counter_slot=6)"
    assert cond.trip_count(ep.make_rcb(active_M=4, bucket_M=4)) == 3
    assert cond.trip_count(ep.make_rcb()) == 0
    device = replace(cond, predicate="device_counter")
    assert device.trip_count(None) == 6 and asdict(device)["predicate"] == device.predicate
    assert "device_counter" in repr(device)
    for item in (cond, device):
        assert pickle.loads(pickle.dumps(item)) == item
    with pytest.raises(VerificationError):
        ep.BoundedConditional("WHILE", 1, 6, 6, predicate="unknown").trip_count(None)

    def digest(c):
        body = replace(cuda_tests.BODY, conditional=c)
        return cuda_tests._plan(cuda_tests.INIT, body).plan_digest

    assert digest(cond) == "8a8050e6a8ef58e6efc341188163317a09c9a9d3e8fb8c0275b7d70fa560e67e"
    assert digest(device) != digest(cond)


def test_public_vocabulary():
    # Hash the restricted identifiers so the test itself stays public.
    restricted = {"c59fd3d883aee8c7", "538c89ff59cdcfdf", "2492c2a18ce9f3ca",
                  "693b286515bd1dd0", "28d79d50ff515a79", "1b6405d1ef5a8161"}
    for path in (Path(__file__), Path(ct.__file__), ROOT / "lower" / "execution_ir.py"):
        words = set(re.findall("[a-z]+", path.read_text().lower()))
        assert restricted.isdisjoint(sha256(word.encode()).hexdigest()[:16] for word in words)
