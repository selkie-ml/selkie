"""Route accounting and verified TPU launch geometry without a device."""
from dataclasses import replace
from math import comb, isfinite
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from selkie.segmented_work import SegmentedWorkPrices, WorkDomain, capacity_tiles, plan_segmented_work


def _compositions(total, bins):
    if bins == 1:
        yield (total,)
        return
    for i in range(total + 1):
        for tail in _compositions(total - i, bins - 1):
            yield (i, *tail)


def test_supremum_is_attained():
    for routes in range(20):
        for experts in range(1, 5):
            histograms = tuple(_compositions(routes, experts))
            for tile in (1, 2, 3, 8, 16):
                maximum = max(sum((c + tile - 1) // tile for c in counts) for counts in histograms)
                assert capacity_tiles(routes, experts, tile) == maximum
    assert capacity_tiles(10, 0, 8) == capacity_tiles(0, 5, 8) == 0
    assert capacity_tiles(66, 64, 8) == capacity_tiles(64, 64, 8) == 64


@pytest.mark.parametrize("counts", [(), (0, 0, 0), (66, 0, 0), (22, 22, 22), (1, 1, 64)])
def test_histograms_keep_static_capacity(counts):
    r, e = sum(counts), len(counts)
    static = plan_segmented_work(r, e, 2, supported_tiles=(8,))
    plan = plan_segmented_work(r, e, 2, counts=counts, supported_tiles=(8,))
    assert plan.capacity_tiles == static.capacity_tiles
    assert plan.capacity_rows == static.capacity_rows == 8 * plan.capacity_tiles
    assert plan.expected_tiles == sum((c + 7) // 8 for c in counts)
    assert plan.expected_issued_rows == 8 * plan.expected_tiles <= plan.capacity_rows
    assert plan.work_domain == WorkDomain(r, int(plan.expected_issued_rows), plan.capacity_rows,
                                          0, 0, 2, True)


def test_uniform_occupancy_and_prices():
    for r, e in ((0, 4), (1, 1), (100, 1), (66, 64), (128, 2), (1000, 30)):
        plan = plan_segmented_work(r, e, 2, supported_tiles=(8,))
        numerator = sum(comb(r, i) * (e-1)**(r-i) * ((i+7)//8) for i in range(r+1))
        assert plan.expected_tiles == pytest.approx(e * numerator / e**r)
    assert [plan_segmented_work(r, 64, 2).tile_m for r in (64, 66, 4096, 16384, 65536)] == [
        8, 8, 16, 32, 64]
    dense = plan_segmented_work(100_000, 2, 1)
    assert isfinite(dense.expected_tiles) and 100_000 <= dense.expected_issued_rows <= dense.capacity_rows
    expensive = SegmentedWorkPrices(tile_overhead=1000)
    assert plan_segmented_work(128, 1, 1, prices=expensive).tile_m == 64
    zero = SegmentedWorkPrices(0, 0, 0, 0)
    assert plan_segmented_work(128, 1, 1, prices=zero, supported_tiles=(64, 16, 8)).tile_m == 8


def test_stable_permutation_and_weighted_inverse():
    ids = [2, 1, 2, 0, 2, 2]
    plan = plan_segmented_work(6, 4, 2, route_ids=ids)
    assert plan.counts == plan.lengths == (1, 1, 4, 0)
    assert plan.offsets == (0, 1, 2, 6) and plan.active_segments == (0, 1, 2)
    assert plan.permutation == (3, 1, 0, 2, 4, 5)
    assert plan.inverse_permutation == (2, 1, 3, 0, 4, 5)
    values = [(i//2 + 1) * (expert + 2) for i, expert in enumerate(ids)]
    sorted_values = [values[i] for i in plan.permutation]
    restored = [sorted_values[i] for i in plan.inverse_permutation]
    assert restored == values
    assert [0.25*a + 0.75*b for a, b in zip(restored[::2], restored[1::2])] == [3.25, 5., 12.]
    resident = plan_segmented_work(6, 4, 2, route_ids=ids, mode="resident")
    assert resident.mode == "resident" and resident.permutation == plan.permutation


def test_packed_chunk_boundaries():
    counts = (0, 65, 128, 9, 1)
    plan = plan_segmented_work(sum(counts), len(counts), 1, mode="packed_chunks", counts=counts)
    assert plan.chunk_rows == 64 and plan.tile_m == 8
    assert plan.chunk_experts == (1, 1, 2, 2, 3, 4)
    assert plan.lengths == (64, 8, 64, 64, 16, 8)
    assert plan.offsets == (0, 64, 72, 136, 200, 216)
    assert plan.expected_issued_rows == sum(plan.lengths) <= plan.capacity_rows


@pytest.mark.parametrize("kwargs", [
    dict(counts=(-1, 3)), dict(counts=(0, 1)), dict(counts=(2,)), dict(counts=(1., 1.)),
    dict(route_ids=(0,)), dict(route_ids=(0, 2)), dict(route_ids=(-1, 0)),
    dict(route_ids=(0, 0), counts=(1, 1)), dict(supported_tiles=()), dict(supported_tiles=(0,)),
    dict(supported_tiles=(7,)), dict(supported_tiles=(8.0,)), dict(mode="unknown"),
])
def test_invalid_metadata(kwargs):
    with pytest.raises(ValueError):
        plan_segmented_work(2, 2, 1, **kwargs)


def _lower(routes):
    from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
    from selkie.models import sparse_decoder
    from selkie.target import TPU_HARDWARE_PROFILES

    profile = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
    model = sparse_decoder(tiny=True, experts=64, max_batch=routes//2, max_verify_m=1)
    plan = lower_tpu_execution_plan(model, profile)
    verify_tpu_execution_plan(plan, profile)
    return plan, profile


def test_tpu_scratch_across_route_boundary():
    sizes = []
    for routes in (64, 66):
        plan, _ = _lower(routes)
        launches = [launch for launch in plan.launches if launch.family == "ragged_gmm_moe"]
        assert launches
        for launch in launches:
            assert launch.schedule.tile_m == 8 and launch.grid[0] == 64
            assert launch.schedule.tile_m * launch.grid[0] == 512
        sizes.append(plan.scratch_bytes)
    assert sizes == [836608, 838168]
    assert sizes[1] <= min(900_000, 1.10 * sizes[0])


def test_verified_tile_binding(monkeypatch):
    from selkie.backends.tpu_pallas import emit, stage_remote
    from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
    from selkie.weight_residency import WorkDomain as WeightDomain

    assert WeightDomain is WorkDomain
    root = Path(__file__).resolve().parents[2]
    assert "selkie/segmented_work.py" in stage_remote.collect_selkie_allowlist(root)
    plan, profile = _lower(66)
    model = plan.portable.model
    choices = list(plan.portable.choices)
    i = next(i for i, op in enumerate(model.ops) if op.op.value == "GroupedMoE")
    choices[i] = replace(choices[i], tile_m=16)
    explicit = lower_tpu_execution_plan(model, profile, tuple(choices))
    verify_tpu_execution_plan(explicit, profile)
    launch = next(l for l in explicit.launches if l.family == "ragged_gmm_moe")
    assert launch.schedule.tile_m == 16
    choices[i] = replace(choices[i], tile_m=24)
    with pytest.raises(ValueError, match="tile_m"):
        lower_tpu_execution_plan(model, profile, tuple(choices))

    # Exercise the actual launch binder in CPU-only environments without JAX.
    def kernel(*, tile_m, arch, interpret):
        return tile_m, arch, interpret

    monkeypatch.setitem(sys.modules, "selkie.backends.tpu_pallas.kernels.primitives",
                        SimpleNamespace(tile_size=lambda arch: 256))
    monkeypatch.setattr(emit, "_kernels", lambda: {"ragged_gmm_moe": kernel})
    bound = emit.emit(launch)
    assert bound() == (16, "v6e", False)
    with pytest.raises(ValueError, match="tile_m"):
        emit.emit(launch, tile_m=8)
    with pytest.raises(ValueError, match="tile_m"):
        bound(tile_m=8)


def test_raw_pallas_route_positions_and_tile_override(monkeypatch):
    pytest.importorskip("jax")
    import numpy as np
    from selkie.backends.tpu_pallas.kernels import ragged_gmm_moe as moe

    packed = moe.PackedTpuMoeWeights("bf16", "v6e", 256, 256, (64, 256, 128), None)
    with pytest.raises(ValueError, match="packed MoE"):
        moe.ragged_gmm_moe(None, packed, None, None, tile_m=8)

    x = np.arange(33, dtype=np.float32)[:, None]
    weights = np.ones((64, 1, 1), dtype=np.float32)
    probs = np.full((33, 2), .5, dtype=np.float32)
    ids = (np.arange(66, dtype=np.int32) % 64).reshape(33, 2)
    observed = []

    def project(routed, weights, active, rows, *args, pipeline_dma):
        assert pipeline_dma
        observed.append((rows, active.size, routed.shape[0]))
        return routed

    monkeypatch.setattr(moe, "_project", project)
    for tile in (None, 16):
        result = moe.ragged_gmm_moe(x, weights, ids, probs, codec="bf16", tile_m=tile)
        np.testing.assert_array_equal(result, x)
    assert observed == [(8, 64, 512), (16, 64, 1024)]
    for tile in (0, 7, 24, 128, 8.0):
        with pytest.raises(ValueError, match="tile_m"):
            moe.ragged_gmm_moe(x, weights, ids, probs, codec="bf16", tile_m=tile)
    for flat in (ids.ravel(), np.zeros(66, dtype=np.int32), np.array([0]*63 + [1, 2, 3])):
        active, positions = moe._routes(flat, 64, 8)
        assert active.size == 64 and np.unique(positions).size == 66
        np.testing.assert_array_equal(active[positions//8], flat)
