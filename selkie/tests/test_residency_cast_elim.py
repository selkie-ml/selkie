"""BF16 publication boundaries and packed decode candidate traffic."""
from dataclasses import replace

import pytest

from selkie.backends.cuda_cute.region_lowering import CudaAdapter
from selkie.lower import dsl
from selkie.lower.plan import kernel_launch_geometry, lower
from selkie.schedule import Schedule
from selkie.tests.test_decode_work import _decode
from selkie.weight_residency import (
    QuantizedResidencyPlanner, WeightResidencyRates, WeightUse, direct_packed,
)


def test_cuda_decode_rounds_once_in_dense_producer():
    result = _decode("cuda", CudaAdapter(), "h100_sm90").executable
    assert sum(r.dispatches for r in result.regions) == 456
    assert sum(r.work.io_accounting.actual_io_bytes for r in result.regions) == 15_290_899_048
    assert not any(s.name.startswith("$acc.") for s in result.plan.slots)
    assert not any(k.entry_name == "selkie_round_bf16" for k in result.plan.kernels)
    producers = [d for d in result.artifacts.values() if d.entry_name == "selkie_dense_bf16_fanout"]
    assert sum(len(d.writes) == 1 for d in producers) == 129
    for d in producers:
        assert not d.workspace and d.tile == (16, 8, 16)
        assert "mma.sync" in d.source and "= __float2bfloat16_rn(c[i]);" in d.source
        if len(d.writes) == 1:
            assert d.native.split_k == 1 and d.native.kernel_name == d.entry_name
            assert (d.grid, d.threads, d.local_bytes) == kernel_launch_geometry("dense", d.native.kernel_shape)
    out = next(r for r in result.regions if r.region_id == "l0.o_proj")
    assert out.work.work_domain.logical_elements == 4096
    assert out.work.work_domain.issued_elements == 16 * 4096
    assert out.work.io_accounting.excess_io_bytes == 0


def test_split_k_rounds_after_fp32_reduction(monkeypatch):
    def split_projection(model, profile, **kwargs):
        split = Schedule(split_k=2, sync_mode="ltw_slab")
        choices = tuple(split if o.op_id == "l0.o_proj" else Schedule() for o in model.ops)
        return lower(model, profile, choices, **kwargs)

    monkeypatch.setattr(dsl, "lower", split_projection)
    result = _decode("cuda", CudaAdapter(), "h100_sm90", layers=1).executable
    region = next(r for r in result.regions if r.region_id == "l0.o_proj")
    partial, reduce, cast = (result.artifacts[k.source_key] for k in region.artifacts)
    assert partial.native.split_k == 2 and "float c[4]" in partial.source
    assert " = c[i];" in partial.source and "__float2bfloat16_rn(c[i])" not in partial.source
    assert reduce.entry_name == "selkie_dense_bf16_split_k_reduce"
    assert "float total = 0;" in reduce.source and "total += partial[z*count + i]" in reduce.source
    assert partial.writes == reduce.reads and reduce.writes == cast.reads
    assert partial.workspace == ((partial.writes[0], 2 * 4096 * 4),)
    assert reduce.workspace == ((reduce.writes[0], 4096 * 4),)
    assert cast.entry_name == "selkie_round_bf16" and cast.writes == region.outputs
    assert "__float2bfloat16_rn(x[j])" in cast.source
    assert region.work.io_accounting.excess_io_bytes == 2 * (2 + 1) * 4096 * 4


def _lm_head(n):
    k = 2048
    use = WeightUse("lm_head", "cuda_cute", "sm90", "q4_g64", "affine", 1, n, k,
                    "decode", 1, "EXACT", 0, 0, 2 * n * k)
    packed = direct_packed("packed", codec=use.codec, layout=use.layout, align_k=64,
                           packed_bytes=n * k // 2, metadata_bytes=n * (k // 64) * 4)
    expanded = replace(packed, mode="transient_expanded", kernel_key="dense", tile_m=16)
    return use, packed, expanded


@pytest.mark.parametrize("n,direct_io,expanded_io", [
    (151936, 175_338_240, 1_419_997_952),
    (248320, 286_565_376, 2_320_802_816),
])
def test_packed_lm_head(n, direct_io, expanded_io):
    use, packed, expanded = _lm_head(n)
    select = QuantizedResidencyPlanner.select
    winner = select(use, (expanded, packed))
    assert winner.mode == "direct_packed"
    for mode in ("direct_packed", "tile_local"):
        choice = select(use, (replace(packed, mode=mode),))
        assert choice.total_io_bytes == direct_io
        assert choice.io_bloat_ratio == 1 and choice.expansion_roundtrip_bytes == 0
    for mode in ("transient_expanded", "persistent_expanded"):
        choice = select(use, (replace(expanded, mode=mode),))
        assert choice.total_io_bytes == expanded_io
        assert choice.expansion_roundtrip_bytes == 4 * n * use.k == expanded_io - direct_io
        assert choice.io_bloat_ratio == expanded_io / direct_io == pytest.approx(8.099, abs=.0005)


def test_calibrated_sustained_crossover_survives_extra_traffic():
    use, packed, expanded = _lm_head(151936)
    rates = WeightResidencyRates(direct_tflops=40, dense_tflops=160, calibrated=True)
    candidates = (expanded, packed)
    select = QuantizedResidencyPlanner.select
    assert select(use, candidates, rates).mode == "direct_packed"
    prefill = replace(use, m=512, phase="prefill")
    assert select(prefill, candidates).mode == "direct_packed"
    winner = select(prefill, candidates, rates)
    assert winner.mode == "transient_expanded" and winner.io_bloat_ratio > 1
    assert winner.reason == "sustained calibrated crossover"
