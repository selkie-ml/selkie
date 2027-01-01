"""Offline hardware planning and validation against held-out CUDA graph timings."""
import ast
from dataclasses import replace
from importlib import import_module
import inspect
import json
import math
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys

import numpy as np
import pytest

import selkie
from selkie import hw_knowledge
from selkie.backends.cuda_cute.cuda_driver import ingest_stage1_receipt
from selkie.hw_knowledge import (
    HardwareKnowledge, detect_cache_knees, detect_emulated_cliff, harmonic_cache_hit_rate,
)
from selkie.lower import hw_solver
from selkie.lower.hw_solver import (
    WorkloadQuery, check_hardware_guardrails, select_attention_splits, select_attention_tiling,
    select_spatial_overlap, solve_hardware_plan,
)
from selkie.lower.sku_planner import (
    nvidia_profile_from_table, plan_general_execution, select_backend_for_profile,
)
from selkie.optimize import plan_for_target
from selkie.sim import SelkieSim, TransformerLayerSpec, apply_metal4_overlay
from selkie.target import (
    DeviceKey, HARDWARE_PROFILES, REFERENCE_TARGET_PROFILES, TPU_HARDWARE_PROFILES, TargetProfile,
)


PROFILES = REFERENCE_TARGET_PROFILES
T4 = PROFILES["tesla_t4_sm75"]
DECODE = WorkloadQuery(M=8, N=2048, K=2304)  # Too few output tiles to fill the GPU.
PREFILL = WorkloadQuery(M=4096, N=4096, K=4096, allowed_dtypes=("fp16", "bf16"))
UNFUSED = WorkloadQuery(M=512, fused_epilogue=False)
PLE = replace(DECODE, static_table_bytes=41_000_000_000)
SPARSE_MOE = TransformerLayerSpec(2304, 8640, 3072, 2304, 9216, 24, 8, 128)
LLAMA = TransformerLayerSpec(4096, 6144, 4096, 4096, 14336, 32, 8, 128)


@pytest.mark.parametrize("field", [
    "cores", "dies", "warp_size", "max_threads", "shared_bytes", "max_vgprs",
    "max_bindings", "ram_bytes", "cache_bytes", "has_pdl",
])
def test_mirrored_hardware_limits(field):
    key_field = field in ("cores", "dies")
    data = T4.to_dict()
    record = data["key"] if key_field else data
    record[field] = True if field == "has_pdl" else record[field] + 1
    changes = {field: record[field]}
    if key_field:
        changes = {"key": replace(T4.key, **changes)}
    with pytest.raises(ValueError, match=field):
        replace(T4, **changes)
    with pytest.raises(ValueError, match=field):
        TargetProfile.from_dict(data)


def test_offline_cuda_import_keeps_auto_on_cpu():
    # Start without the imports or custom probes installed during test collection.
    subprocess.run([sys.executable, "-B", "-c", """
import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import patch
sys.modules["mlx"] = sys.modules["jax"] = None
import selkie.backends.cuda_cute.cuda_driver
from selkie.probe import _DRIVERS
with patch.object(ctypes, "CDLL", side_effect=OSError("no driver")):
    assert not selkie._cuda_available()
    assert selkie.probe("auto").key.backend == "synthetic"
    assert selkie.resolve_profile("auto").key.backend == "synthetic"
    assert "cuda_cute" not in _DRIVERS
count = 0
cu = SimpleNamespace(cuInit=lambda flags: 0,
                     cuDeviceGetCount=lambda out: setattr(out._obj, "value", count))
with patch.object(ctypes, "CDLL", return_value=cu):
    selkie._register_target("auto")
    assert "cuda_cute" not in _DRIVERS
    count = 1
    selkie._register_target("auto")
    assert "cuda_cute" in _DRIVERS
    count = 0
    assert selkie.probe("auto").key.backend == "synthetic"
assert "torch" not in sys.modules
"""], check=True)


def test_general_planning_and_non_apple_optimization(monkeypatch):
    optimizer = import_module("selkie.optimize")
    monkeypatch.setattr(optimizer, "probe", lambda *_: pytest.fail("probed a supplied profile"))
    tpu = PROFILES["tpu_v6e_1"]
    monkeypatch.setattr(optimizer, "_search", lambda *_: pytest.fail("used the Apple overlay"))
    assert selkie.plan_for_target is plan_for_target
    # Native Sparse MoE exceeds the T4 memory budget. Use the same small model on both targets.
    small = selkie.llama3_8b(layers=1, d_model=64, n_heads=2, head_dim=32, kv_heads=1,
                             ffn_dim=128, vocab=96)
    for profile, backend in ((T4, "cuda_cute"), (tpu, "tpu_pallas")):
        assert selkie.plan_for_target(profile, replace(SPARSE_MOE, dtype="int8")).total_ms > 0
        result = selkie.optimize(small, profile)
        assert result.profile == profile and result.best.backend == backend
        assert result.best.gpu_ms_per_tok > 0 and result.best.speculative_m > 0

    spec = selkie.qwen3_30b_a3b(max_len=2048)
    cuda = nvidia_profile_from_table("l4_24gb_sm89")
    assert selkie.optimize(spec, cuda).best.flash_splits == optimizer.load_v4(cuda, spec.name).flash_splits
    # Exercise the probe fallback without auto-calibrating the test host.
    monkeypatch.setattr(optimizer, "_resolve_calibration", lambda target, mode, strict: (target, None))
    monkeypatch.setattr(optimizer, "probe", lambda _: tpu)
    assert optimizer.optimize(spec, "auto").best.backend == "tpu_pallas"


@pytest.mark.parametrize(("name", "canonical", "has_graph"), [
    ("m4_direct", "m4_direct", False),
    ("direct_m4", "m4_direct", False),
    ("hybrid_icb4", "hybrid_icb4", True),
])
def test_metal4_overlay_keeps_reference_sync_and_sensitivity_consistent(name, canonical, has_graph):
    reference = PROFILES["m5_ultra_80c"]
    profile, runtime, overlay = apply_metal4_overlay(reference, runtime=name)
    assert isinstance(runtime, dict) and isinstance(overlay, dict)
    assert runtime == overlay["runtimes"][canonical]
    sync = profile.knowledge.sync
    assert profile.issue_us == sync.issue_us == runtime["issue_us"]
    assert sync.eager_dispatch_us == profile.issue_us
    assert profile.serial_drain_us == sync.serial_drain_us == runtime["drain_us"]
    assert profile.graph_us == sync.graph_launch_us == runtime["graph_us"]
    assert sync.has_graph is has_graph
    assert profile.enc_switch_us == sync.enc_switch_us == 0.
    assert sync == replace(reference.hw.sync, issue_us=profile.issue_us,
                           eager_dispatch_us=profile.issue_us, serial_drain_us=profile.serial_drain_us,
                           enc_switch_us=0., graph_launch_us=profile.graph_us, has_graph=has_graph)
    sim = SelkieSim(reference, runtime=name)
    assert sim.runtime == canonical and sim.profile == profile
    values = sim.sensitivity(8, 2048, "greedy", 2.)
    assert values["serial_drain_us"]["baseline"] == sync.serial_drain_us


def test_command_buffer_mode_uses_calibrated_timings():
    from selkie.backends.metal4 import select_metal4_mode

    profile = PROFILES["m5_ultra_80c"]
    sync = profile.hw.sync
    assert sync.supports_indirect_cb
    assert (sync.direct_encode_us_per_op, sync.indirect_encode_us_per_op) == (.29, .055)
    assert (sync.indirect_gpu_delta_us_per_op, sync.indirect_gpu_delta_us_per_segment) == (.73, 3.3)
    plan = selkie.select_command_buffer_mode(profile, n_ops=100, n_segments=2)
    assert plan.mode == "direct"
    assert plan.delta_gpu_us == pytest.approx(79.6)
    assert plan.delta_cpu_unhidden_us == pytest.approx(23.5)
    assert select_metal4_mode(profile, n_ops=100, n_segments=2) == "direct_m4"


def test_legacy_sync_record_defaults_to_uncalibrated_direct_mode():
    sync = PROFILES["m5_ultra_80c"].hw.sync
    data = sync.to_dict()
    defaults = dict(supports_indirect_cb=False, direct_encode_us_per_op=0.,
                    indirect_encode_us_per_op=0., indirect_gpu_delta_us_per_op=0.,
                    indirect_gpu_delta_us_per_war_barrier=0., indirect_gpu_delta_us_per_raw_barrier=0.,
                    indirect_gpu_delta_us_per_segment=0., direct_host_delta_us=0.)
    for field in defaults:
        del data[field]
    assert type(sync).from_dict(data) == replace(sync, **defaults)


@pytest.mark.parametrize("m,groups", [(1, 2), (4, 4), (8, 4)])
def test_decode_command_buffer_mode_and_group_cap(m, groups):
    profile = PROFILES["m5_ultra_80c"]
    query = replace(DECODE, M=m)
    assert solve_hardware_plan(profile, query).simdgroups == groups
    counts = dict(n_ops=query.ops_per_layer * query.layers, n_segments=1)
    direct = selkie.select_command_buffer_mode(profile, **counts)
    assert direct.mode == "direct"
    assert selkie.select_command_buffer_mode(profile.hw, **counts) == direct


def test_attention_splits_compare_fold_and_extra_occupancy():
    profile = PROFILES["m5_ultra_80c"]
    hw = profile.hw
    args = dict(kv_heads=8, m=1, seq_len=2048)
    assert select_attention_splits(profile, **args) == select_attention_splits(hw, **args) == 2
    assert select_attention_splits(hw, **args, has_sram_fold=False) == 10
    # Both histories fit. More cache traffic or a cheaper merge favors the wider wave.
    assert select_attention_splits(hw, **dict(args, seq_len=4096)) == 10
    cheap = replace(hw, sync=replace(hw.sync, serial_drain_us=0.))
    assert select_attention_splits(cheap, **args) == 10
    # For a very short history, the partials alone exceed the occupancy gain.
    assert select_attention_splits(cheap, **dict(args, seq_len=1)) == 2
    footprint = 8 * 2048 * 256
    assert select_attention_splits(_change_level(hw, "hw_cache", full_hit_bytes=footprint), **args) == 2
    assert select_attention_splits(_change_level(hw, "hw_cache", full_hit_bytes=footprint-1), **args) == 10
    assert select_attention_splits(PROFILES["tpu_v6e_1"], **args) == 1


@pytest.mark.parametrize("heads,m,tile_m,expected", [
    (1, 1, 1, 16), (8, 4, 0, 3), (8, 8, 1, 2), (8, 9, 4, 4), (80, 8, 1, 1),
])
def test_attention_splits_fill_one_wave(heads, m, tile_m, expected):
    hw = PROFILES["m5_ultra_80c"].hw
    assert select_attention_splits(hw, kv_heads=heads, m=m, tile_m=tile_m,
                                   seq_len=512, has_sram_fold=False) == expected


SLIDING_ATTN = dict(kv_heads=8, q_heads=24, head_dim=128, seq_len=1024, layers=40)
OVERLAP = dict(sibling_n=2560, sibling_k=2304, sibling_m=4, sibling_weight_bytes=4_000_000,
               attn_kv_bytes_per_visit=2 << 20, attn_layers=64, attn_us=5., sibling_base_us=10.)


@pytest.mark.parametrize("m,sibling,tile,splits", [
    (1, False, 1, 2), (1, True, 1, None), (4, False, 4, 16),
    (4, True, 4, 16), (8, False, 4, 8), (8, True, 8, 8),
])
def test_sliding_attention_reuse_and_contention(m, sibling, tile, splits):
    profile = PROFILES["m5_ultra_80c"]
    args = dict(SLIDING_ATTN, m=m, has_dram_sibling=sibling, sibling_dram_gbs=400.)
    plan = select_attention_tiling(profile, **args)
    assert plan == select_attention_tiling(_anonymous(profile, 0), **args)
    assert plan == select_attention_tiling(profile.hw, **args)
    assert plan.tile_m == tile and (splits is None or plan.splits == splits)
    assert plan.simdgroups == (8 if m == 1 else tile)
    assert plan.sram_kv_bytes == (0 if m == 1 else 8192)
    assert plan.two_pass == (sibling or m > 1)
    assert plan.prefetch_k == (m <= 4)
    assert plan.estimated_us > 0
    r = dict(plan.rationale)
    expected_ws = (80 << 20) + 2 * 40 * r["partials_bytes"]
    assert r["total_kv"] == 80 << 20 and r["working_set_bytes"] == expected_ws
    assert r["slc_hit"] == pytest.approx(min(1., (128 << 20) / expected_ws))
    pressure = 1 + 400 / profile.dram_read_gbs if sibling else 1.
    assert r["effective_kv_reads"] == pytest.approx((2 << 20) * (m // tile) * pressure)
    assert r["grid"] == 8 * (m // tile) * plan.splits
    assert r["waves"] == math.ceil(r["grid"] / (80 * r["slots_per_core"]))
    assert r["barriers"] == (0 if m == 1 else (1024 // (16 * plan.splits)) * 2 * tile / 4)


@pytest.mark.parametrize("m, cold_tile, cold_splits", [(2, 1, 4), (4, 4, 16)])
def test_sliding_attention_hot_vs_cold_multilayer_slc_transition(m, cold_tile, cold_splits):
    """At the realized DRAM rates, four rows amortize cold partials but two do not."""
    profile = PROFILES["m5_ultra_80c"]
    hot = select_attention_tiling(profile, **dict(SLIDING_ATTN, layers=1), m=m,
                                  has_dram_sibling=True, sibling_dram_gbs=400.)
    cold = select_attention_tiling(profile, **SLIDING_ATTN, m=m,
                                   has_dram_sibling=True, sibling_dram_gbs=400.,
                                   external_cache_pressure_bytes=16 << 30)
    assert hot == select_attention_tiling(_anonymous(profile, 0), **dict(SLIDING_ATTN, layers=1),
                                          m=m, has_dram_sibling=True, sibling_dram_gbs=400.)
    assert cold == select_attention_tiling(_anonymous(profile, 0), **SLIDING_ATTN, m=m,
                                           has_dram_sibling=True, sibling_dram_gbs=400.,
                                           external_cache_pressure_bytes=16 << 30)
    assert hot.tile_m == m and hot.splits == 16 and dict(hot.rationale)["slc_hit"] == 1.
    assert (cold.tile_m, cold.splits) == (cold_tile, cold_splits)
    assert dict(cold.rationale)["slc_hit"] < .02
    assert dict(cold.rationale)["partials_bytes"] == dict(hot.rationale)["partials_bytes"] * cold_splits / 16


@pytest.mark.parametrize("m", [1, 4])
def test_sparse_indexer_has_independent_kv_rows(m):
    profile = PROFILES["m5_ultra_80c"]
    args = dict(kv_heads=2, q_heads=16, head_dim=256, seq_len=2048, layers=10,
                kv_bytes_per_elem=2, m=m, shared_kv_across_m=False)
    plan = select_attention_tiling(profile, **args)
    assert plan == select_attention_tiling(_anonymous(profile, 0), **args)
    assert plan.tile_m == 1 and plan.sram_kv_bytes == 0
    assert plan.two_pass and plan.merge_wide_heads
    assert m > 1 or plan.splits >= 20
    assert dict(plan.rationale)["effective_kv_reads"] == m * (4 << 20)


def test_attention_caps_cache_boundary_and_no_scratchpad():
    hw = PROFILES["m5_ultra_80c"].hw
    plan = select_attention_tiling(hw, m=4, sram_tile_keys=128, **SLIDING_ATTN)
    assert plan.tile_m > 1 and plan.sram_kv_bytes == 16 << 10
    assert dict(plan.rationale)["sram_tile_keys"] == 32
    no_sp = replace(hw.memory, levels=tuple(x for x in hw.memory.levels if x.kind != "scratchpad"))
    plain = select_attention_tiling(replace(hw, memory=no_sp), m=4, **SLIDING_ATTN)
    assert plain.tile_m == 1 and plain.sram_kv_bytes == 0
    assert select_attention_tiling(hw, m=1, has_sram_fold=False, **SLIDING_ATTN).two_pass
    assert select_attention_tiling(hw, m=8, **dict(SLIDING_ATTN, layers=32)).prefetch_k
    assert not select_attention_tiling(hw, m=8, **dict(SLIDING_ATTN, layers=33)).prefetch_k
    for m in (3, 6, 16):
        small = select_attention_tiling(hw, m=m, max_splits=5, **SLIDING_ATTN)
        assert m % small.tile_m == 0 and small.tile_m in (1, 2, 4, 8)
        assert small.splits in (1, 2, 4)
    short = select_attention_tiling(hw, m=4, **dict(SLIDING_ATTN, seq_len=31))
    assert short.splits == 1


def test_attention_and_overlap_respect_threadgroup_limit():
    hw = PROFILES["m5_ultra_80c"].hw
    warp = hw.execution.warp_size
    limited = replace(hw, execution=replace(hw.execution, max_threads_per_group=2 * warp))
    for m in (1, 8):
        plan = select_attention_tiling(limited, m=m, **SLIDING_ATTN)
        assert plan.tile_m <= 2 and plan.simdgroups == 2
    sibling = select_spatial_overlap(limited, **OVERLAP)
    assert sibling.enable and sibling.sibling_simdgroups == 2
    too_small = replace(hw, execution=replace(hw.execution, max_threads_per_group=warp - 1))
    with pytest.raises(ValueError, match="G4_THREADS_CAP"):
        select_attention_tiling(too_small, m=1, **SLIDING_ATTN)
    invalid = select_spatial_overlap(too_small, **OVERLAP)
    assert not invalid.enable and invalid.sibling_simdgroups == 0


@pytest.mark.parametrize("m", [1, 4, 8])
def test_spatial_overlap_sliding_attention_and_gate_projection(m):
    profile = PROFILES["m5_ultra_80c"]
    attn = select_attention_tiling(profile, m=m, **SLIDING_ATTN)
    weights = 3072 * 2304
    args = dict(sibling_n=3072, sibling_k=2304, sibling_m=m, sibling_weight_bytes=weights,
                attn_kv_bytes_per_visit=2 << 20, attn_layers=40, attn_us=attn.estimated_us,
                sibling_base_us=weights / (1000 * 400))
    plan = select_spatial_overlap(profile, **args)
    assert plan == select_spatial_overlap(_anonymous(profile, 0), **args)
    assert plan.enable and plan.sibling_split_k == 2 and plan.delta_us < 0
    assert plan.combined_dram_gbs == pytest.approx(400.)
    assert dict(plan.rationale)["panels"] == 48


def test_spatial_overlap_cache_and_bandwidth_boundaries():
    profile = PROFILES["m5_ultra_80c"]
    plan = select_spatial_overlap(profile, **OVERLAP)
    assert plan == select_spatial_overlap(_anonymous(profile, 0), **OVERLAP)
    assert plan == select_spatial_overlap(profile.hw, **OVERLAP)
    assert plan.enable and plan.sibling_split_k == 2 and plan.sibling_simdgroups == 4
    assert plan.combined_dram_gbs == 400 and plan.dram_budget_gbs == pytest.approx(.85 * profile.dram_read_gbs)
    assert plan.serial_us == 15 and 10 < plan.overlap_us < 15
    assert plan.delta_us == pytest.approx(plan.overlap_us - plan.serial_us)
    assert dict(plan.rationale)["attn_dram_gbs"] == 0
    missed = select_spatial_overlap(profile, **dict(OVERLAP, attn_layers=65))
    assert missed.combined_dram_gbs == pytest.approx(400 + (2 << 20) / 5000)
    assert missed.enable and missed.delta_us < 0
    budget_bytes = round(.85 * profile.dram_read_gbs * 1000 * OVERLAP["sibling_base_us"])
    for extra in (0, 1):
        edge = select_spatial_overlap(profile, **dict(OVERLAP, sibling_weight_bytes=budget_bytes + extra))
        assert edge.enable == (extra == 0)


def test_spatial_overlap_gates_and_smallest_legal_split():
    hw = PROFILES["m5_ultra_80c"].hw
    disabled = replace(hw, sync=replace(hw.sync, has_concurrent_epochs=False))
    assert not select_spatial_overlap(disabled, **OVERLAP).enable
    for headroom in (None, 1023, 1024):
        plan = select_spatial_overlap(hw, ram_headroom_bytes=headroom,
                                      weight_split_extra_bytes=1024, **OVERLAP)
        assert plan.enable == (headroom != 1023)
    for n, split in ((5120, 1), (2497, 2), (2496, 4)):
        plan = select_spatial_overlap(hw, split_k_candidates=(4, 2, 1), **dict(OVERLAP, sibling_n=n))
        assert plan.enable and plan.sibling_split_k == split
    for changes in (dict(sibling_k=2336), dict(sibling_n=64), dict(split_k_candidates=()),
                    dict(split_k_candidates=(3,))):
        assert not select_spatial_overlap(hw, **dict(OVERLAP, **changes)).enable
    # Unsupported single-simdgroup limit must fail legality cleanly.
    one_sg = replace(hw, execution=replace(hw.execution, max_threads_per_group=hw.execution.warp_size))
    one_sg_plan = select_spatial_overlap(one_sg, **OVERLAP)
    assert not one_sg_plan.enable and one_sg_plan.sibling_simdgroups == 0
    costly = select_spatial_overlap(hw, extra_merge_us=5., **OVERLAP)
    assert not costly.enable and costly.delta_us > 0


def test_attention_and_overlap_reject_invalid_cost_inputs():
    hw = PROFILES["m5_ultra_80c"].hw
    for changes in (dict(max_splits=0), dict(sram_tile_keys=0), dict(sibling_dram_gbs=-1.),
                    dict(kv_bytes_per_elem=0), dict(shared_kv_across_m=1),
                    dict(q_heads=1, kv_heads=8), dict(q_heads=10, kv_heads=8)):
        with pytest.raises(ValueError):
            select_attention_tiling(hw, m=1, **dict(SLIDING_ATTN, **changes))
    for changes in (dict(split_k_candidates=(0,)), dict(supported_split_k=(0,)),
                    dict(supported_simdgroups=(0,)), dict(panel_n=0), dict(extra_merge_us=math.nan)):
        with pytest.raises(ValueError):
            select_spatial_overlap(hw, **OVERLAP, **changes)


def test_command_buffer_mode_signed_deltas_overlap_and_ties():
    from selkie.backends.metal4 import select_metal4_mode

    select = selkie.select_command_buffer_mode
    blank = replace(T4.hw.sync, supports_indirect_cb=True)
    assert select(replace(T4.hw, sync=blank), n_ops=8).mode == "direct"
    sync = replace(blank, direct_encode_us_per_op=2., indirect_encode_us_per_op=.5,
                   indirect_gpu_delta_us_per_op=1., indirect_gpu_delta_us_per_war_barrier=-3.,
                   indirect_gpu_delta_us_per_raw_barrier=1., indirect_gpu_delta_us_per_segment=2.,
                   direct_host_delta_us=-4.)
    hw = replace(T4.hw, sync=sync)
    assert HardwareKnowledge.from_dict(hw.to_dict()) == hw
    counts = dict(n_ops=8, n_war_barriers=2, n_raw_barriers=3, n_segments=1)
    # The GPU penalty is 8 - 6 + 3 + 2. Direct encoding exposes 12 us and
    # indirect encoding exposes 1 us, leaving a calibrated tie after host work.
    tie = select(hw, **counts, direct_overlap_us=4., indirect_overlap_us=3.)
    assert (tie.delta_gpu_us, tie.delta_cpu_unhidden_us, tie.delta_host_us) == (7., 11., -4.)
    assert tie.mode == "indirect_cb"
    assert select_metal4_mode(hw, **counts) == "hybrid_icb4"
    hidden = select(hw, **counts, direct_overlap_us=20., indirect_overlap_us=5.)
    assert (hidden.delta_cpu_unhidden_us, hidden.mode) == (0., "direct")
    unsupported = replace(hw, sync=replace(sync, supports_indirect_cb=False))
    assert select(unsupported, **counts).mode == "direct"


def test_legacy_mixed_precision_atom_with_suffix():
    tag = "s8_i4_32x64x256_indep8"
    profile = replace(HARDWARE_PROFILES["m5_ultra_80c"], matrix_tops=((tag, 42.),))
    atom = next(a for a in hw_knowledge._legacy_atoms(profile) if a.tag == tag)
    assert (atom.a_dtype, atom.b_dtype) == ("s8", "s4")
    assert (atom.atom_m, atom.atom_n, atom.atom_k) == (32, 64, 256)


def test_hw_knowledge_json_hash_and_invariants():
    assert len(PROFILES) == 9
    for profile in PROFILES.values():
        assert isinstance(profile.hw, HardwareKnowledge)
        for record in (profile, profile.hw):
            data = json.loads(json.dumps(record.to_dict(), allow_nan=False))
            restored = type(record).from_dict(data)
            assert restored == record
            assert hash(restored) == hash(record)

    for profile in (*HARDWARE_PROFILES.values(), *TPU_HARDWARE_PROFILES.values()):
        data = profile.to_dict()
        assert "hw" not in data
        assert TargetProfile.from_dict(data) == profile

    hw = T4.hw
    cache = hw.memory.outer_cache()
    scratch = hw.memory.scratchpad()
    for record, changes in (
        (cache, dict(partial_hit_tail_bytes=cache.full_hit_bytes - 1)),
        (scratch, dict(bank_conflict_slowdown=.99)),
        (scratch, dict(dma_overlap_eff=1.01)),
        (hw.dvfs, dict(sustained_to_boost_ratio=1.01)),
        (hw.dvfs, dict(idle_to_boost_slowdown=.99)),
        (hw.memory, dict(levels=(*hw.memory.levels, replace(cache, pool_id=42)))),
        (hw, dict(atoms=(*hw.atoms, replace(hw.atoms[0], sustained_tops=1.)))),
        (cache, dict(read_gbs=math.nan)),
        (hw.atoms[0], dict(sustained_tops=math.inf)),
        (hw.execution.staging_laws[0], dict(realized_tops=-math.inf)),
        (hw.sync, dict(supports_indirect_cb=1)),
        (hw.sync, dict(direct_encode_us_per_op=-1.)),
        (hw.sync, dict(indirect_encode_us_per_op=math.nan)),
        (hw.sync, dict(indirect_gpu_delta_us_per_op=math.inf)),
        (hw.sync, dict(indirect_gpu_delta_us_per_war_barrier=math.nan)),
        (hw.sync, dict(indirect_gpu_delta_us_per_raw_barrier=-math.inf)),
        (hw.sync, dict(indirect_gpu_delta_us_per_segment=math.inf)),
        (hw.sync, dict(direct_host_delta_us=math.nan)),
    ):
        with pytest.raises(ValueError):
            replace(record, **changes)


# T4 Stage 1 streaming read sweep, in bytes and GB/s with measured intervals.
T4_CACHE = (
    (524288, 1203.8760361781663, 1201.6341642646826, 1206.8782168514442),
    (1048576, 1274.6061632254127, 1268.4386821782557, 1276.2220772454323),
    (2097152, 1415.2415071563332, 1406.7764357286487, 1427.4432298585598),
    (3145728, 1123.4743024179888, 1115.0615549890288, 1143.7971147592207),
    (4194304, 1314.7601005981599, 1301.9050154670601, 1322.9852382879144),
    (6291456, 1003.1020363669056, 945.3373263796833, 1104.3455210350455),
    (8388608, 525.0537402935987, 509.28532767167263, 543.914224690341),
    (12582912, 322.22565731456604, 318.9423129582751, 334.67860849832726),
    (16777216, 293.2840529943907, 292.2927939075048, 298.64741459159114),
    (33554432, 272.43995951978167, 271.977702329964, 274.2898957478137),
    (67108864, 268.24660761787806, 268.2151516184892, 268.4755579900038),
)


def test_harmonic_two_knee_cache_and_emulated_cliff():
    sweep = [(size, rate) for size, rate, _, _ in T4_CACHE]
    intervals = [(lo, hi) for _, _, lo, hi in T4_CACHE]
    full, tail = 4 << 20, 8 << 20
    expected = (full, tail, 1314.7601005981599, 525.0537402935987)
    assert detect_cache_knees(sweep) == detect_cache_knees(sweep, intervals) == expected
    assert harmonic_cache_hit_rate(full, full, tail) == 1.
    assert harmonic_cache_hit_rate(math.sqrt(full * tail), full, tail) == pytest.approx(.5)
    assert harmonic_cache_hit_rate(tail, full, tail) == 0.

    # M5 Ultra has a faster inner cache ahead of the SLC.
    footprints = (2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
    rates = (3202, 4689, 4641, 2491, 2265, 2065, 1980, 2107, 1977, 1733, 1264, 915)
    assert detect_cache_knees([(m << 20, r) for m, r in zip(footprints, rates)])[0] == 128 << 20
    for rates in ((200, 200, 200, 200), (200, 150, 200, 110)):
        assert detect_cache_knees(enumerate(rates, 1)) == (None,) * 4
    assert detect_cache_knees(sweep, [(250, 1500)] * len(sweep)) == (None,) * 4
    assert detect_emulated_cliff(3.06, 6.46, 38.47)
    assert not detect_emulated_cliff(38.47, 6.46, 38.47)
    assert not detect_emulated_cliff(66.42, 6.46, 38.47)


def test_cross_silicon_divergent_optimal_plans():
    plans = {name: solve_hardware_plan(p, DECODE) for name, p in PROFILES.items()}
    for plan in plans.values():
        assert all(dict(plan.guardrails).values())

    ultra = plans["m5_ultra_80c"]
    assert (ultra.b_dtype, ultra.staging_mode, ultra.layout) == ("s8", "direct_global", "nt")
    assert dict(ultra.rationale)["scratchpad_bytes"] == 0
    assert ultra.single_call_k and ultra.tile_k == DECODE.K
    assert ultra.simdgroups == 4 and 1 <= ultra.ilp <= 2 and ultra.swizzle_group == 8
    assert ultra.use_concurrent_epochs and ultra.split_k > 1 and ultra.sync_mode == "ltw_slab"

    older = plans["m4_max_40c"]
    limits = PROFILES["m4_max_40c"].hw.execution
    assert older.staging_mode == "sram_staged"
    assert older.tile_k <= limits.k_drain_max == 512
    assert dict(older.rationale)["max_regs_per_thread"] <= 80

    t4 = solve_hardware_plan(T4, PREFILL)
    assert "bf16" in t4.rejected_emulated
    assert t4.b_dtype == "fp16" and t4.staging_mode == "sram_staged_padded"
    assert (t4.pad_bytes, t4.swizzle_group, t4.ilp) == (16, 8, 4)
    assert not t4.use_graph and not t4.use_pdl and t4.sync_mode != "ltw_slab"
    assert dict(t4.rationale)["graph_saved_us"] < 0
    amortized = solve_hardware_plan(T4, replace(PREFILL, layers=8))
    assert amortized.use_graph and dict(amortized.rationale)["graph_saved_us"] > 0
    assert plans["tesla_t4_sm75"].sync_mode == "two_stage"
    # The fast INT8 panel path requires prepacking, even at small M.
    assert solve_hardware_plan(T4, replace(UNFUSED, M=64, packing="prepacked")).b_dtype == "s8"
    assert solve_hardware_plan(T4, replace(UNFUSED, M=64)).b_dtype == "fp16"
    assert solve_hardware_plan(T4, UNFUSED).b_dtype == "fp16"

    for name in ("a100_sm80", "l4_sm89", "h100_sm90", "b200_sm100"):
        plan = plans[name]
        assert PROFILES[name].hw.memory.scratchpad().async_copy
        assert plan.staging_mode.startswith("sram_staged") and plan.buffers >= 2
        if name in ("h100_sm90", "b200_sm100"):
            assert plan.use_pdl and plan.b_dtype in ("fp8", "fp4", "s8")
        else:
            assert not plan.use_pdl

    for name in ("tpu_v5e_1", "tpu_v6e_1"):
        plan = plans[name]
        assert plan.staging_mode == "vmem_dma_double_buf" and plan.buffers >= 2
        assert plan.layout == "block_tiled" and plan.tile_m % 8 == plan.tile_n % 128 == 0
        assert plan.tile_k % 128 == 0
        assert (plan.split_k, plan.sync_mode, plan.swizzle_group) == (1, "none", 1)
        assert not plan.use_host_offload
        assert solve_hardware_plan(PROFILES[name], PLE).use_host_offload


def _anonymous(profile, i):
    k = profile.key
    key = DeviceKey("mystery", "anon", f"mystery_chip_{i}", "unknown_arch", k.cores, k.dies,
                    "full", "os", "driver", "runtime", "sdk", "compiler", (), k.abi, k.probe_rev)
    return replace(profile, key=key)


def _tpu_ceilings(hw):
    rates = {a.a_dtype: a.sustained_tops for a in hw.atoms if a.a_dtype == a.b_dtype}
    return (hw.memory.main_level().read_gbs, hw.memory.scratchpad().read_gbs,
            rates["bf16"], rates["s8"])


def test_tpu_stage1_ceilings_and_receipts():
    from selkie.model_sim import resolve_profile

    sku = "tpu_v5e_1"
    for profile in (PROFILES[sku], TPU_HARDWARE_PROFILES[sku], resolve_profile(sku)):
        assert _tpu_ceilings(profile.knowledge) == (682.46, 3025.51, 117.52, 209.93)
    read = hw_knowledge.hw_from_tpu_stage1_receipt
    merged_live = dict(verdict="✓", hbm_read_gbs=682.46, vmem_4mib_gbs=3025.51,
                       mxu_bf16_tflops=117.52, mxu_s8_tops=209.93)
    assert read(merged_live) == PROFILES[sku].hw

    # Distinct rates ensure ingest actually uses the supplied measurements.
    mem = dict(hbm_read_gbs=615., vmem_4mib_gbs=2980.)
    mxu = dict(mxu_bf16_tflops=111., mxu_s8_tops=200.)
    merged = read(dict(verdict="✓", arm2_ceilings=mem | mxu))
    assert _tpu_ceilings(merged) == (615., 2980., 111., 200.)
    assert read(dict(verdict="✓", **mem), dict(verdict="✓", **mxu)) == merged
    assert read(dict(verdict="✓", arm2_ceilings=mem), dict(verdict="✓", arm2_ceilings=mxu)) == merged
    for bad_mem, bad_mxu in (
        (dict(mem, verdict="✗"), dict(mxu, verdict="✓")),
        (dict(mem, verdict="✓"), dict(mxu, verdict="✗")),
        (dict(mem, verdict="✓"), mxu),
        (dict(mem, verdict="✓"), None),
    ):
        with pytest.raises(ValueError):
            read(bad_mem, bad_mxu)
    for key, value in (("hbm_read_gbs", 0), ("vmem_4mib_gbs", math.inf),
                       ("mxu_bf16_tflops", math.nan), ("mxu_s8_tops", -1)):
        with pytest.raises(ValueError):
            read(dict(verdict="✓", arm2_ceilings=mem | mxu | {key: value}))


def _focused_receipt(arch="v6e"):
    return dict(verdict="✓", target=dict(arch=arch, platform="tpu", num_devices=1,
                device_kind="TPU v6 lite" if arch == "v6e" else "TPU v5 lite",
                nominal_vmem_mib=64 if arch == "v6e" else 32),
                static_profile_ref=dict(sku=f"tpu_{arch}_1", mxu_dim=256 if arch == "v6e" else 128),
                arm2_ceilings=dict(hbm_read_gbs=600., vmem_4mib_gbs=3000.,
                                   mxu_bf16_tflops=110., mxu_s8_tops=200.))


@pytest.mark.parametrize("arch,vmem,dim,limit", [("v5e", 32, 128, 16), ("v6e", 64, 256, 48)])
def test_tpu_focused_receipt_geometry_and_allocation(arch, vmem, dim, limit):
    read = hw_knowledge.hw_from_tpu_stage1_receipt
    report = _focused_receipt(arch)
    hw = read(report)
    assert hw.memory.scratchpad().full_hit_bytes == vmem << 20
    assert hw.memory.scratchpad().alloc_cap_bytes == 16 << 20
    assert hw.atoms[0].atom_k == dim
    assert _tpu_ceilings(hw) == (600., 3000., 110., 200.)
    assert read(report, vmem_limit_bytes=limit << 20).memory.scratchpad().alloc_cap_bytes == limit << 20
    with pytest.raises(ValueError, match="allocation ceiling"):
        read(report, vmem_limit_bytes=(limit << 20) + 1)
    with pytest.raises(ValueError, match="vmem_bytes"):
        read(report, vmem_bytes=(vmem // 2) << 20)
    with pytest.raises(ValueError, match="mxu_dim"):
        read(report, mxu_dim=dim // 2)


def test_tpu_focused_receipt_uses_numeric_geometry_with_opaque_labels():
    read = hw_knowledge.hw_from_tpu_stage1_receipt
    report = _focused_receipt()
    expected = read(report, vmem_limit_bytes=48 << 20)
    report["target"].update(arch="anonymous", device_kind="opaque", name="unit",
                            vmem_limit_bytes=48 << 20)
    report["static_profile_ref"]["sku"] = "opaque"
    assert read(report) == expected
    report["target"]["vmem_limit_bytes"] += 1
    with pytest.raises(ValueError, match="allocation ceiling"):
        read(report)


@pytest.mark.parametrize("section,patch", [
    ("target", {"platform": "cpu"}), ("target", {"arch": "v5e"}),
    ("target", {"nominal_vmem_mib": 32}), ("target", {"mosaic_limit_bytes": 49 << 20}),
    ("static_profile_ref", {"mxu_dim": 128}), ("target", {"mxu_dim": 128}),
    ("arm2_ceilings", {"vmem_bytes": 32 << 20}),
    ("static_profile_ref", {"synthetic": True}), ("arm2_ceilings", {"platform": "gpu"}),
])
def test_tpu_focused_receipt_rejects_conflicts(section, patch):
    report = _focused_receipt()
    report[section].update(patch)
    with pytest.raises(ValueError):
        hw_knowledge.hw_from_tpu_stage1_receipt(report)
    with pytest.raises(ValueError):
        hw_knowledge.hw_from_tpu_stage1_receipt(_focused_receipt(), report)


@pytest.mark.parametrize("sku", ["tpu_v5e_1", "tpu_v6e_1"])
@pytest.mark.parametrize("codec", ["q4_g64", "nvfp4", "bf16"])
def test_moe_dma_tile_and_guardrails(sku, codec):
    profile = PROFILES[sku]
    query = WorkloadQuery(M=64, N=1024, K=2048, allowed_dtypes=(codec,),
                          packing="unpacked" if codec == "bf16" else "prepacked")
    plan = solve_hardware_plan(profile, query)
    assert plan.b_dtype == codec
    assert (plan.tile_n, plan.tile_k) == (1024, 512)
    assert (plan.staging_mode, plan.buffers, plan.packing) == ("vmem_dma_double_buf", 2, query.packing)
    assert plan.guardrails == check_hardware_guardrails(profile.hw, plan, query)
    assert plan.guardrails and all(ok for _, ok in plan.guardrails)
    assert solve_hardware_plan(_anonymous(profile, 0), query) == plan


@pytest.mark.parametrize("sku, mxu_k", [("tpu_v5e_1", 128), ("tpu_v6e_1", 256)])
def test_moe_dispatch_and_precision_boundaries(sku, mxu_k):
    profile = PROFILES[sku]
    select = selkie.select_moe_dispatch
    for codec in ("bf16", "fp8", "s8"):
        plan = select(profile, weight_codec=codec)
        assert (plan.dispatch, plan.precision_mode) == ("ragged_dot", "native")
    for options in (dict(fused_epilogue=True), dict(prepacked=True)):
        plan = select(profile, weight_codec="bf16", **options)
        assert (plan.dispatch, plan.precision_mode) == ("pipelined_fused", "bf16")
    for codec in ("q4_g64", "nvfp4"):
        for group, rows, expected in ((mxu_k // 2, 128, "w4a16"), (mxu_k, 96, "w4a16"),
                                      (mxu_k, 97, "w4a8"), (0, 97, "w4a16")):
            plan = select(profile.hw, weight_codec=codec, group_size=group, m_per_expert=rows)
            assert (plan.dispatch, plan.precision_mode) == ("pipelined_fused", expected)
        for options in ({}, {"prepacked": True}, {"prepacked": True, "group_size": mxu_k}):
            plan = select(profile, weight_codec=codec, m_per_expert=128, **options)
            assert (plan.dispatch, plan.precision_mode) == ("pipelined_fused", "w4a16")


def test_moe_dispatch_respects_measured_integer_speed_and_staging():
    hw = hw_knowledge.hw_from_tpu_stage1_receipt(
        dict(verdict="✓", hbm_read_gbs=600., vmem_4mib_gbs=3000.,
             mxu_bf16_tflops=120., mxu_s8_tops=110.))
    options = dict(weight_codec="q4_g64", group_size=256, m_per_expert=128)
    assert selkie.select_moe_dispatch(hw, **options).precision_mode == "w4a16"
    plan = selkie.select_moe_dispatch(T4, **options)
    assert (plan.dispatch, plan.precision_mode) == ("grouped_gemm", "q4_g64")


def _decision_strings(node, *, exclude_fixtures):
    # Include module-level lookup tables and helpers. Docstrings and exception
    # messages describe the input format and cannot select a device.
    if exclude_fixtures:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "_apple_reference", "_cuda_reference", "_tpu_reference", "_t4_reference",
        }:
            return
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "_REFERENCE_BUILDERS" for t in node.targets):
            return
    if isinstance(node, ast.Raise) or isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.lineno, node.value
    for child in ast.iter_child_nodes(node):
        yield from _decision_strings(child, exclude_fixtures=exclude_fixtures)


def test_adversarial_device_renaming_invariance():
    layer = replace(SPARSE_MOE, M=64, dtype="int8")
    # Reconstruct knowledge from the flat records after stripping all identity.
    for i, legacy in enumerate((*HARDWARE_PROFILES.values(), *TPU_HARDWARE_PROFILES.values())):
        renamed = TargetProfile.from_dict(_anonymous(legacy, i).to_dict())
        assert renamed.hw is None
        assert renamed.knowledge == legacy.knowledge
        assert solve_hardware_plan(renamed, DECODE) == solve_hardware_plan(legacy, DECODE)

    for i, (name, profile) in enumerate(PROFILES.items()):
        renamed = _anonymous(profile, i)
        assert renamed.hw is profile.hw
        for codec in ("bf16", "q4_g64"):
            assert (selkie.select_moe_dispatch(renamed, weight_codec=codec)
                    == selkie.select_moe_dispatch(profile, weight_codec=codec))
        assert (selkie.select_command_buffer_mode(renamed, n_ops=80, n_segments=2)
                == selkie.select_command_buffer_mode(profile, n_ops=80, n_segments=2))
        for m in (1, 4, 8):
            args = dict(kv_heads=8, m=m, seq_len=2048)
            assert select_attention_splits(renamed, **args) == select_attention_splits(profile, **args)
        for query in (DECODE, PREFILL, UNFUSED, PLE, replace(DECODE, M=1, packing="prepacked"),
                      replace(DECODE, fused_epilogue=False)):
            if query == PLE and name in ("tesla_t4_sm75", "a100_sm80", "l4_sm89"):
                # No host link and the table exceeds the device RAM budget.
                with pytest.raises(ValueError, match="G10_RAM_BUDGET") as original:
                    solve_hardware_plan(profile, query)
                with pytest.raises(ValueError) as anonymous:
                    solve_hardware_plan(renamed, query)
                assert anonymous.value.args == original.value.args
            else:
                assert solve_hardware_plan(renamed, query) == solve_hardware_plan(profile, query)
        assert (SelkieSim(renamed).predict_transformer_layer(layer)
                == SelkieSim(profile).predict_transformer_layer(layer))

    identity = re.compile(
        r"apple|nvidia|tesla|google|metal|cuda|turing|ampere|hopper|blackwell|"
        r"(?<![a-z0-9])(?:tpu|m[345](?:u|ultra|max|pro)?|t4|a100|l4|h100|b200|"
        r"sm_?\d+|v[56]e|ada)(?![a-z0-9])", re.I)
    for module in (hw_knowledge, hw_solver, selkie.sim):
        tree = ast.parse(inspect.getsource(module))
        if module is selkie.sim:
            # Keep module-level tables, general helpers and nested functions.
            # Native runtime calibration and legacy schedulers are device-specific.
            overlays = {"load_metal4_overlay", "apply_metal4_overlay", "_native_runtime",
                        "_lookup_host_us", "fit_metal4_runtime_mape"}
            tree.body = [n for n in tree.body if not (isinstance(n, ast.FunctionDef)
                                                     and n.name in overlays)]
            helpers = {"_tile_quanta", "_tile_aligned", "_scratchpad_capacity", "_reuse_bytes",
                       "_swizzle_fits", "TransformerLayerSpec", "TransformerLayerCost"}
            assert helpers <= {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            general = {"predict_transformer_layer", "predict_transformer_layers", "check_hw_guardrails"}
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SelkieSim")
            cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in general]
            assert {n.name for n in cls.body} == general
        for line, value in _decision_strings(tree, exclude_fixtures=module is hw_knowledge):
            assert not identity.search(value), (module.__name__, line, value)


def test_namespaced_hardware_guardrails_preserve_original_checks():
    plan = solve_hardware_plan(T4, PREFILL)
    checks = check_hardware_guardrails(T4.hw, plan, PREFILL)
    assert plan.namespaced_guardrails == tuple((f"hw.{key}", passed) for key, passed in checks)
    assert plan.guardrails == checks


def test_hw_guardrails_g1_to_g10():
    tpu = PROFILES["tpu_v6e_1"]
    gpu_plan = solve_hardware_plan(T4, PREFILL)
    tpu_plan = solve_hardware_plan(tpu, PLE)
    limits = T4.hw.execution
    excess_groups = limits.max_threads_per_group // limits.warp_size + 1
    excess_ilp = limits.max_safe_ilp + 1
    excess_sram = T4.hw.memory.scratchpad().alloc_cap_bytes + 1

    def failures(profile, plan, query):
        checks = check_hardware_guardrails(profile.hw, plan, query)
        return tuple(key for key, ok in checks if not ok)

    assert failures(T4, gpu_plan, PREFILL) == ()
    assert failures(tpu, tpu_plan, PLE) == ()
    # Each independent perturbation must trip exactly the intended guard.
    for guard, changes in (
        ("G1_ATOM_ALIGNMENT", dict(tile_n=gpu_plan.tile_n - 1)),
        ("G2_SCRATCHPAD_CAP", dict(buffers=4)),
        ("G3_ILP_NO_SPILL", dict(ilp=excess_ilp)),
        ("G4_THREADS_CAP", dict(simdgroups=excess_groups)),
        ("G6_NO_EMULATED_CLIFF", dict(atom_tag="bf16")),
        ("G8_PDL_SUPPORTED", dict(use_pdl=True)),
        ("G9_SWIZZLE_FITS_FULL_CACHE", dict(swizzle_group=16)),
    ):
        assert failures(T4, replace(gpu_plan, **changes), PREFILL) == (guard,)
    split = solve_hardware_plan(T4, DECODE)
    assert split.split_k > 1 and T4.hw.sync.has_atomic_ltw
    assert failures(T4, split, DECODE) == ()
    assert failures(T4, replace(split, sync_mode="ltw_slab"), DECODE) == ("G7_LTW_PROFITABLE",)
    for guard, changes in (
        ("G5_SPLIT_K_LEGAL", dict(split_k=2)),
        ("G10_RAM_BUDGET", dict(use_host_offload=False)),
    ):
        assert failures(tpu, replace(tpu_plan, **changes), PLE) == (guard,)
    assert failures(tpu, replace(tpu_plan, sync_mode="ltw_slab"), PLE) == (
        "G5_SPLIT_K_LEGAL", "G7_LTW_PROFITABLE")
    forced = replace(PREFILL, allowed_dtypes=("bf16",), allow_emulated=True)
    assert solve_hardware_plan(T4, forced).atom_tag == "bf16"

    # The simulator checks tile geometry and feature support. Profitability
    # and the overall RAM budget depend on the workload passed to the solver.
    gpu_tile = dict(tile_m=64, tile_n=64, tile_k=4096, atom_tag=gpu_plan.atom_tag)
    tpu_tile = dict(tile_m=256, tile_n=256, tile_k=256)
    sim = SelkieSim(T4)
    assert sim.check_hw_guardrails(**gpu_tile, swizzle_group=8).passed
    assert sim.check_hw_guardrails(**dict(gpu_tile, atom_tag="bf16"), allow_emulated=True).passed
    for guard, changes in (
        ("alignment", dict(tile_n=63)),
        ("sram_bytes", dict(sram_bytes=excess_sram)),
        ("ilp", dict(ilp=excess_ilp)),
        ("threads", dict(simdgroups=excess_groups)),
        ("emulated", dict(atom_tag="bf16")),
        ("pdl", dict(use_pdl=True)),
        ("swizzle", dict(swizzle_group=16)),
    ):
        assert sim.check_hw_guardrails(**(gpu_tile | changes)).failures == (guard,)
    sim = SelkieSim(tpu)
    assert sim.check_hw_guardrails(**tpu_tile).passed
    assert sim.check_hw_guardrails(**tpu_tile, split_k=2).failures == ("split_k",)
    assert sim.check_hw_guardrails(**tpu_tile, use_ltw=True).failures == ("ltw",)


def _guard(hw, plan, query, name):
    return dict(check_hardware_guardrails(hw, plan, query))[name]


def _change_level(hw, kind, **changes):
    levels = tuple(replace(level, **changes) if level.kind == kind else level
                   for level in hw.memory.levels)
    return replace(hw, memory=replace(hw.memory, levels=levels))


@pytest.mark.parametrize("m,fused,groups", [
    (1, True, 2), (3, True, 4), (4, True, 4), (5, True, 8), (8, True, 8),
    (8, False, 2), (16, False, 2), (64, False, 8),
])
def test_atom_group_limit_and_fused_row_work(m, fused, groups):
    hw = PROFILES["m5_ultra_80c"].hw
    query = replace(DECODE, M=m, fused_epilogue=fused, allowed_dtypes=("s8",))
    # The reference optimum is four. Exercise a higher numeric optimum with
    # the same atoms so the thread cap cannot hide an over-partitioned tile.
    if not fused and m <= 16:
        assert solve_hardware_plan(hw, query).simdgroups == 2
    hw = replace(hw, execution=replace(hw.execution, opt_warps_per_group=8))
    plan = solve_hardware_plan(hw, query)
    assert plan.simdgroups == plan.schedule.simdgroups == groups
    assert _guard(hw, plan, query, "G4b_ATOM_SG_MATCH")
    excess = replace(plan, simdgroups=groups*2, schedule=replace(plan.schedule, simdgroups=groups*2))
    assert _guard(hw, excess, query, "G4_THREADS_CAP")
    assert not _guard(hw, excess, query, "G4b_ATOM_SG_MATCH")


def test_short_projection_keeps_adjacent_atom_rows_together():
    hw = PROFILES["m4_max_40c"].hw
    hw = replace(hw, execution=replace(hw.execution, opt_warps_per_group=8))
    query = replace(DECODE, M=16, fused_epilogue=False, allowed_dtypes=("s8",))
    plan = solve_hardware_plan(hw, query)
    # A 16x64 tile has sixteen 8x8 atoms, but just eight independent columns.
    assert (plan.tile_m, plan.tile_n, plan.simdgroups) == (16, 64, 4)
    excess = replace(plan, simdgroups=8, schedule=replace(plan.schedule, simdgroups=8))
    assert not _guard(hw, excess, query, "G4b_ATOM_SG_MATCH")


def test_solver_loop_spill_and_static_descriptor_guards():
    hw = PROFILES["m5_ultra_80c"].hw
    plan = solve_hardware_plan(hw, DECODE)
    assert plan.single_call_k and not plan.dynamic_k_in_loop
    short = replace(plan, single_call_k=False, tile_k=128, schedule=replace(plan.schedule, tile_k=128))
    guard = "G3b_NO_LOOP_ACCUM_SPILL"
    assert not _guard(hw, short, DECODE, guard)
    long = replace(short, tile_k=256, schedule=replace(plan.schedule, tile_k=256))
    assert _guard(hw, long, DECODE, guard)
    for change in (dict(accum_spill_penalty=1.2), dict(k_drain_max=128),
                   dict(requires_explicit_staging=True)):
        exempt = replace(hw, execution=replace(hw.execution, **change))
        assert _guard(exempt, short, DECODE, guard)
    dynamic = replace(long, dynamic_k_in_loop=True)
    assert [k for k, ok in check_hardware_guardrails(hw, dynamic, DECODE) if not ok] == [
        "G3c_STATIC_DESC_IN_LOOP"]


def test_solver_coalescing_cost_and_direct_panel_choice():
    hw = PROFILES["m5_ultra_80c"].hw
    q = replace(DECODE, M=1, allowed_dtypes=("s8",), split_k_candidates=(1,))
    packed = replace(q, packing="prepacked")
    nt = solve_hardware_plan(hw, q)
    panel = solve_hardware_plan(hw, packed)
    assert (nt.layout, panel.layout) == ("nt", "col_panel64")
    assert dict(nt.rationale)["coalescing_bytes"] == (q.N - q.N // 64) * hw.memory.cache_line_bytes
    assert dict(panel.rationale)["coalescing_bytes"] == 0
    assert panel.estimated_op_us < nt.estimated_op_us
    assert solve_hardware_plan(hw, replace(q, allowed_dtypes=DECODE.allowed_dtypes)).layout == "nt"
    for boundary in (replace(packed, M=2), replace(packed, K=hw.memory.cache_line_bytes)):
        plan = solve_hardware_plan(hw, boundary)
        assert plan.layout == "nt" and dict(plan.rationale)["coalescing_bytes"] == 0
    law = next(l for l in hw.execution.staging_laws if l.packing == "prepacked")
    for scale, expected in ((.95, "col_panel64"), (.001, "nt")):
        alt = replace(law, layout="col_panel64", realized_tops=law.realized_tops * scale)
        modified = replace(hw, execution=replace(hw.execution, staging_laws=(law, alt)))
        assert solve_hardware_plan(modified, packed).layout == expected


def test_solver_requires_matching_packing_and_explicit_relaxed_math():
    from selkie.contracts import OrderPolicy

    q = replace(DECODE, allowed_dtypes=("s8",))
    direct = solve_hardware_plan(T4, q)
    assert (direct.layout, direct.staging_mode) == ("auto", "direct_global")
    packed = solve_hardware_plan(T4, replace(q, packing="prepacked"))
    assert (packed.layout, packed.staging_mode) == ("K16 panels", "direct_global")
    assert not _guard(T4.hw, packed, q, "G2_SCRATCHPAD_CAP")
    old = PROFILES["m4_max_40c"]
    scratch = solve_hardware_plan(old, replace(q, packing="prepacked"))
    assert (scratch.layout, scratch.staging_mode) == ("auto", "sram_staged")
    fp16 = solve_hardware_plan(T4, PREFILL)
    assert fp16.staging_mode == "sram_staged_padded"

    hw = PROFILES["m5_ultra_80c"].hw
    q = replace(PREFILL, allowed_dtypes=("fp32",))
    relaxed = solve_hardware_plan(hw, replace(q, order=OrderPolicy.BOUNDED))
    assert relaxed.atom_tag == "fp32_relaxed"
    for order in (OrderPolicy.EXACT, OrderPolicy.ORDERED):
        strict = replace(q, order=order)
        assert solve_hardware_plan(hw, strict).atom_tag == "fp32"
        assert not _guard(hw, relaxed, strict, "G6_NO_EMULATED_CLIFF")
    with pytest.raises(ValueError, match="no allowed compute atom"):
        solve_hardware_plan(replace(hw, atoms=tuple(a for a in hw.atoms if a.relaxed_math)), q)


def test_solver_partition_quantum_membership_and_join_consistency():
    q = replace(DECODE, allowed_dtypes=("fp16",), split_k_candidates=(2,))
    plan = solve_hardware_plan(T4, q)
    assert (plan.split_k, plan.sync_mode) == (2, "two_stage")
    for changes in (dict(split_k=0), dict(split_k=4), dict(split_k=1_000_000),
                    dict(sync_mode="none"), dict(sync_mode="unknown")):
        assert not _guard(T4.hw, replace(plan, **changes), q, "G5_SPLIT_K_LEGAL")
    for bad in (replace(q, K=33, N=64, split_k_candidates=(1, 2)), replace(q, K=48)):
        with pytest.raises(ValueError, match="G5_SPLIT_K_LEGAL"):
            solve_hardware_plan(T4, bad)
        assert not _guard(T4.hw, plan, bad, "G5_SPLIT_K_LEGAL")
    one = replace(q, split_k_candidates=(1,))
    unsplit = solve_hardware_plan(T4, one)
    assert not _guard(T4.hw, replace(unsplit, sync_mode="two_stage"), one, "G5_SPLIT_K_LEGAL")
    tpu = PROFILES["tpu_v6e_1"].hw
    multi = replace(tpu, execution=replace(tpu.execution, cores=2))
    # 256 elements per physical issue, even though alignment alone is 128.
    q = replace(q, K=512, allowed_dtypes=("bf16",))
    assert solve_hardware_plan(multi, q).split_k == 2
    with pytest.raises(ValueError, match="G5_SPLIT_K_LEGAL"):
        solve_hardware_plan(multi, replace(q, K=256))
    with pytest.raises(ValueError, match="G5_SPLIT_K_LEGAL"):
        solve_hardware_plan(tpu, q)


def test_solver_checks_final_operand_space_buffers_and_vector():
    hw = PROFILES["tpu_v6e_1"].hw
    q = replace(DECODE, allowed_dtypes=("fp32",))
    direct = solve_hardware_plan(hw, q)
    assert direct.staging_mode == "direct_global"
    assert not _guard(hw, replace(direct, staging_mode="sram_staged"), q, "G2_SCRATCHPAD_CAP")
    forced = replace(direct, staging_mode="vmem_dma_double_buf", buffers=2)
    assert not _guard(hw, forced, q, "G2_SCRATCHPAD_CAP")
    q = replace(q, allowed_dtypes=("bf16",))
    dma = solve_hardware_plan(hw, q)
    assert dma.staging_mode == "vmem_dma_double_buf" and dma.buffers == 2
    for edited in (replace(dma, staging_mode="direct_global"), replace(dma, buffers=1),
                   replace(dma, schedule=replace(dma.schedule, vec_bits=64))):
        assert not _guard(hw, edited, q, "G2_SCRATCHPAD_CAP")
    size = 2 * 256 * 256 * 2  # One BF16 buffer for each minimum panel.
    single = solve_hardware_plan(_change_level(hw, "scratchpad", alloc_cap_bytes=size), q)
    assert (single.staging_mode, single.buffers) == ("sram_staged", 1)
    assert not single.schedule.double_buffer_x and dict(single.rationale)["overlap_us"] == 0
    with pytest.raises(ValueError, match="G2_SCRATCHPAD_CAP"):
        solve_hardware_plan(_change_level(hw, "scratchpad", alloc_cap_bytes=size - 1), q)


@pytest.mark.parametrize("size, width", [(1536 << 10, 512), (1024 << 10, 256)])
def test_dma_tile_width_fits_physical_scratchpad(size, width):
    hw = _change_level(PROFILES["tpu_v6e_1"].hw, "scratchpad", full_hit_bytes=size,
                       partial_hit_tail_bytes=size, alloc_cap_bytes=0)
    query = WorkloadQuery(M=64, N=1024, K=2048, allowed_dtypes=("bf16",))
    plan = solve_hardware_plan(hw, query)
    assert (plan.tile_n, plan.tile_k, plan.buffers) == (width, 512, 2)
    assert dict(plan.rationale)["scratchpad_bytes"] == size
    assert all(ok for _, ok in check_hardware_guardrails(hw, plan, query))


@pytest.mark.parametrize("codec", ["bf16", "q4_g64", "nvfp4"])
@pytest.mark.parametrize("cap, depth", [(1 << 20, 512), (512 << 10, 256), (256 << 10, 256)])
def test_dma_tile_fits_effective_allocation_limit(codec, cap, depth):
    hw = _change_level(PROFILES["tpu_v6e_1"].hw, "scratchpad", alloc_cap_bytes=cap)
    query = WorkloadQuery(M=64, N=1024, K=2048, allowed_dtypes=(codec,),
                          packing="unpacked" if codec == "bf16" else "prepacked")
    plan = solve_hardware_plan(hw, query)
    assert (plan.tile_m, plan.tile_n, plan.tile_k) == (256, 256, depth)
    assert plan.buffers == (1 if cap == 256 << 10 else 2)
    assert dict(plan.rationale)["scratchpad_bytes"] == cap
    assert all(ok for _, ok in check_hardware_guardrails(hw, plan, query))
    if plan.buffers == 1:
        with pytest.raises(ValueError, match="G2_SCRATCHPAD_CAP"):
            solve_hardware_plan(_change_level(hw, "scratchpad", alloc_cap_bytes=cap - 1), query)


def test_solver_accounts_separately_for_resident_and_offloaded_bytes():
    hw = PROFILES["tpu_v6e_1"].hw
    plan = solve_hardware_plan(hw, PLE)
    assert plan.use_host_offload
    for bad in (replace(PLE, static_table_bytes=10**14), replace(PLE, N=10**9)):
        assert not _guard(hw, plan, bad, "G10_RAM_BUDGET")
        with pytest.raises(ValueError, match="G10_RAM_BUDGET"):
            solve_hardware_plan(hw, bad)
    q = replace(DECODE, M=64, N=64, K=64, allowed_dtypes=("fp16",),
                min_acc_bits=32, split_k_candidates=(2,))
    plan = solve_hardware_plan(T4.hw, q)
    assert not _guard(T4.hw, replace(plan, use_host_offload=True), q, "G10_RAM_BUDGET")
    # 2 inputs, 1 output and 2 partials fit exactly at 90% capacity.
    matrix_bytes = 64 * 64 * (2 + 2 + 4 + 2 * 4)
    small = _change_level(T4.hw, "main", full_hit_bytes=100_000)
    fits = replace(q, static_table_bytes=90_000 - matrix_bytes)
    assert solve_hardware_plan(small, fits).split_k == 2
    with pytest.raises(ValueError, match="G10_RAM_BUDGET"):
        solve_hardware_plan(small, replace(fits, static_table_bytes=fits.static_table_bytes + 1))
    assert solve_hardware_plan(small, replace(fits, static_table_bytes=fits.static_table_bytes + 1,
                                              split_k_candidates=(1, 2))).split_k == 1


def test_solver_ranks_by_staging_occupancy_and_reduction_cost():
    hw = T4.hw
    q = replace(PREFILL, allowed_dtypes=("fp16",), min_acc_bits=32)
    laws = tuple(replace(law, realized_tops=law.realized_tops / 10_000)
                 if law.dtype_key == "fp16" else law for law in hw.execution.staging_laws)
    slow = replace(hw, execution=replace(hw.execution, staging_laws=laws))
    assert solve_hardware_plan(slow, q).estimated_op_us > solve_hardware_plan(hw, q).estimated_op_us
    mixed = replace(q, allowed_dtypes=("fp16", "fp32"))
    assert solve_hardware_plan(hw, mixed).b_dtype == "fp16"
    assert solve_hardware_plan(slow, mixed).b_dtype == "fp32"
    one, two, four = (solve_hardware_plan(hw, replace(DECODE, allowed_dtypes=("s8",),
                                                      split_k_candidates=(s,))) for s in (1, 2, 4))
    assert dict(one.rationale)["occupancy"] < dict(two.rationale)["occupancy"] == 1
    for field in ("workspace_bytes", "workspace_us", "reduction_us"):
        assert dict(one.rationale)[field] == 0 < dict(two.rationale)[field] < dict(four.rationale)[field]
    assert two.estimated_op_us < min(one.estimated_op_us, four.estimated_op_us)


def test_solver_and_simulator_share_geometry_capacity_and_reuse():
    tpu = SelkieSim(PROFILES["tpu_v6e_1"])
    assert tpu.check_hw_guardrails(tile_m=8, tile_n=128, tile_k=128).failures == ("alignment",)
    hw = _change_level(T4.hw, "scratchpad", alloc_cap_bytes=0)
    sim = SelkieSim(replace(T4, hw=hw))
    plan = solve_hardware_plan(hw, PREFILL)
    tile = dict(tile_m=64, tile_n=64, tile_k=64, atom_tag=plan.atom_tag,
                swizzle_group=16, sram_bytes=hw.memory.scratchpad().full_hit_bytes)
    assert sim.check_hw_guardrails(**tile).passed
    assert sim.check_hw_guardrails(**tile, reuse_k=PREFILL.K).failures == ("swizzle",)
    edited = replace(plan, swizzle_group=16)
    assert not _guard(hw, edited, PREFILL, "G9_SWIZZLE_FITS_FULL_CACHE")
    assert _guard(hw, edited, replace(PREFILL, reuse_k=64), "G9_SWIZZLE_FITS_FULL_CACHE")


def test_cache_knees_require_a_hot_tier_and_respect_legacy_confidence():
    assert detect_cache_knees(enumerate((200, 100, 100, 100), 1)) == (None,) * 4
    sweep = tuple(enumerate((600, 600, 300, 300, 100, 100), 1))
    assert detect_cache_knees(sweep) == (4, 4, 300, 300)
    unresolved = replace(T4, hw=None, cache_bytes=None, cache_gbs=300., cache_sweep=sweep)
    assert unresolved.knowledge.memory.outer_cache() is None
    confirmed = replace(unresolved, cache_bytes=2, cache_gbs=600.)
    assert confirmed.knowledge.memory.outer_cache().full_hit_bytes == 2


def _receipt_readers(report, tmp_path):
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return (lambda: hw_knowledge.hw_from_cuda_stage1_receipt(report),
            lambda: ingest_stage1_receipt(path).hw)


@pytest.mark.parametrize("patch", [
    dict(synthetic=True), dict(errors={"compute": "error"}), dict(failures=["checksum"]),
    dict(graph_soak=None), dict(graph_soak=dict(zero_leak=True, verified=199, rounds=200)),
    dict(graph_soak=dict(zero_leak=True, verified=200, rounds=200, delta={"bytes": 1})),
    dict(wipe=None), dict(wipe={}), dict(wipe=dict(nonzero_count=0)),
    dict(wipe=dict(counts=[0])), dict(wipe=dict(nonzero_count=0, counts=[])),
    dict(wipe=dict(nonzero_count=0, counts=[1, 0])),
    dict(wipe=dict(nonzero_count=1, counts=[0])),
    dict(wipe=dict(nonzero_count=0, counts=[0], nonzero_u64_words=1)),
    dict(wipe=dict(nonzero_count=0, counts=[0], verified=False)),
])
def test_receipt_readers_reject_stale_success(patch, tmp_path):
    for read in _receipt_readers(_t4_receipt() | patch, tmp_path):
        with pytest.raises(ValueError):
            read()


@pytest.mark.parametrize("keep_stale", [False, True])
def test_unsupported_cuda_precisions_omit_atoms_laws_and_flat_rates(keep_stale, tmp_path):
    report = _t4_receipt()
    report.pop("layers", None)
    report["device"] = dict(report["device"], name="Anonymous", torch_properties="")
    for tag in ("s8_s32", "s4_s32", "bf16_f32", "fp8_f32"):
        report["tensor_cores"][tag] = dict(supported=False, reason="unsupported")
    rows = report["precision_cliff"]["rows"]
    rows.append(dict(dtype="fp8", supported=True, verified=True, m=4096, n=4096, k=4096,
                     teraops_s=100., timing_us=dict(median=1400.)))
    if not keep_stale:
        rows[:] = [r for r in rows if r["dtype"] in ("fp32", "fp16")]
        for key in ("staging", "k_step", "warp_ilp"):
            report[key] = [r for r in report[key] if r["dtype"] != "s8_s32"]
    pure, backend = _receipt_readers(report, tmp_path)
    hw = pure()
    assert hw == backend()
    assert {a.a_dtype for a in hw.atoms} == {"fp16", "fp32"}
    assert {law.dtype_key for law in hw.execution.staging_laws} == {"fp16"}
    flat = ingest_stage1_receipt(tmp_path / "probe.json").matrix_tops
    assert all(tag.startswith(("fp16", "fp32")) for tag, _ in flat)


def test_library_rejection_omits_unusable_native_path(tmp_path):
    report = _t4_receipt()
    rows = report["precision_cliff"]["rows"]
    next(row for row in rows if row["dtype"] == "int8")["supported"] = False
    rows.append(dict(dtype="fp8", supported=False))
    for read in _receipt_readers(report, tmp_path):
        hw = read()
        assert all(a.b_dtype not in ("s8", "fp8") for a in hw.atoms)
        assert all(law.dtype_key != "s8" for law in hw.execution.staging_laws)


@pytest.mark.parametrize("missing", ["tensor", "gemm", "staging", "warp_ilp", "bf16", "fp8"])
def test_supported_cuda_precision_requires_complete_measurements(missing, tmp_path):
    report = _t4_receipt()
    if missing == "tensor":
        del report["tensor_cores"]["s8_s32"]["global_reload_tops"]
    elif missing == "gemm":
        rows = report["precision_cliff"]["rows"]
        rows[:] = [r for r in rows if r["dtype"] != "int8"]
    elif missing in ("staging", "warp_ilp"):
        report[missing] = [r for r in report[missing] if r["dtype"] != "s8_s32"]
    else:
        report["tensor_cores"][missing + "_f32"] = dict(supported=True, rows=[])
    for read in _receipt_readers(report, tmp_path):
        with pytest.raises(ValueError):
            read()


def test_cuda_native_bf16_and_verified_fp8_geometry_and_rates(tmp_path):
    report = _t4_receipt()
    report["tensor_cores"]["bf16_f32"] = dict(
        supported=True, resident_tops=77., global_reload_tops=9.,
        rows=[dict(mode="resident", passes=128, verified=True, teraops_s=55.,
                   timing_us=dict(median=200.))])
    rows = report["precision_cliff"]["rows"]
    next(r for r in rows if r["dtype"] == "bf16")["teraops_s"] = 42.
    fp8 = dict(dtype="fp8", supported=True, verified=True, m=4096, n=4096, k=4096,
               atom_m=16, atom_n=8, atom_k=32, teraops_s=120., timing_us=dict(median=1100.))
    rows.append(fp8)
    for read in _receipt_readers(report, tmp_path):
        atoms = {a.a_dtype: a for a in read().atoms}
        bf, fp = atoms["bf16"], atoms["fp8"]
        assert not bf.is_emulated and bf.atom_k == 16
        assert (bf.resident_tops, bf.burst_tops, bf.reload_tops, bf.sustained_tops) == (55, 77, 9, 42)
        assert (fp.atom_m, fp.atom_n, fp.atom_k, fp.sustained_tops) == (16, 8, 32, 120.)
        query = replace(PREFILL, allowed_dtypes=("fp8",))
        assert solve_hardware_plan(read(), query).atom_tag == fp.tag
    for bad in (dict(verified=False), dict(atom_k=0), dict(atom_k=31), dict(teraops_s=0)):
        rows[-1] = fp8 | bad
        for read in _receipt_readers(report, tmp_path):
            with pytest.raises(ValueError):
                read()


def test_fp8_library_tile_and_native_slopes(tmp_path):
    report = _t4_receipt()
    report["precision_cliff"]["rows"].append(dict(
        dtype="fp8", supported=True, verified=True, m=4096, n=4096, k=4096,
        tile_m=16, tile_n=16, tile_k=32, teraops_s=120., timing_us=dict(median=1100.)))
    report["tensor_cores"]["fp8_f32"] = dict(
        supported=True, resident_tops=180., global_reload_tops=25.,
        rows=[dict(mode="resident", passes=128, verified=True, teraops_s=150.,
                   timing_us=dict(median=90.))])
    for read in _receipt_readers(report, tmp_path):
        fp = next(a for a in read().atoms if a.a_dtype == "fp8")
        assert (fp.atom_m, fp.atom_n, fp.atom_k, fp.sustained_tops) == (16, 16, 32, 120.)
        assert (fp.resident_tops, fp.burst_tops, fp.reload_tops) == (150, 180, 25)


def test_bf16_explicit_emulation_keeps_provenance_above_cliff(tmp_path):
    report = _t4_receipt()
    report["tensor_cores"]["bf16_f32"] = dict(supported=False)
    row = next(r for r in report["precision_cliff"]["rows"] if r["dtype"] == "bf16")
    row.update(supported=False, explicit_bf16_emulation=dict(
        verified=True, teraops_s=50., timing_us=dict(median=3000.)))
    for read in _receipt_readers(report, tmp_path):
        bf = next(a for a in read().atoms if a.a_dtype == "bf16")
        assert bf.is_emulated and bf.sustained_tops == 50. and bf.atom_k == 1


def _t4_receipt():
    """Stage 1 medians and verified rows consumed by the reader, without layer timings."""
    # Paired resident and reload rates, long resident rate and duration (us).
    cores = {
        "fp16_f32": (79.52364159138226, 8.319673719770975, 59.71602122875819, 179.80799823999405),
        "fp16_f16": (73.34530925011107, 7.144539518522121, 58.888086212166606, 182.3360025882721),
        "s8_s32": (242.44531304593497, 17.315989727353262, 113.76311503775742, 94.38400343060493),
        "s4_s32": (92.44372885491153, 1.8932245680333253, 38.095404120789375, 35.232000052928925),
    }
    gemms = (
        ("fp32", 5.33943889618627, 25740.336418151855),
        ("fp16", 38.47209869198462, 3572.4319219589233),
        ("bf16", 3.058668807180698, 44934.23843383789),
        ("int8", 66.4207857524482, 2069.216012954712),
    )
    joins = (
        # Fan-in, domains, reducers, bypass, election, collapse, delta (us).
        (4, 40, 40, .12800004333257675, .7360000163316727, .5573334249978266, .28799986466765404),
        (16, 16, 16, 0., 1.3760002329945564, 1.4533332626645765, 1.695999875664711),
        (16, 40, 40, .1600002869963646, 3.6800000816583633, .3333331163351736, 3.0399998649954796),
        (64, 16, 64, 0., 1.4399997889995575, .10933327333380838, .4159994423389435),
        (64, 1, 4, -.6720004603266716, .12800004333257675, 2.9893337826554975, 1.3119997456669807),
    )
    ptxas = {}
    staging = []
    k_step = []
    for dtype, mode, k, pad, rate, size in (
        ("fp16_f32", "direct_global", 16, 0, 6.602238544930914, 0),
        ("fp16_f32", "smem_unpadded", 32, 0, 8.839418256808509, 8192),
        ("fp16_f32", "smem_padded", 32, 8, 13.532059438997583, 10240),
        ("s8_s32", "direct_global", 16, 0, 48.489065522517954, 0),
        ("s8_s32", "smem_unpadded", 32, 0, 30.316274826639763, 4096),
        ("s8_s32", "smem_padded", 32, 16, 24.26315800054866, 8192),
        ("fp16_f32", "smem_padded", 64, 8, 18.55117203450745, 18432),
        ("s8_s32", "smem_padded", 16, 16, 25.322905602757967, 4096),
    ):
        kernel = f"tc_{dtype}_{mode}_w4_i4_k{k}"
        ptxas[kernel] = dict(driver_smem_bytes=size)
        rows = k_step if mode == "smem_padded" and k != 32 else staging
        rows.append(dict(kernel=kernel, n=2048, dtype=dtype, mode=mode, k_step=k,
                         padding_elements=pad, teraops_s=rate, verified=True,
                         layout="K16 panels" if dtype == "s8_s32" else "row A, column B"))

    warp_ilp = []
    # Matched direct-global ILP=1 and ILP=4 observations for each warp count.
    for dtype, warps, rate1, active1, rate4, active4 in (
        ("fp16_f32", 1, 2.68182690235107, 16, 5.825422133909627, 16),
        ("fp16_f32", 2, 3.020710796979823, 16, 6.290374923832979, 14),
        ("fp16_f32", 4, 3.28910590562242, 8, 6.602238544930914, 7),
        ("fp16_f32", 8, 3.477323294246384, 4, 7.091196165895437, 3),
        ("s8_s32", 1, 12.058282311440044, 16, 31.839101581515443, 16),
        ("s8_s32", 2, 20.417223729546887, 16, 45.100041856582074, 16),
        ("s8_s32", 4, 20.969062626847766, 8, 48.489065522517954, 8),
        ("s8_s32", 8, 20.956784796699658, 4, 51.1329992271804, 4),
    ):
        for ilp, rate, active in ((1, rate1, active1), (4, rate4, active4)):
            kernel = f"tc_{dtype}_direct_global_w{warps}_i{ilp}_k16"
            ptxas[kernel] = dict(driver_smem_bytes=0, spill_loads_bytes=0,
                                 spill_stores_bytes=0, driver_lmem_bytes=0)
            warp_ilp.append(dict(kernel=kernel, dtype=dtype, mode="direct_global", verified=True,
                                 warps_per_cta=warps, ilp=ilp, active_ctas_per_sm=active,
                                 teraops_s=rate))
    return {
        "verdict": "✓", "errors": {}, "failures": [],
        "device": dict(name="Tesla T4", sm=[7, 5], sm_count=40, memory_bytes=15_637_086_208,
                       driver_version=13000, torch_version="2.14.1+cu130", cuda_version="13.0",
                       attributes=dict(warpSize=32, maxThreadsPerBlock=1024, maxThreadsPerMP=1024,
                                       sharedMemPerBlockOptin=65536, sharedMemPerMP=65536,
                                       regsPerMP=65536, clockRate=1590000)),
        "nvcc_version": "Cuda compilation tools, release 13.0, V13.0.88",
        "dvfs": dict(boost=dict(sm_mhz="1260"), pairs=[
            dict(cold=dict(us=936.2559914588928), boosted=dict(us=397.5679874420166),
                 burn_us=402092.54336357117)]),
        "dram": dict(stream_read_f4=dict(gbs=260.47532571393566),
                     store_f4=dict(gbs=229.19068076754843), copy_f4=dict(gbs=226.33069187214113)),
        "cache_sweep": [dict(footprint_bytes=size, gbs=rate, gbs_ci=[lo, hi])
                        for size, rate, lo, hi in T4_CACHE],
        "shared": [dict(rows=dict(shared_f4=dict(tbs=4.035978476571176)),
                        bank_conflict_slowdown=31.88345920605781)],
        "bw_coh_1tg_gbs": 50.583756062214164,
        "alu_f32": dict(tops=6.458311154032435),
        "tensor_cores": {
            tag: dict(supported=True, resident_tops=burst, global_reload_tops=reload_rate,
                      rows=[dict(mode="resident", passes=128, verified=True, teraops_s=rate,
                                 timing_us=dict(median=us))])
            for tag, (burst, reload_rate, rate, us) in cores.items()
        },
        "precision_cliff": {"rows": [
            dict(dtype=d, m=4096, n=4096, k=4096, verified=True, teraops_s=rate,
                 timing_us=dict(median=us)) for d, rate, us in gemms
        ] + [dict(dtype="int8", m=16, n=8192, k=2304, executed_m=32,
                  direct_error="self.size(0) needs to be greater than 16, but got 16")]},
        "ptxas": ptxas, "warp_ilp": warp_ilp, "staging": staging, "k_step": k_step,
        "issue_us": dict(median=1.6680000117048621),
        "drain_us": dict(median=-.5346663917104403),
        "event_us": dict(median=.09533339956154419),
        "graph_us": dict(graph_1=dict(median=3.7120000924915075),
                         graph_64=dict(median=72.80000299215317),
                         eager_64=dict(median=109.53599959611893)),
        "graph_soak": dict(rounds=200, verified=200, zero_leak=True),
        "wipe": dict(nonzero_count=0, counts=[0] * 9),
        "joins": [
            dict(family="striped", fanin=f, domains=d, partial_bytes=4096, reducers=r,
                 bypass_us=b, election_us=e, collapse_us=c, removed_us=1.133333619994422,
                 delta_us=delta, identity_verified=True)
            for f, d, r, b, e, c, delta in joins
        ],
    }


# All held-out graph medians in ms, paired at one and four layers. These are
# deliberately separate from the hardware measurements used to build the profile.
GRAPH_MS = (
    (SPARSE_MOE, "fp16", 1, .95004802942276, 3.860095977783203),
    (SPARSE_MOE, "fp16", 4, 1.0473920106887817, 4.169055938720703),
    (SPARSE_MOE, "fp16", 8, 1.0692800283432007, 4.256159782409668),
    (SPARSE_MOE, "fp16", 64, 1.3378560543060303, 5.423423767089844),
    (SPARSE_MOE, "fp16", 512, 5.695072174072266, 23.319583892822266),
    (SPARSE_MOE, "int8", 16, .9793919920921326, 3.8419198989868164),
    (SPARSE_MOE, "int8", 64, 1.2208640575408936, 5.06879997253418),
    (SPARSE_MOE, "int8", 512, 7.14134407043457, 28.920480728149414),
    (SPARSE_MOE, "bf16", 64, 6.003488063812256, 24.745824813842773),
    (SPARSE_MOE, "bf16", 512, 43.16764831542969, 173.7599334716797),
    (LLAMA, "fp16", 1, 1.9267200231552124, 7.796512126922607),
    (LLAMA, "fp16", 4, 2.1681599617004395, 8.522239685058594),
    (LLAMA, "fp16", 8, 2.15395188331604, 8.666879653930664),
    (LLAMA, "fp16", 64, 2.694080114364624, 11.159040451049805),
    (LLAMA, "fp16", 512, 12.355839729309082, 50.808895111083984),
    (LLAMA, "int8", 64, 2.114784002304077, 8.850239753723145),
    (LLAMA, "int8", 512, 12.49846363067627, 49.64924621582031),
    (LLAMA, "bf16", 64, 12.538944244384766, 52.449119567871094),
    (LLAMA, "bf16", 512, 96.70867156982422, 389.9170837402344),
)


def test_cuda_stage1_receipt_ingest_and_zero_fit_sim_accuracy(tmp_path):
    path = tmp_path / "stage1.json"
    receipt = _t4_receipt()
    path.write_text(json.dumps(receipt), encoding="utf-8")
    profile = ingest_stage1_receipt(path)
    assert profile.hw.memory.outer_cache().full_hit_bytes == 4 << 20
    atoms = {a.tag: a for a in profile.hw.atoms}
    assert atoms["bf16"].is_emulated and not atoms["fp16_f32"].is_emulated
    assert atoms["s8_s32"].min_gemm_m == 32
    assert profile.serial_drain_us > 0
    assert profile.hw.sync.serial_drain_us == receipt["drain_us"]["median"]
    assert len(profile.joins) == 5
    for join, raw in zip(profile.joins, receipt["joins"], strict=True):
        assert join.delta_us == raw["delta_us"]
        assert join.removed_us == pytest.approx(profile.issue_us + profile.serial_drain_us)
        delta = join.bypass_us + join.election_us + join.collapse_us - join.removed_us
        assert abs(delta - join.delta_us) < 1e-8

    sim = SelkieSim(profile)
    predictions = {}
    errors, incremental_errors = {}, {}
    for model, dtype, m, one, four in GRAPH_MS:
        layer = replace(model, dtype=dtype, M=m, masked_sdpa=m > 1)
        # Bound the two known outlier groups as well as the typical cases.
        limit = {(SPARSE_MOE, "int8", 16): .20, (LLAMA, "fp16", 512): .23}.get((model, dtype, m), .10)
        for depth, observed in ((1, one), (4, four)):
            cost = sim.predict_transformer_layer(replace(layer, layers=depth))
            assert cost.use_graph
            predictions[model, dtype, m, depth] = cost.total_ms
            errors.setdefault(dtype, []).append(abs(cost.total_ms / observed - 1))
            assert cost.total_ms == pytest.approx(observed, rel=limit), (layer, depth)
        increment = (predictions[model, dtype, m, 4] - predictions[model, dtype, m, 1]) / 3
        incremental_errors.setdefault(dtype, []).append(abs(increment / ((four - one) / 3) - 1))
        assert increment == pytest.approx((four - one) / 3, rel=limit), layer
    assert len(predictions) == 38
    for metrics in (errors, incremental_errors):
        per_precision = {dtype: mean(values) for dtype, values in metrics.items()}
        assert set(per_precision) == {"fp16", "int8", "bf16"}
        assert max(per_precision.values()) <= .10, per_precision
        assert mean(error for values in metrics.values() for error in values) <= .10, per_precision
    for model in (SPARSE_MOE, LLAMA):
        for depth in (1, 4):
            assert predictions[model, "bf16", 512, depth] > 5 * predictions[model, "fp16", 512, depth]


def test_stage4_graph_accuracy_from_recorded_probe():
    path = Path("t4_probe_receipt.json")
    if not path.is_file():
        pytest.skip("archived Stage 4 timings are unavailable")
    report = json.loads(path.read_text())
    assert report["verdict"] == "✓" and report["complete"]
    hw = hw_knowledge.hw_from_cuda_stage1_receipt(report["probe"])
    profile = TargetProfile.from_dict(report["profile"])
    assert hw == profile.hw
    sim = SelkieSim(replace(profile, hw=hw))
    pairs = {}
    graph, incremental = {}, {}
    for row in report["layers"]:
        shape, dtype, m, depth = (row[k] for k in ("shape", "dtype", "M", "layers"))
        s = report["layer_protocol"]["shapes"][shape]
        layer = TransformerLayerSpec(s["d"], s["qkv_n"], s["o_k"], s["o_n"], s["ffn_h"],
                                     s["H"], s["KV"], s["HD"], ctx=s["ctx"], M=m,
                                     dtype=dtype, layers=depth, masked_sdpa=m > 1)
        prediction = sim.predict_transformer_layer(layer, use_graph=True).total_ms
        observed = row["graph_total_ms"]
        pairs.setdefault((shape, dtype, m), {})[depth] = prediction, observed
        graph.setdefault(dtype, []).append(abs(prediction / observed - 1))
    assert len(report["layers"]) == 38 and len(pairs) == 19
    for (_, dtype, _), depths in pairs.items():
        p1, t1 = depths[1]
        p4, t4 = depths[4]
        incremental.setdefault(dtype, []).append(abs((p4 - p1) / (t4 - t1) - 1))
    for metrics in (graph, incremental):
        diagnostics = {dtype: mean(errors) for dtype, errors in metrics.items()}
        assert mean(error for errors in metrics.values() for error in errors) <= .10, diagnostics


def test_sku_planner_and_optimize_general_hooks():
    assert selkie.HardwareKnowledge is HardwareKnowledge
    assert selkie.solve_hardware_plan is solve_hardware_plan
    assert selkie.TransformerLayerSpec is TransformerLayerSpec
    assert selkie.REFERENCE_TARGET_PROFILES is PROFILES

    backends = {
        "apple10": "metal4_nax", "apple9": "metal3_simdgroup",
        "v5e": "tpu_pallas", "v6e": "tpu_pallas",
        "sm75": "cuda_cute", "sm80": "cuda_cute", "sm89": "cuda_cute",
        "sm90": "cuda_cute", "sm100": "cuda_cute",
    }
    layer = replace(LLAMA, dtype="int8", M=8)
    for i, profile in enumerate(PROFILES.values()):
        backend = backends[profile.key.arch]
        assert select_backend_for_profile(profile) == backend
        assert select_backend_for_profile(_anonymous(profile, i)) == backend
        plan = solve_hardware_plan(profile, DECODE)
        assert plan_general_execution(profile, DECODE) == plan
        assert plan_general_execution(profile.hw, M=DECODE.M, N=DECODE.N, K=DECODE.K) == plan

        sim = SelkieSim(profile)
        costs = [sim.predict_transformer_layer(layer, use_graph=False)]
        if profile.hw.sync.has_graph:
            costs.append(sim.predict_transformer_layer(layer, use_graph=True))
        for cost in costs:
            assert plan_for_target(profile, layer, use_graph=cost.use_graph) == cost
        assert plan_for_target(profile, layer) == min(costs, key=lambda c: c.total_ms)

    # Give each architecture a different fallback so this tests explicit dispatch.
    metal = PROFILES["m5_ultra_80c"]
    for arch in ("sm75", "sm80", "sm89", "sm90", "sm100", "sm120"):
        assert select_backend_for_profile(replace(metal, key=replace(metal.key, arch=arch))) == "cuda_cute"
    with pytest.raises(TypeError):
        plan_general_execution(T4, DECODE, M=512)


@pytest.fixture
def simulated_cuda_wipe(monkeypatch):
    """Exercise real host storage through a bounded CUDA driver stand-in."""
    import ctypes as ct
    from contextlib import contextmanager
    from types import SimpleNamespace
    from selkie.backends.cuda_cute import cuda_driver

    allocation = np.full(37, 0x5A, np.uint8)
    calls = []

    def alias(start, end):
        return cuda_driver.CudaBuffer(allocation.ctypes.data + start, end - start)

    def memset(ptr, value, size, stream):
        offset = ptr - allocation.ctypes.data
        assert 0 <= offset < offset + size <= allocation.size
        calls.append((offset, size))
        allocation[offset:offset + size].fill(value)

    @contextmanager
    def device(cu, ordinal):
        cu.ordinal = ordinal
        yield

    driver = SimpleNamespace(cuMemsetD8Async=memset, cuStreamSynchronize=lambda _: calls.append("sync"),
                             cuCtxSynchronize=lambda: calls.append("fence"), cuMemcpyDtoH_v2=ct.memmove)
    monkeypatch.setattr(cuda_driver, "_device", device)
    monkeypatch.setattr(cuda_driver, "driver", lambda *, wipe_only: driver)
    return SimpleNamespace(allocation=allocation, alias=alias, calls=calls, driver=driver,
                           wipe=cuda_driver.wipe_cuda_buffers)


@pytest.mark.parametrize("reverse", [False, True])
def test_cuda_wipe_alias_union(simulated_cuda_wipe, reverse):
    sim = simulated_cuda_wipe
    # Two different lengths at the same pointer, a contained view and a chain
    # of partial overlaps. Leave a gap before a disjoint, odd-sized range.
    aliases = [sim.alias(0, 17), sim.alias(0, 8), sim.alias(3, 7),
               sim.alias(12, 21), sim.alias(19, 25)]
    if reverse:
        aliases.reverse()
    status = sim.wipe({"nested": (aliases, sim.alias(29, 36))})
    assert status == dict(buffers=2, bytes=32, words=5, nonzero_u64_words=0)
    assert sim.calls == ["fence", (0, 25), (29, 7), "sync"]
    assert sim.allocation.tolist() == [0] * 25 + [0x5A] * 4 + [0] * 7 + [0x5A]


def test_cuda_wipe_separates_devices(simulated_cuda_wipe):
    from selkie.backends.cuda_cute import CudaStream

    sim = simulated_cuda_wipe
    first, second = sim.alias(0, 17), sim.alias(0, 8)
    second = replace(second, device=1)
    with pytest.raises(ValueError, match="stream"):
        sim.wipe(first, second, stream=CudaStream(1))
    assert sim.calls == []
    assert sim.wipe(first, second)["bytes"] == 25
    assert sim.calls == ["fence", (0, 17), "sync", "fence", (0, 8), "sync"]


def test_cuda_wipe_rejects_invalid_input_before_erasing(simulated_cuda_wipe):
    sim = simulated_cuda_wipe
    valid = sim.alias(0, 17)
    with pytest.raises(ValueError, match="CUDA"):
        sim.wipe(valid, {"bad": [np.ones(1)]})
    for unsupported in (None, "data", 42, object(), {1, 2}):
        with pytest.raises(TypeError, match="unsupported"):
            sim.wipe(valid, [(unsupported,)])
    assert sim.calls == []


def test_cuda_wipe_detects_surviving_tail(simulated_cuda_wipe):
    sim = simulated_cuda_wipe
    memset = sim.driver.cuMemsetD8Async
    sim.driver.cuMemsetD8Async = lambda ptr, value, n, s: memset(ptr, value, n - 1, s)
    with pytest.raises(AssertionError, match="1 nonzero"):
        sim.wipe(sim.alias(0, 8), sim.alias(4, 17))
    assert sim.allocation[16].item() == 0x5A


@pytest.mark.parametrize("before", [True, False])
def test_cuda_wipe_sync_failure_is_fatal(simulated_cuda_wipe, monkeypatch, before):
    from selkie.backends.cuda_cute.cuda_driver import CudaWipeError

    sim = simulated_cuda_wipe

    def fail(_):
        raise RuntimeError("injected fence failure")

    if before:
        monkeypatch.setattr(sim.driver, "cuCtxSynchronize", lambda: fail(0))
    else:
        sim.driver.cuStreamSynchronize = fail
    with pytest.raises(CudaWipeError, match="discard this session") as caught:
        sim.wipe(sim.alias(0, 17))
    assert str(caught.value.__cause__) == "injected fence failure"
    assert sim.calls == ([] if before else ["fence", (0, 17)])


@pytest.fixture
def live_cuda_storage():
    import ctypes as ct
    from contextlib import ExitStack
    from selkie.backends.cuda_cute import cuda_driver as native
    from selkie.backends.cuda_cute.island_kernels import probe_cuda_available

    if not probe_cuda_available():
        pytest.skip("requires a CUDA device")
    cu = native.driver(wipe_only=True)
    with native._device(cu, 0), ExitStack() as resources:
        def allocate(size):
            ptr = ct.c_void_p()
            assert cu.cuMemAlloc_v2(ct.byref(ptr), ct.c_size_t(size)) == 0
            resources.callback(cu.cuMemFree_v2, ptr)
            return native.CudaBuffer(ptr.value, size)

        def stream():
            handle = ct.c_void_p()
            assert cu.cuStreamCreate(ct.byref(handle), 0) == 0
            resources.callback(cu.cuStreamDestroy_v2, handle)
            return native.CudaStream(handle.value)

        yield cu, allocate, stream


@pytest.mark.parametrize("reverse", [False, True])
def test_cuda_wipe_live_aliases_views_and_streams(live_cuda_storage, reverse):
    import ctypes as ct
    from selkie.backends.cuda_cute import wipe_cuda_buffers

    cu, allocate, stream = live_cuda_storage
    original, bf16, partial = map(allocate, (17, 26, 23))
    aliases = [original, replace(original, nbytes=8)]
    if reverse:
        aliases.reverse()
    overlaps = (replace(partial, nbytes=11), replace(partial, address=partial.address+7, nbytes=16))
    writer, eraser = stream(), stream()
    for buf in (original, bf16, partial):
        cu.cuMemsetD8Async(buf.address, 0x5A, buf.nbytes, writer.handle)
    status = wipe_cuda_buffers({"alias": aliases, "views": (bf16, overlaps)}, stream=eraser)
    assert status == dict(buffers=3, bytes=66, words=10, nonzero_u64_words=0)
    for buf in (original, bf16, partial):
        data = ct.create_string_buffer(buf.nbytes)
        cu.cuMemcpyDtoH_v2(data, buf.address, buf.nbytes)
        assert data.raw == bytes(buf.nbytes)


def test_cuda_wipe_live_verification_rejects_skipped_byte(live_cuda_storage, monkeypatch):
    from selkie.backends.cuda_cute import cuda_driver as native

    cu, allocate, _ = live_cuda_storage
    original = allocate(17)
    memset = cu.cuMemsetD8Async
    memset(original.address, 0x5A, original.nbytes, None)
    with monkeypatch.context() as patch:
        patch.setattr(native, "driver", lambda **kwargs: cu)
        patch.setattr(cu, "cuMemsetD8Async", lambda p, v, n, s: memset(p, v, n-1, s))
        with pytest.raises(AssertionError, match="1 nonzero"):
            native.wipe_cuda_buffers(original, replace(original, nbytes=8))
    native.wipe_cuda_buffers(original)


@pytest.fixture
def cuda_bench_driver(monkeypatch):
    from unittest.mock import Mock
    from selkie.backends.cuda_cute import cuda_driver

    cu = Mock()
    monkeypatch.setattr(cuda_driver, "driver", lambda: cu)
    return cu, lambda: cuda_driver.Bench(1, {"device": {"sm_count": 1}})


def test_cuda_bench_partial_acquisition_preserves_primary(cuda_bench_driver):
    cu, build = cuda_bench_driver
    cu.cuEventCreate.side_effect = [None, ValueError("second event failed")]
    cu.cuEventDestroy_v2.side_effect = RuntimeError("first event cleanup failed")
    with pytest.raises(ValueError, match="second event") as caught:
        build()
    cu.cuEventDestroy_v2.assert_called_once()
    assert "first event cleanup failed" in caught.value.__notes__[0]


@pytest.mark.parametrize("body_failure", [False, True])
def test_cuda_bench_close_attempts_every_release(cuda_bench_driver, body_failure):
    cu, build = cuda_bench_driver
    bench = build()
    bench.load(b"data", {})
    cu.cuStreamSynchronize.side_effect = RuntimeError("sync failed")
    cu.cuModuleUnload.side_effect = RuntimeError("unload failed")
    cu.cuEventDestroy_v2.side_effect = RuntimeError("destroy failed")
    with pytest.raises(RuntimeError, match="body failed" if body_failure else "sync failed") as caught:
        try:
            if body_failure:
                raise RuntimeError("body failed")
        finally:
            bench.close()
    bench.close()
    cu.cuStreamSynchronize.assert_called_once()
    cu.cuModuleUnload.assert_called_once()
    assert cu.cuEventDestroy_v2.call_count == 2
    assert len(caught.value.__notes__) == 3 + body_failure


def test_cuda_graph_partial_failure_and_cleanup(cuda_bench_driver):
    from selkie.backends.cuda_cute.cuda_driver import _control_graph

    cu, build = cuda_bench_driver
    bench = build()
    cu.cuGraphInstantiateWithFlags.side_effect = ValueError("instantiate failed")
    with pytest.raises(ValueError, match="instantiate failed"), _control_graph(bench, lambda: None):
        pytest.fail("unexpected graph")
    cu.cuGraphDestroy.assert_called_once()
    cu.cuGraphExecDestroy.assert_not_called()
    cu.cuGraphInstantiateWithFlags.side_effect = None
    cu.cuGraphDestroy.side_effect = RuntimeError("destroy graph failed")
    cu.cuGraphExecDestroy.side_effect = RuntimeError("destroy executable failed")
    with pytest.raises(ValueError, match="launch failed") as caught, _control_graph(bench, lambda: None):
        raise ValueError("launch failed")
    assert len(caught.value.__notes__) == 2
    cu.cuGraphExecDestroy.assert_called_once()
    assert cu.cuGraphDestroy.call_count == 2

    def capture():
        raise ValueError("capture failed")

    cu.cuStreamEndCapture.side_effect = RuntimeError("end capture failed")
    with pytest.raises(ValueError, match="capture failed") as caught, _control_graph(bench, capture):
        pytest.fail("unexpected graph")
    assert "end capture failed" in caught.value.__notes__[0]
    bench.close()


def test_turn2_review_p1_regressions(tmp_path):
    # 1) Alignment quantum uses lcm(align, atom), never max.
    from selkie.sim import _tile_quanta
    weird = replace(T4.hw.atoms[0], atom_k=16, align_k=24)
    assert _tile_quanta(weird)[2] == 48
    hw_weird = replace(T4.hw, atoms=(weird,))
    with pytest.raises(ValueError, match="G5_SPLIT_K_LEGAL|G1_ATOM_ALIGNMENT"):
        solve_hardware_plan(hw_weird, WorkloadQuery(M=16, N=64, K=24, allowed_dtypes=(weird.b_dtype,)))

    # 2) Edited plan without DMA support or mismatched embedded Schedule fails G2.
    plan = solve_hardware_plan(T4, PREFILL)
    bad_dma = replace(plan, staging_mode="vmem_dma_double_buf", buffers=2,
                      schedule=replace(plan.schedule, double_buffer_x=True, sram_stage=True))
    assert "G2_SCRATCHPAD_CAP" in [k for k, ok in check_hardware_guardrails(T4.hw, bad_dma, PREFILL) if not ok]
    bad_sched = replace(plan, schedule=replace(plan.schedule, split_k=1_000_000))
    assert "G5_SPLIT_K_LEGAL" in [k for k, ok in check_hardware_guardrails(T4.hw, bad_sched, PREFILL) if not ok]

    # 3) Padded RAM accounting rejects tight T4 INT8 M=1 (mandatory 32-row pad > 4500 B).
    tiny_main = replace(T4.hw.memory.main_level(), full_hit_bytes=5000, partial_hit_tail_bytes=5000)
    tiny_mem = replace(T4.hw.memory, levels=(tiny_main, *(l for l in T4.hw.memory.levels if l.kind != "main")))
    tiny_hw = replace(T4.hw, memory=tiny_mem)
    with pytest.raises(ValueError, match="G10_RAM_BUDGET"):
        solve_hardware_plan(tiny_hw, WorkloadQuery(M=1, N=64, K=64, allowed_dtypes=("s8",)))

    # 4) FP8 library measurement without explicit atom/tile geometry is not exposed as 4096^3 atom.
    report = _t4_receipt()
    report["precision_cliff"]["rows"].append(dict(
        dtype="fp8", supported=True, verified=True, m=4096, n=4096, k=4096,
        teraops_s=120., timing_us=dict(median=1100.)))
    for read in _receipt_readers(report, tmp_path):
        assert all(a.a_dtype != "fp8" for a in read().atoms)

    # 5) Residual P2.1: v6e BF16 M=1 issues full 256-row MXU work in SelkieSim.
    v6e = PROFILES["tpu_v6e_1"]
    layer = TransformerLayerSpec(256, 256, 256, 256, 256, 2, 2, 128, ctx=256, M=1, dtype="bf16")
    cost = SelkieSim(v6e).predict_transformer_layer(layer)
    assert cost.total_ms > 0 and cost.qkv_ms >= 33_554_432 / (1e9 * 610.) * 0.5

    # 6) col_panel64 RAM admission accounts for 64-column padded weight width (N=65 -> 128 cols).
    m5_hw = PROFILES["m5_ultra_80c"].knowledge
    tight_hw = _change_level(m5_hw, "main", full_hit_bytes=200_000)
    tight_q = WorkloadQuery(M=1, N=65, K=2304, allowed_dtypes=("s8",), packing="prepacked",
                            split_k_candidates=(1,), fused_epilogue=False)
    live_tight = _change_level(selkie.resolve_profile("m5_ultra_80c").knowledge, "main", full_hit_bytes=200_000)
    with pytest.raises(ValueError, match="G10_RAM_BUDGET"):
        solve_hardware_plan(live_tight, tight_q)
    base_plan = solve_hardware_plan(m5_hw, tight_q)
    col_plan = replace(base_plan, layout="col_panel64", schedule=replace(base_plan.schedule, layout="col_panel64"))
    assert dict(check_hardware_guardrails(tight_hw, col_plan, tight_q))["G10_RAM_BUDGET"] is False
