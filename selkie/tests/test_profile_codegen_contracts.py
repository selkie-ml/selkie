"""CPU contracts for profile selection, physical bytes and emitted entry points."""
from dataclasses import replace
import json
from math import inf, prod
from pathlib import Path

import numpy as np
import pytest

from selkie import dsl, models
from selkie.backends.cuda_cute.ops_cuh import ROUND_CONTROL_BLOCK_BYTES, pack_round_control_block
from selkie.codegen import BACKEND_TARGETS, emit_program, schedule_program
from selkie.codegen.common import MSL_4_1
from selkie.contracts import VerificationError
from selkie.ir import WeightSpec
from selkie.lower import execution_plan, fusion, fusion_cost as cost, sku_planner
from selkie.lower.auto_fuse import run_auto_fusion_pipeline
from selkie.lower.execution_ir import RCB_SIZE, RoundControlBlock
from selkie.lower.plan import auto_fuse_cuda_model
from selkie.lower.subgraph_ir import (
    Load, ReductionStage, RowOrBlockReduce, Store, SubgraphProgram, Tensor,
)
from selkie.lower.template_compile import prepare_fusion
from selkie.lower.tpu_plan import auto_fuse_tpu_model
from selkie.model_sim import resolve_profile
from selkie.target import HARDWARE_PROFILES, REFERENCE_TARGET_PROFILES, replace_profile_consistent
from .test_w35_dag_scheduler import _build, _epoch, _op


TABLES = Path(__file__).resolve().parents[1] / "tables"


@pytest.fixture(scope="module")
def model():
    return models.llama3_8b(layers=1)


@pytest.mark.parametrize("backend", ("msl", "hip", "cuda", "pallas"))
def test_backend_defaults(model, backend):
    result = run_auto_fusion_pipeline(model, backend=backend, emit_numcheck=False)
    assert result.target_spec == BACKEND_TARGETS[backend]


@pytest.mark.parametrize("sku, name", [
    ("t4", "sm_75"), ("a100", "sm_80"), ("l4", "sm_89"),
    ("h100", "sm_90"), ("b200", "sm_100a"), ("sm103", "sm_103a"),
])
def test_cuda_profile_targets(model, sku, name):
    profile = resolve_profile(sku)
    opaque = replace(profile.key, sku="anonymous", arch="opaque", device_uuid="offline")
    limited = replace_profile_consistent(profile, key=opaque, shared_bytes=24 << 10)
    # Raw hardware records can lose the partition needed to infer the SM family.
    tagged = replace(limited.knowledge, schedule_arch=profile.schedule_arch)
    for p, cap in ((profile, 49152), (limited, 24 << 10), (tagged, 24 << 10)):
        result = auto_fuse_cuda_model(model, profile=p, emit_numcheck=False)
        target = result.target_spec
        assert target.name == name
        assert target.max_tg_mem_bytes == target.hard_tg_mem_bytes == cap
        assert result.emitted_kernels[0].target == target


def test_profile_precedence_and_sealed_target(model):
    l4, a100 = resolve_profile("l4"), resolve_profile("a100")
    options = {"profile_or_hw": a100}
    result = auto_fuse_cuda_model(model, profile=l4, prefusion_kwargs=options, emit_numcheck=False)
    assert result.target_spec == BACKEND_TARGETS["sm_89"]
    assert result.fused_graph.cache_pressure.outer_cache_bytes == l4.cache_bytes
    assert options == {"profile_or_hw": a100}
    override = auto_fuse_cuda_model(model, profile=l4, target="sm_90", emit_numcheck=False)
    assert override.target_spec == BACKEND_TARGETS["sm_90"]

    prepared = prepare_fusion(model, profile_or_hw=l4, target=result.target_spec)
    assert auto_fuse_cuda_model(prepared, emit_numcheck=False).target_spec == result.target_spec
    with pytest.raises(VerificationError, match="stale fusion policy"):
        auto_fuse_cuda_model(prepared, target=override.target_spec)
    with pytest.raises(VerificationError, match="stale fusion policy"):
        auto_fuse_cuda_model(prepared, prefusion_kwargs=options)


def test_prefusion_hardware_and_scheduling(model):
    profile = replace_profile_consistent(resolve_profile("l4"), shared_bytes=20 << 10)
    hw = profile.knowledge
    plan = _build((_epoch(0, _op("first")),))
    result = auto_fuse_cuda_model(model, prefusion_kwargs={"profile_or_hw": hw},
                                  execution_plan=plan, emit_numcheck=False)
    assert result.dag_stats.epoch_count == 1
    assert result.target_spec == replace(BACKEND_TARGETS["sm_89"],
                                         max_tg_mem_bytes=20 << 10, hard_tg_mem_bytes=20 << 10)
    assert result.fused_graph.cache_pressure.outer_cache_bytes == profile.cache_bytes


def _copy_program(width, outputs=1):
    stores = tuple(Store(Tensor(f"out{i}", "md", "f32"), "x") for i in range(outputs))
    return SubgraphProgram(name="copy_rows", dims=(("m", 1), ("d", width)),
                           ops=(Load("x", Tensor("src", "md", "f32")), *stores))


def test_pallas_vmem_respects_profile_and_architecture(model):
    large = _copy_program(1 << 18)
    reference = REFERENCE_TARGET_PROFILES["tpu_v6e_1"]
    for profile in (reference, reference.knowledge):
        result = auto_fuse_tpu_model(model, profile=profile, programs=(large,), emit_numcheck=False)
        assert result.target_spec == BACKEND_TARGETS["v6e"]
        assert 16 << 20 < result.emitted_kernels[0].vmem_bytes <= 48 << 20

    for arch in ("v5e", "v6e"):
        profile = resolve_profile(arch)
        result = auto_fuse_tpu_model(model, profile=profile, emit_numcheck=False)
        assert result.target_spec.name == arch
        assert result.target_spec.vmem_limit_bytes == 16 << 20
        with pytest.raises(ValueError, match="VMEM"):
            auto_fuse_tpu_model(model, profile=profile, programs=(large,), emit_numcheck=False)

    for p in (replace(reference, hw=None, shared_bytes=12 << 20),
              replace(reference, hw=None, tpu=replace(reference.tpu, mosaic_limit_bytes=12 << 20))):
        result = auto_fuse_tpu_model(model, profile=p, emit_numcheck=False)
        assert result.target_spec.vmem_limit_bytes == 12 << 20


@pytest.mark.parametrize("backend, sku", [
    ("cuda", "v5e"), ("pallas", "l4"), ("msl", "h100"), ("hip", "v6e"),
])
def test_incompatible_architecture(model, backend, sku):
    with pytest.raises(ValueError, match=backend):
        run_auto_fusion_pipeline(model, backend=backend, profile_or_hw=resolve_profile(sku))


def test_unsupported_architecture_and_no_implicit_probe(model, monkeypatch):
    monkeypatch.setattr("selkie.model_sim.probe", lambda *_: pytest.fail("implicit probe"))
    p = resolve_profile("l4")
    unsupported = replace(p, key=replace(p.key, arch="sm120"), schedule_arch="sm120")
    with pytest.raises(ValueError, match="sm120"):
        auto_fuse_cuda_model(model, profile=unsupported)
    with pytest.raises(ValueError, match="TargetProfile"):
        auto_fuse_cuda_model(model, profile="auto")


@pytest.mark.parametrize("sku, cores, read, cache_mib, matrix", [
    ("m4_max_40c", 40, 380., 48, 5.), ("m4_pro_20c", 20, 215., 24, 2.5),
    ("m3_max_40c", 40, 330., 48, 4.3),
])
def test_apple9_cost_geometry(sku, cores, read, cache_mib, matrix):
    path = TABLES / "apple9.json"
    row = json.loads(path.read_text())["profiles"][sku]
    profile = resolve_profile(sku)
    p = cost.load_fusion_cost_profile_from_table(path, sku=sku)
    assert p == cost.load_fusion_cost_profile(profile)
    assert p.sku == sku and p.n_cores == row["cores"] == cores
    assert (p.dram_read_gbs, p.l2_bytes, p.matrix_tops) == (read, cache_mib << 20, matrix)
    assert p.max_regs_per_thread == profile.max_vgprs == row["max_vgprs"] == 80
    assert p.regs_per_core == profile.knowledge.execution.regs_per_core == 81920
    fp = cost.KernelFootprint(cores, 128, 0, 96, 0, 0, 0, 1024, True)
    occ = cost.compute_occupancy(fp, p)
    assert not occ.feasible and occ.occupancy_fraction == 0 and occ.limited_by == "regs"
    assert cost.estimate_kernel_body_us(fp, p) == inf
    assert cost.compute_occupancy(replace(fp, regs_per_thread=80), p).feasible


def test_apple_projection_limits_and_invalid_rows():
    for profiles in (HARDWARE_PROFILES, REFERENCE_TARGET_PROFILES):
        assert profiles["m4_max_40c"].max_vgprs == 80
        assert profiles["m5_ultra_80c"].max_vgprs == 128
    assert cost.load_fusion_cost_profile_from_table(TABLES / "apple10.json").max_regs_per_thread == 128
    row = json.loads((TABLES / "apple9.json").read_text())["profiles"]["m4_max_40c"]
    for sku, cores in (("unknown", 40), ("m5_max_40c", 40), ("m4_max_40c", 20)):
        with pytest.raises(ValueError, match="hardware profile"):
            cost.load_fusion_cost_profile_from_table({"profiles": {sku: dict(row, cores=cores)}})


@pytest.mark.parametrize("build, expected", [
    (models.llama3_8b, 4_517_404_672), (models.qwen3_30b_a3b, 17_217_925_120),
])
def test_nvfp4_model_bytes(build, expected):
    weights = [w for pack in build(codec="nvfp4").weight_packs for w in pack.weights]
    sizes = list(map(dsl.weight_spec_nbytes, weights))
    assert sum(sizes) == expected
    assert list(map(fusion._weight_nbytes, weights)) == sizes
    assert list(map(sku_planner._packed_bytes, weights)) == sizes


@pytest.mark.parametrize("width, row_bytes", [(128, 80), (256, 144), (384, 224)])
@pytest.mark.parametrize("prefix, role, gains", [
    ((8,), "none", 0), ((3, 8), "none", 0),
    ((3, 8), "moe_nvfp4_down", 12), ((3, 8), "moe_nvfp4_gu", 12),
])
def test_nvfp4_row_bytes(width, row_bytes, prefix, role, gains):
    w = WeightSpec("w", (*prefix, width), "nvfp4", 16, repack_role=role)
    expected = prod(prefix) * row_bytes + gains
    assert fusion._weight_nbytes(w) == sku_planner._packed_bytes(w) == dsl.weight_spec_nbytes(w) == expected


def test_metal_argument_budget_per_entry_point():
    split = ReductionStage("split_2pass", "d", 2, threads_per_group=128, merge_op="sum")
    ops = []
    for i in range(10):
        x, y = f"x{i}", f"y{i}"
        ops.extend((Load(x, Tensor(x, "md", "f32")),
                    RowOrBlockReduce(y, "sum", x, "d", reduction_stage=split),
                    Store(Tensor(f"out{i}", "m", "f32"), y)))
    program = SubgraphProgram(name="many_sums", dims=(("m", 1), ("d", 128)), ops=tuple(ops))
    schedule = schedule_program(program, MSL_4_1)
    assert len(schedule.bindings) + len(schedule.workspace) + 1 == 31
    kernel = emit_program(program, MSL_4_1)
    assert len(kernel.entry_points) == 11
    assert list(map(len, kernel.metadata["bindings"])) == [3] * 10 + [21]
    for target, limit in ((MSL_4_1, 20), (BACKEND_TARGETS["cuda"], 30), (BACKEND_TARGETS["hip"], 30)):
        with pytest.raises(ValueError, match="kernel argument budget exceeded"):
            emit_program(program, replace(target, max_args=limit))


def test_metal_single_stage_includes_active_m():
    signature, = emit_program(_copy_program(32, 28), MSL_4_1).metadata["bindings"]
    assert len(signature) == 30 and signature[-1] == "active_M"
    with pytest.raises(ValueError, match="kernel argument budget exceeded"):
        emit_program(_copy_program(32, 29), MSL_4_1)


@pytest.mark.parametrize("bucket", (2, 3, 5, 6, 7))
def test_cuda_illegal_buckets(bucket):
    with pytest.raises(ValueError, match="invalid active_M or bucket_M"):
        pack_round_control_block(bucket_m=bucket)


@pytest.mark.parametrize("active, bucket, span, ctx", [(1, 1, 0, 11), (3, 4, 30, 30), (8, 8, 0, 18)])
def test_cuda_round_control_bytes(active, bucket, span, ctx):
    raw = pack_round_control_block(
        pos=np.uint64(1025), active_m=np.int32(active), bucket_m=np.int64(bucket),
        ring_cursor=np.uint32(9), kv_span=np.int64(span), tokens=np.arange(8),
        anc=np.arange(-1, 7), row_pos=np.arange(10, 18), tree_mask=np.arange(1, 9))
    expected = RoundControlBlock(
        pos=1025, active_M=active, bucket_M=bucket, tree_depth=1, flash_splits=16,
        ring_cursor=9, kv_span=span, max_ctx=ctx, tokens=tuple(range(active)) + (-1,) * (8 - active),
        anc=tuple(range(-1, active - 1)) + (-2,) * (8 - active),
        row_pos=tuple(range(10, 10 + active)) + (0,) * (8 - active),
        tree_mask=tuple(range(1, 1 + active)) + (0,) * (8 - active))
    assert len(raw) == ROUND_CONTROL_BLOCK_BYTES == RCB_SIZE
    assert raw == expected.pack() and RoundControlBlock.unpack(raw) == expected
    assert raw[176:] == bytes(80)


def test_cuda_short_control_rows():
    block = RoundControlBlock.unpack(pack_round_control_block(active_m=3, bucket_m=4, tokens=(7,)))
    assert block.max_ctx == 3 and block.tokens == (7,) + (-1,) * 7
    assert block.anc == (-1,) * 3 + (-2,) * 5
    with pytest.raises(ValueError, match="ring_cursor"):
        pack_round_control_block(ring_cursor=1024)


def test_dead_launch_helper_removed():
    assert not hasattr(execution_plan, "_launch" + "_effects")
