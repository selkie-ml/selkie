"""Physical planning must survive display-only changes to device metadata."""
from dataclasses import replace

import pytest

import selkie
from selkie.ir import KernelSpec, TensorSpec, kernel_recipe
from selkie.lower.check import verify_typed_kernel
from selkie.lower.plan import lower
from selkie.lower.sku_planner import plan_sku_execution, select_backend_for_profile
from selkie.model_sim import backend_for_profile
from selkie.schedule import Schedule, load_v4, schedule_arch
from selkie.sim import SelkieSim, apply_metal4_overlay, load_metal4_overlay
from selkie.target import CalibrationCoeffs, HARDWARE_PROFILES, REFERENCE_TARGET_PROFILES, TargetProfile


def _rename(profile):
    key = replace(profile.key, backend="unknown", sku="opaque", arch="anonymous", device_uuid="new")
    return replace(profile, key=key)


@pytest.mark.parametrize("name", REFERENCE_TARGET_PROFILES)
@pytest.mark.parametrize("legacy_json", [False, True])
def test_renamed_schedule_roundtrip(name, legacy_json):
    original = REFERENCE_TARGET_PROFILES[name]
    legacy = original.to_dict()
    assert legacy.pop("schedule_arch") == original.key.arch
    assert TargetProfile.from_dict(legacy) == original
    record = _rename(original).to_dict()
    if legacy_json:
        for key in ("schedule_arch", "has_graph", "projection_fixture"):
            del record[key]
    renamed = TargetProfile.from_dict(record)
    assert renamed.schedule_arch == original.key.arch
    assert schedule_arch(renamed) == original.key.arch
    assert selkie.arch_laws(renamed) == selkie.arch_laws(original)
    assert selkie.dtype_pair_tiers(renamed) == selkie.dtype_pair_tiers(original)
    workload = dict(model_name="draft", model_bytes=1000, kv_bytes=1000)
    before = plan_sku_execution(original, **workload)
    assert plan_sku_execution(renamed, **workload) == replace(before, sku=renamed.key.sku)
    if original.tpu is None:
        assert load_v4(renamed) == load_v4(original)


@pytest.mark.parametrize("name", ["m4_max_40c", "m5_ultra_80c"])
@pytest.mark.parametrize("profiles", [REFERENCE_TARGET_PROFILES, HARDWARE_PROFILES])
def test_renamed_sparse_moe_default_overlay(name, profiles):
    original = profiles[name]
    model = selkie.qwen3_30b_a3b()
    from selkie.model_sim import calibrated_draft_profile
    with calibrated_draft_profile(model):
        before = selkie.optimize(model, original).best
        assert before.executable
        assert selkie.optimize(model, _rename(original)).best == before


@pytest.mark.parametrize("name", ["tpu_v5e_1", "tpu_v6e_1"])
def test_renamed_tpu_lowering(name):
    original = REFERENCE_TARGET_PROFILES[name]
    model = selkie.llama3_8b()
    plan = lower(model, original)
    assert len(plan.choices) == len(model.ops)
    assert lower(model, _rename(original)) == plan


@pytest.mark.parametrize("profiles", [REFERENCE_TARGET_PROFILES, HARDWARE_PROFILES])
def test_renamed_metal_typed_kernel_rejects_nax(profiles):
    spec = KernelSpec("post_qkv_prep", None, (TensorSpec("x", "float32", (128,)),),
                      (TensorSpec("dst", "float32", (128,), space="device"),),
                      dict(m=1, h=2, kv=1))

    def build(spec, sched):
        return kernel_recipe(spec, sched, grid=(4, 1, 1), sram={}, body=(), est_vgprs=80)

    original = profiles["m4_max_40c"]
    kernel = build(spec, Schedule(matmul_engine="nax"))
    for profile in (original, _rename(original)):
        with pytest.raises(ValueError, match="requires SIMD-group"):
            verify_typed_kernel(kernel, build_typed_kernel=build, profile=profile)


@pytest.mark.parametrize("overlap", [0., .5])
def test_renamed_graph_and_event_charges(overlap):
    p = REFERENCE_TARGET_PROFILES["a100_sm80"]

    def simulate(profile):
        coeffs = CalibrationCoeffs(profile.key, overlap_rho=(("head_child", overlap),))
        return SelkieSim(profile, coeffs).simulate_round(8, 2048, "greedy", 2.)

    before = simulate(p)
    assert simulate(_rename(p)) == before
    no_graph = replace(p, hw=replace(p.hw, sync=replace(p.hw.sync, has_graph=False)))
    assert before["overhead_ms"] - simulate(no_graph)["overhead_ms"] == pytest.approx(p.graph_us / 1000)
    no_events = replace(p, event_us=0., hw=replace(p.hw, sync=replace(p.hw.sync, event_us=0.)))
    expected = 2 * p.event_us / 1000 if overlap else 0.
    assert before["overhead_ms"] - simulate(no_events)["overhead_ms"] == pytest.approx(expected)


@pytest.mark.parametrize("runtime,graph_us,supported", [
    ("hybrid_icb4", 0., True), ("m4_direct", 2., False),
])
def test_custom_metal_overlay_graph_capability(runtime, graph_us, supported):
    overlay = load_metal4_overlay()
    overlay["runtimes"][runtime]["graph_us"] = graph_us
    for profiles in (HARDWARE_PROFILES, REFERENCE_TARGET_PROFILES):
        p, _, _ = apply_metal4_overlay(profiles["m5_ultra_80c"], runtime, overlay)
        sync = TargetProfile.from_dict(p.to_dict()).knowledge.sync
        assert sync.graph_launch_us == graph_us
        assert sync.has_graph is supported


@pytest.mark.parametrize("name", ["tpu_v6e_1", "a100_sm80"])
@pytest.mark.parametrize("keep_schedule", [False, True])
def test_metal_overlay_rejects_incompatible_capabilities(name, keep_schedule):
    p = REFERENCE_TARGET_PROFILES[name]
    forged = replace(p, key=replace(p.key, arch="apple10"),
                     schedule_arch=p.schedule_arch if keep_schedule else None)
    with pytest.raises(ValueError, match="requires an Apple Metal profile"):
        SelkieSim(forged, runtime="hybrid_icb4")


@pytest.mark.parametrize("runtime", ["m4_direct", "hybrid_icb4"])
@pytest.mark.parametrize("profiles", [REFERENCE_TARGET_PROFILES, HARDWARE_PROFILES])
def test_renamed_metal_overlays_and_guardrails(runtime, profiles):
    original = profiles["m5_ultra_80c"]
    renamed, _, _ = apply_metal4_overlay(_rename(original), runtime)
    assert select_backend_for_profile(renamed) == backend_for_profile(renamed) == "metal4_nax"
    assert selkie.dtype_pair_tiers(renamed) == selkie.dtype_pair_tiers(original)
    report = selkie.check_arch_guardrails(renamed, tile_m=16, tile_n=64, simdgroups=8)
    assert ("arch.G10", False) in report.namespaced_checks
    if renamed.hw is not None:
        # Even old anonymous records without the optional architecture field
        # retain their native Metal geometry when the graph mode changes.
        assert select_backend_for_profile(replace(renamed, schedule_arch=None)) == "metal4_nax"


def test_renamed_arch_laws_follow_measured_limits():
    p = _rename(REFERENCE_TARGET_PROFILES["m5_ultra_80c"])
    limits = p.hw.execution
    staged = tuple(law for law in limits.staging_laws if law.mode == "sram_staged")
    limits = replace(limits, staging_laws=staged, max_safe_ilp=1, k_call_spill_bytes=0)
    p = replace(p, hw=replace(p.hw, execution=limits))
    laws = selkie.arch_laws(p)
    assert not laws.direct_device_preferred and not laws.dynamic_k_in_loop_forbidden
    assert laws.staging_policy == "threadgroup_sram" and laws.max_accum_ilp == 1
    assert selkie.check_arch_guardrails(p, accum_ilp=2, dynamic_k_in_loop=True).failures == ("G10",)


def test_recognized_cuda_without_native_table():
    p = REFERENCE_TARGET_PROFILES["b200_sm100"]
    unsupported = replace(p, key=replace(p.key, arch="sm120"))
    assert select_backend_for_profile(unsupported) == backend_for_profile(unsupported) == "cuda_cute"
    with pytest.raises(ValueError, match="Unsupported NVIDIA architecture"):
        plan_sku_execution(unsupported, model_name="draft", model_bytes=1, kv_bytes=1)
    assert not selkie.optimize(selkie.llama3_8b(), unsupported).best.executable
