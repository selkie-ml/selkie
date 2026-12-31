"""Offline regression checks for profile edits, receipt ingestion and runtime overlays."""
from dataclasses import replace

import pytest

from selkie.backends.cuda_cute.probe_driver import _profile
from selkie.backends.metal_common.probe_driver import _profile as metal_profile
from selkie.hw_knowledge import hw_from_tpu_stage1_receipt
from selkie.lower.hw_solver import WorkloadQuery, solve_hardware_plan
from selkie.lower.tpu_schedule import load_tpu_v1
from selkie.model_sim import dtype_pair_tops, resolve_profile, simulate_model
from selkie.models import shortlist_decoder, sparse_decoder
from selkie.probe import SyntheticProbeDriver
from selkie.sensitivity import _scaled, analyze_sensitivity
from selkie.sim import SelkieSim, apply_metal4_overlay, load_metal4_overlay
from selkie.target import REFERENCE_TARGET_PROFILES as REFS, TargetProfile, replace_profile_consistent
from selkie.tests.test_hw_knowledge import _t4_receipt


@pytest.mark.parametrize("explicit", [False, True])
def test_tpu_geometry_and_limits_follow_flat_and_nested_edits(explicit):
    original = REFS["tpu_v6e_1"] if explicit else resolve_profile("v6e")
    profile = replace_profile_consistent(original, shared_bytes=8 << 20)
    assert profile.tpu.mosaic_limit_bytes == profile.knowledge.memory.scratchpad().alloc_cap_bytes == 8 << 20
    with pytest.raises(ValueError, match="shared_bytes"):
        replace_profile_consistent(profile, tpu=profile.tpu, shared_bytes=1 << 20)
    key = "s8_issued_256x256x256"
    rate = profile.matrix_rate_exact(key)
    extra = (("s8_issued_4096x4096x4096", rate / 2),)
    caps = replace(profile.tpu, mxu_dim=128, small_m_rates=profile.tpu.small_m_rates + ((key, rate),))
    updated = replace_profile_consistent(profile, tpu=caps, matrix_tops=profile.matrix_tops + extra)
    for rates in (updated.matrix_tops, updated.tpu.small_m_rates):
        assert key not in dict(rates)
        assert dict(rates)["s8_issued_128x128x128"] == rate
    assert updated.matrix_rate_exact(extra[0][0]) == rate / 2
    atom = next(a for a in updated.knowledge.atoms if a.b_dtype == "s8")
    assert atom.resident_tops == rate and atom.sustained_tops == rate / 2
    assert atom.atom_m == atom.atom_n == atom.atom_k == 128
    assert simulate_model(sparse_decoder(), updated, m=8).tok_per_s > 0
    assert TargetProfile.from_dict(updated.to_dict()) == updated


@pytest.mark.parametrize("arch", ["v5e", "v6e"])
@pytest.mark.parametrize("explicit", [False, True])
def test_tpu_sensitivity_moves_staging_and_respects_mosaic_ceiling(arch, explicit):
    profile = REFS[f"tpu_{arch}_1"] if explicit else resolve_profile(arch)
    larger = _scaled(profile, "cache_bytes", 1.1)
    maximum = load_tpu_v1(larger).max_vmem_limit_bytes
    assert larger.shared_bytes == min(round(profile.shared_bytes * 1.1), maximum)
    assert larger.knowledge.memory.scratchpad().alloc_cap_bytes == larger.shared_bytes
    faster = _scaled(profile, "matrix_tops", 1.1)
    for codec in ("bf16", "s8", "q4_g64", "nvfp4"):
        query = WorkloadQuery(M=64, N=1024, K=2048, allowed_dtypes=(codec,),
                              packing="prepacked" if codec in ("q4_g64", "nvfp4") else "unpacked")
        before = dict(solve_hardware_plan(profile, query).rationale)
        after = dict(solve_hardware_plan(faster, query).rationale)
        assert after["staging_tops"] == pytest.approx(before["staging_tops"] * 1.1)
        assert after["compute_us"] == pytest.approx(before["compute_us"] / 1.1)


def test_staging_efficiency_survives_a_partial_rate_edit():
    profile = REFS["a100_sm80"]
    original = profile.hw.execution
    laws = tuple(replace(law, realized_tops=law.realized_tops / 2) for law in original.staging_laws)
    profile = replace(profile, hw=replace(profile.hw, execution=replace(original, staging_laws=laws)))
    rows = tuple((k, v * 1.1 if k == "s8" else v) for k, v in profile.matrix_tops)
    updated = replace_profile_consistent(profile, matrix_tops=rows)
    for old, new in zip(laws, updated.hw.execution.staging_laws, strict=True):
        factor = 1.1 if old.dtype_key == "s8" else 1.
        assert new.realized_tops == pytest.approx(old.realized_tops * factor)


def test_signed_drain_identity_delta_and_physical_bounds():
    reference = REFS["tesla_t4_sm75"]
    measured = _profile(_t4_receipt())
    assert measured.serial_drain_us == reference.serial_drain_us == pytest.approx(1.133333619994422)
    for p in (reference, measured):
        raw = p.hw.sync.serial_drain_us
        assert raw < 0 and p.issue_us + raw == pytest.approx(p.serial_drain_us)
        assert replace_profile_consistent(p, serial_drain_us=p.serial_drain_us) == p
        for field in ("serial_drain_us", "issue_us"):
            assert _scaled(p, field, 1.) == p
        changed = replace_profile_consistent(p, serial_drain_us=p.serial_drain_us + .1)
        assert changed.hw.sync.serial_drain_us == pytest.approx(raw + .1)
        with pytest.raises(ValueError):
            replace_profile_consistent(p, issue_us=-raw)
        with pytest.raises(ValueError):
            replace_profile_consistent(p, issue_us=.2, serial_drain_us=p.serial_drain_us + .1)
    analyze_sensitivity(shortlist_decoder(), measured)


@pytest.mark.parametrize("source", ["reference", "receipt"])
def test_sensitivity_after_t4_issue_reduction(source):
    original = REFS["tesla_t4_sm75"] if source == "reference" else _profile(_t4_receipt())
    profile = _scaled(original, "issue_us", .8)
    dependent = profile.hw.sync.issue_us + profile.hw.sync.serial_drain_us
    assert 0 < dependent < min(profile.issue_us, profile.serial_drain_us)
    report = analyze_sensitivity(shortlist_decoder(), profile)
    proposals = {item.lever: item for item in report.next_20pct_table}
    for lever in ("issue_us", "serial_drain_us"):
        change = float(proposals[lever].required_change.rstrip("%")) / 100
        assert -dependent / getattr(profile, lever) - .00005 <= change < 0


def test_replayed_metal_rates_survive_overlay_and_mixed_peak():
    fixture, rows = SyntheticProbeDriver().probe()
    width = fixture.key.cores * 256
    wide = tuple(replace(r, shape=(width, 256), variant=r.variant + "_wide",
                         read_bytes=r.read_bytes * width, write_bytes=r.write_bytes * width)
                 for r in rows if r.kind == "dispatch")
    rows = tuple(r for r in rows if r.variant != "raw") + wide
    key = replace(fixture.key, backend="metal4_nax", device_uuid="measured")
    measured = metal_profile(key, (1024, 32768), fixture.ram_bytes, rows)
    int8 = measured.matrix_rate("s8")
    assert int8 == pytest.approx(23.99999606609409)
    mixed = replace(measured, matrix_tops=measured.matrix_tops + (("s8_i4_32x64x256_indep8", 235.),))
    for profile in (measured, mixed):
        overlay, _, _ = apply_metal4_overlay(profile, "hybrid_icb4")
        for p in (profile, overlay):
            assert dtype_pair_tops(p, "w8a8") == int8
            if profile is mixed:
                assert dtype_pair_tops(p, "w4a8") == 235.


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("key_changes", [{}, {"backend": "metal4_nax"}, {"device_uuid": "measured"}])
def test_apple_projection_requires_fixture_provenance(key_changes, legacy):
    original = resolve_profile("m5u")
    edited = replace(original, key=replace(original.key, **key_changes))
    expected = 24. if key_changes else 261.5
    assert dtype_pair_tops(edited, "w8a8") == expected
    data = edited.to_dict()
    if legacy:
        del data["projection_fixture"]
    profile = TargetProfile.from_dict(data)
    assert dtype_pair_tops(profile, "w8a8") == expected
    assert dtype_pair_tops(_scaled(profile, "matrix_tops", 1.1), "w8a8") == pytest.approx(expected * 1.1)


def test_anonymous_fixture_preserves_only_unchanged_compute_rates():
    original = resolve_profile("m5u")
    key = replace(original.key, backend="unknown", sku="opaque", arch="anonymous", device_uuid="new")
    anonymous = replace(original, key=key)
    assert dtype_pair_tops(anonymous, "w8a8") == 261.5
    assert dtype_pair_tops(_scaled(anonymous, "matrix_tops", 1.1), "w8a8") == pytest.approx(26.4)


@pytest.mark.parametrize("runtime", ["m4_direct", "direct_m4", "hybrid_icb4"])
@pytest.mark.parametrize("explicit", [False, True])
def test_metal_overlay_preserves_compute_and_throughput(runtime, explicit):
    original = REFS["m5_ultra_80c"] if explicit else resolve_profile("m5u")
    updated, _, _ = apply_metal4_overlay(original, runtime)
    assert (updated.hw is not None) is explicit
    assert dtype_pair_tops(updated, "w8a8") == dtype_pair_tops(original, "w8a8") == 261.5
    sync = updated.knowledge.sync
    assert (sync.issue_us, sync.serial_drain_us, sync.enc_switch_us) == (.1536, 2.7925, 0.)
    assert sync.has_graph == (runtime == "hybrid_icb4")
    spec = sparse_decoder()
    args = dict(m=8, runtime=runtime, use_calibrated_draft=False)
    before = simulate_model(spec, original, **args)
    assert simulate_model(spec, updated, **args).tok_per_s == pytest.approx(before.tok_per_s)


@pytest.mark.parametrize("target", ["v6e", "a100"])
@pytest.mark.parametrize("runtime", ["m4_direct", "direct_m4", "hybrid_icb4"])
def test_metal_runtime_rejected_on_other_accelerators(target, runtime):
    profile = resolve_profile(target)
    message = "Metal 4 runtime overlay requires an Apple Metal profile"
    with pytest.raises(ValueError, match=message):
        apply_metal4_overlay(profile, runtime)
    with pytest.raises(ValueError, match=message):
        SelkieSim(profile, runtime=runtime)
    for codec in ("bf16", "w4a8"):
        with pytest.raises(ValueError, match=message):
            simulate_model(shortlist_decoder(), profile, runtime=runtime, codec_override=codec)


def test_metal_calibration_is_a_snapshot():
    table = load_metal4_overlay()
    sim = SelkieSim(resolve_profile("m5u"), runtime="m4_direct", metal4_overlay=table)
    args = (8, 2048, "greedy", 2.)
    before = sim.simulate_round(*args)
    rt = table["runtimes"]["m4_direct"]
    rt["issue_us"] = 10.
    rt["host_us"]["8"]["greedy"] = 1000.
    assert sim.simulate_round(*args) == before
    assert sim.sensitivity(*args)["enc_switch_us"]["delta_ms"] == pytest.approx(0.)


MEM = dict(verdict="✓", hbm_read_gbs=682.46, vmem_4mib_gbs=3025.51)
MXU = dict(verdict="✓", mxu_bf16_tflops=117.52, mxu_s8_tops=209.93)


def test_tpu_receipt_validates_target_geometry_and_overrides():
    read = hw_from_tpu_stage1_receipt
    fields = dict(hbm_bytes=32 << 30, vmem_bytes=64 << 20, vmem_limit_bytes=1 << 20, mxu_dim=256)
    mem = MEM | dict(target=fields)
    hw = read(mem, MXU)
    assert hw.memory.main_level().full_hit_bytes == fields["hbm_bytes"]
    assert hw.memory.scratchpad().full_hit_bytes == fields["vmem_bytes"]
    assert hw.memory.scratchpad().alloc_cap_bytes == fields["vmem_limit_bytes"]
    assert hw.atoms[0].atom_k == fields["mxu_dim"]
    assert read(MEM | MXU, **fields) == read(mem, MXU, **fields) == hw
    assert read(dict(verdict="✓", arm2_ceilings=MEM | MXU | fields)) == hw
    for key, value in fields.items():
        with pytest.raises(ValueError, match=key):
            read(mem, MXU, **{key: value // 2})
        with pytest.raises(ValueError, match=key):
            read(mem, MXU | {key: value // 2})
    with pytest.raises(ValueError):
        read(MEM | dict(target="v5e"), MXU | dict(target="v6e"))
    with pytest.raises(ValueError, match="device_kind"):
        read(MEM | dict(target={"device_kind": "v5e"}), MXU | dict(target={"device_kind": "v6e"}))


@pytest.mark.parametrize("bad", [dict(synthetic=True), dict(errors=["failed"]), dict(failures=["failed"])])
def test_tpu_receipt_rejects_synthetic_or_failed_measurements(bad):
    for mem, mxu in ((MEM | bad, MXU), (MEM, MXU | bad), (MEM | MXU | bad, None)):
        with pytest.raises(ValueError):
            hw_from_tpu_stage1_receipt(mem, mxu)
