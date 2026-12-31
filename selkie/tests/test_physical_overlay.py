"""Physical overlay contracts, durable writes, and device isolation (G3)."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from selkie import target
from selkie.counters import KernelCounterRecord
from selkie.hw_bayes import _save_profile
from selkie.target import (CounterSample, PhysicalCalibrationOverlay, RegimeCalibration,
                           SkuFingerprint, SkuFingerprintMismatch, apply_tier_b_overlay,
                           load_physical_overlay, nvidia_profile_from_table, save_physical_overlay)


_MIG = SkuFingerprint("nvidia", "sm_103a", "nvidia b300 sxm6 ac mig 1g.34gb", 18, 15859712, 13)
_L4 = SkuFingerprint("nvidia", "sm_89", "nvidia l4", 58, 50331648, 13)
_PROFILE = nvidia_profile_from_table("b300_mig1g_sm103")
_REGIME = RegimeCalibration("gqa_paged_decode", "enabled", {"bw_gather_read_gbs": 236.},
                            logo_mape=.075, logo_regret=.011, n_groups=6, n_samples=24,
                            ci90={"bw_gather_read_gbs": (225., 247.)})
_OVERLAY = PhysicalCalibrationOverlay(_MIG, {"bw_stream_read_gbs": 777., "bw_write_gbs": 814.,
                                            "tau_launch_us": .55, "raw_barrier_us": .42},
                                      (_REGIME,), True)


def test_g3_canonical_fingerprint_and_static_sample():
    assert _MIG.device_key_sha256 == "b4437e43e3326d265f6df325b216a1426a72b07dac0a8fd8b964ac1f8dec6c27"
    assert _L4.device_key_sha256 == "c6125027c3adc12ba574d76e4dbfe13c19fd1b824aa270f8acb12844cbe02ba1"
    assert _MIG.matches(SkuFingerprint.from_dict(_MIG.to_dict()))
    attrs = {"grid": [8, 1, 1], "static": {"registers": 116}}
    row = CounterSample("tier0_calibration", _MIG, "gqa_paged_decode", "shape", "direct", static_attrs=attrs)
    attrs["grid"][0] = 9
    assert row.static_attrs["grid"][0] == 8
    assert row.record is row.duration_us is row.perturbation_pct is None
    assert CounterSample.from_dict(json.loads(json.dumps(row.to_dict()))) == row
    record = KernelCounterRecord("a", "b", "in_situ_whole_graph", 10.)
    captured = replace(row, record=record, duration_us=10.)
    assert captured.to_dict()["record"] == record.to_dict()
    assert CounterSample.from_dict(captured.to_dict()) == captured
    for edits in (dict(tier="tier0"), dict(duration_us=0.), dict(duration_us=True),
                  dict(raw_us=(float("inf"),)), dict(static_attrs={"bad": float("nan")}),
                  dict(schema="old"), dict(parity_ok=1), dict(diagnostic_only=0)):
        with pytest.raises(ValueError):
            replace(row, **edits)


@pytest.mark.parametrize("edits", [
    dict(n_cores=False), dict(n_cores=0), dict(l2_bytes=True), dict(driver_major=1.),
    dict(driver_major=-1), dict(l2_bytes=-1), dict(vendor=" "), dict(arch=1),
    dict(norm_device_name=" NVIDIA  L4 "),
])
def test_fingerprint_strict_types(edits):
    with pytest.raises(ValueError):
        replace(_MIG, **edits)


@pytest.mark.parametrize("edits", [
    dict(vendor="other"), dict(arch="sm_100a"), dict(norm_device_name="nvidia b300"),
    dict(n_cores=148), dict(l2_bytes=15859713), dict(driver_major=14),
])
def test_g3_each_identity_field_blocks_load_and_application(tmp_path, edits):
    other = replace(_MIG, **edits)
    assert not _MIG.matches(other) and _MIG.sku_id != other.sku_id
    path = save_physical_overlay(_OVERLAY, tmp_path / "device.json")
    with pytest.raises(SkuFingerprintMismatch):
        load_physical_overlay(path, other)
    with pytest.raises(SkuFingerprintMismatch):
        apply_tier_b_overlay(_PROFILE, replace(_OVERLAY, accepted=False), expected_sku=other)


@pytest.mark.parametrize("sku,other", [(_MIG, _L4), (_L4, _MIG)])
def test_g3_device_isolation(tmp_path, sku, other):
    overlay = replace(_OVERLAY, sku=sku)
    path = save_physical_overlay(overlay, tmp_path / "profile.json")
    with pytest.raises(SkuFingerprintMismatch):
        load_physical_overlay(path, expected_sku=other)


@pytest.mark.parametrize("key", [
    "l2_bytes", "cache_bytes", "n_cores", "key", "smem_cap", "shared_bytes",
    "warp_size", "max_threads", "max_vgprs", "has_pdl", "has_graph", "dram_read_gbs",
    "fusion_cost_v1", "bw_gather_read_gbs", "by_sku",
])
def test_tier_b_allowlist(key):
    with pytest.raises(ValueError):
        replace(_OVERLAY, tier_b_params={key: 1.})
    data = _OVERLAY.to_dict()
    del data["payload_sha256"]
    with pytest.raises(ValueError):
        PhysicalCalibrationOverlay.from_dict(data | {key: 1.})


def test_tier_b_flat_and_nested_changes_only():
    edited = apply_tier_b_overlay(_PROFILE, _OVERLAY, expected_sku=_MIG)
    main, sync = edited.hw.memory.main_level(), edited.hw.sync
    assert main.read_gbs == edited.dram_read_gbs == 777.
    assert main.write_gbs == edited.dram_write_gbs == 814.
    assert sync.issue_us == edited.issue_us == .55
    assert sync.serial_drain_us == pytest.approx(edited.serial_drain_us) == .42
    for key in ("cache_bytes", "key", "shared_bytes", "warp_size", "max_threads", "max_vgprs",
                "has_pdl", "has_graph", "dram_rw_gbs", "matrix_tops"):
        assert getattr(edited, key) == getattr(_PROFILE, key)
    assert edited.hw.execution == _PROFILE.hw.execution
    assert edited.hw.memory.outer_cache() == _PROFILE.hw.memory.outer_cache()
    sku = SkuFingerprint.from_target_profile(_PROFILE, driver_major=13)
    assert apply_tier_b_overlay(_PROFILE, replace(_OVERLAY, sku=sku)) == edited
    with pytest.raises(SkuFingerprintMismatch):
        apply_tier_b_overlay(nvidia_profile_from_table("l4_24gb_sm89"), _OVERLAY, expected_sku=_MIG)
    with pytest.raises(ValueError, match="rejected"):
        apply_tier_b_overlay(_PROFILE, replace(_OVERLAY, accepted=False), expected_sku=_MIG)


def test_g3_protected_tables_direct_and_symlink(tmp_path):
    protected = tmp_path / "selkie" / "tables"
    protected.mkdir(parents=True)
    link = tmp_path / "alias"
    link.symlink_to(protected, target_is_directory=True)
    dest = tmp_path / "file.json"
    dest.symlink_to(protected / "device.json")
    for path in (protected / "file.json", link / "new" / "file.json", dest,
                 Path(target.__file__).resolve().parent / "tables" / "forbidden.json"):
        with pytest.raises(ValueError, match="selkie/tables"):
            save_physical_overlay(_OVERLAY, path)
    assert not list(protected.iterdir())
    outside = tmp_path / "outside.json"
    (protected / "device.json").symlink_to(outside)
    with pytest.raises(ValueError, match="selkie/tables"):
        save_physical_overlay(_OVERLAY, dest)
    assert not outside.exists()


def test_atomic_round_trip_and_hash_integrity(tmp_path):
    path = save_physical_overlay(_OVERLAY, tmp_path / "new" / "overlay.json")
    assert list(path.parent.iterdir()) == [path]
    data = json.loads(path.read_text())
    assert not set(data) & {"fusion_cost_v1", "by_sku", "dram_read_gbs", "bw_gather_read_gbs"}
    assert data["payload_sha256"] == _OVERLAY.payload_sha256
    assert data["sku_fingerprint_sha256"] == _MIG.device_key_sha256
    assert load_physical_overlay(path, _MIG) == _OVERLAY
    assert set(data["cusum_state"]) >= {"s_pos", "s_neg", "n_clean_batches", "suspect_batches",
                                       "driver_major", "status"}
    for key, value in (("schema", "old"), ("sku_fingerprint_sha256", "0"*64), ("accepted", False),
                       ("payload_sha256", ""), ("payload_sha256", None)):
        with pytest.raises(ValueError):
            PhysicalCalibrationOverlay.from_dict(data | {key: value})
    for invalid in ("NaN", "Infinity", "-Infinity", "1e999"):
        path.write_text(json.dumps(data).replace("777.0", invalid))
        with pytest.raises(ValueError):
            load_physical_overlay(path)
    data["tier_b_params"]["bw_stream_read_gbs"] = 236.
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="payload_sha256"):
        load_physical_overlay(path)


@pytest.mark.parametrize("failure", ["fsync", "validate", "replace"])
def test_failed_save_preserves_prior_bytes(tmp_path, monkeypatch, failure):
    path = save_physical_overlay(_OVERLAY, tmp_path / "overlay.json")
    prior = path.read_bytes()
    fail = Mock(side_effect=OSError("injected failure"))
    if failure == "validate":
        monkeypatch.setattr(target, "load_physical_overlay", fail)
    else:
        monkeypatch.setattr(os, failure, fail)
    with pytest.raises(OSError, match="injected failure"):
        save_physical_overlay(replace(_OVERLAY, created_utc="2026-01-01T00:00:00Z"), path)
    assert fail.called and path.read_bytes() == prior and list(tmp_path.iterdir()) == [path]


def test_bayes_cache_write_failure_is_visible(tmp_path, monkeypatch):
    path = tmp_path / "hardware.json"
    path.write_bytes(b"prior")
    monkeypatch.setattr(os, "replace", Mock(side_effect=PermissionError("cache is read only")))
    with pytest.raises(PermissionError, match="read only"):
        _save_profile(path, _PROFILE)
    assert path.read_bytes() == b"prior" and list(tmp_path.iterdir()) == [path]


def test_directory_sync_error_after_publication_is_visible(tmp_path, monkeypatch):
    path = tmp_path / "overlay.json"
    sync = Mock(side_effect=[None, OSError("directory sync failed")])
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(OSError, match="directory sync failed"):
        save_physical_overlay(_OVERLAY, path)
    assert sync.call_count == 2 and load_physical_overlay(path, _MIG) == _OVERLAY


def test_g3_no_optional_runtime_import_attempts(tmp_path):
    program = """
import sys
attempted = []
class Guard:
    def find_spec(self, fullname, *args):
        if fullname.partition('.')[0] in ('torch', 'scipy'):
            attempted.append(fullname)
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
import selkie.target, selkie.counters, selkie.calibrate, selkie.hw_bayes
from selkie.target import (CounterSample, SkuFingerprint, load_physical_overlay,
                           nvidia_profile_from_table, save_physical_overlay)
from selkie.calibrate import PhysicalCalibrator
profile = nvidia_profile_from_table('l4_24gb_sm89')
sku = SkuFingerprint.from_target_profile(profile)
rows = [CounterSample('tier0_calibration', sku, 'dense_stream', str(i), 'read',
                      100.*i, 0., static_attrs={'shape_bytes': 26_000_000*i}) for i in range(1, 5)]
overlay = PhysicalCalibrator().fit(rows, sku, profile)
assert overlay.accepted
assert load_physical_overlay(save_physical_overlay(overlay, sys.argv[1]), sku) == overlay
assert not attempted, attempted
"""
    subprocess.run([sys.executable, "-B", "-c", program, str(tmp_path / "overlay.json")],
                   cwd=Path(__file__).resolve().parents[2], check=True)
