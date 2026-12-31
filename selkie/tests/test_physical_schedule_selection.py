"""End-to-end physical calibration replay and schedule pricing without device SDKs."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from selkie.lower.fusion_cost import load_fusion_cost_profile, select_qkv
from selkie.model_sim import resolve_profile
from selkie.target import (CounterSample, PhysicalCalibrationOverlay, RegimeCalibration,
                           SkuFingerprint, load_physical_overlay)


ROOT = Path(__file__).resolve().parents[2]
MIG = resolve_profile("b300_mig1g_sm103")
SKU = SkuFingerprint.from_target_profile(MIG, driver_major=13)
BLOCKED_MAIN = """
import sys
attempts = []
class BlockSDK:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in ('torch', 'scipy'):
            attempts.append(fullname)
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockSDK())
from selkie.cli import main
status = main(sys.argv[1:])
assert not attempts, attempts
sys.exit(status)
"""


def _cli(*args, status=0):
    result = subprocess.run([sys.executable, "-B", "-c", BLOCKED_MAIN, *args, "--json"],
                            cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert result.returncode == status, (result.stdout, result.stderr)
    return json.loads(result.stdout)


def _samples():
    return [CounterSample("tier0_calibration", SKU, "dense_stream", str(i), "1", i * 100., 0.,
                          static_attrs={"shape_bytes": i * 80075000}).to_dict()
            for i in range(1, 6)]


def test_calibrate_and_consume_offline(tmp_path):
    samples = tmp_path / "stream.jsonl"
    samples.write_text("\n".join(map(json.dumps, _samples())))
    out = tmp_path / "overlay.json"
    fit = ("calibrate", "--from-counters", samples, "--target", MIG.key.sku)
    validation = _cli(*fit, "--validate-only", "--out", out)
    assert validation["accepted"] and not out.exists()
    assert _cli(*fit, "--out", out) == validation
    accepted = load_physical_overlay(out, expected_sku=SKU)
    assert accepted.to_dict() == validation
    assert accepted.tier_b_map()["bw_stream_read_gbs"] == pytest.approx(800.75, rel=.001)
    assert _cli("calibrate", "--from-receipts", out, "--target", MIG.key.sku,
                "--validate-only") == validation
    options = ("training_moe", "--target", MIG.key.sku, "--physical-overlay", out)
    assert _cli("sim", *options, "--ctx", "32")["gpu_ms_per_round"] > 0
    assert _cli("train-sim", *options, "--seq-len", "32")["step_ms"] > 0
    search = _cli("optimize", *options, "--ctx", "32", "--m", "1", "--no-codec-search")
    assert search["target"] == MIG.key.sku and search["pareto_frontier"]
    error = _cli("sim", "training_moe", "--target", "l4_24gb_sm89", "--physical-overlay", out, status=1)
    assert "SkuFingerprintMismatch" in error["error"]
    error = _cli("sim", "training_moe", "--platform", "apple10_cpu_ane", "--physical-overlay", out, status=1)
    assert "--platform" in error["error"]


def test_calibration_publication_guards(tmp_path):
    samples = tmp_path / "samples.json"
    rows = _samples()
    samples.write_text(json.dumps({"samples": rows}))
    out = tmp_path / "accepted.json"
    fit = ("calibrate", "--from-counters", samples)
    assert "--out is required" in _cli(*fit, status=1)["error"]
    assert _cli(*fit, "--out", out)["accepted"]
    original = out.read_bytes()
    protected = Path("selkie/tables/evil.json")
    assert not (ROOT / protected).exists()
    assert "protected" in _cli(*fit, "--out", protected, status=1)["error"]
    assert not (ROOT / protected).exists()
    rows[0]["perturbation_pct"] = 4.
    samples.write_text(json.dumps(rows))
    rejected = _cli(*fit, "--out", out, status=1)
    assert not rejected["accepted"] and "PERTURBATION_EXCEEDED" in rejected["rejection_reasons"]
    assert out.read_bytes() == original
    rows[0]["perturbation_pct"] = None
    samples.write_text(json.dumps(rows))
    assert "PERTURBATION_MISSING" in _cli(*fit, "--validate-only", status=1)["rejection_reasons"]
    assert _cli("calibrate", "--from-receipts", samples, "--allow-unmeasured-perturbation",
                "--validate-only")["accepted"]


def test_calibration_rejects_mixed_devices_and_unknown_inputs(tmp_path):
    samples = tmp_path / "batch.json"
    rows = _samples()
    rows[-1]["sku"]["driver_major"] += 1
    samples.write_text(json.dumps(rows))
    fit = ("calibrate", "--from-counters", samples, "--validate-only")
    assert "SkuFingerprintMismatch" in _cli(*fit, status=1)["error"]
    assert "unknown offline target" in _cli(*fit, "--target", "cuda_cute", status=1)["error"]
    samples.write_text(json.dumps({"schema": "unknown"}))
    assert "schema" in _cli("calibrate", "--from-receipts", samples, "--validate-only", status=1)["error"]


def test_qkv_decision_uses_streaming_weights_with_gqa_attached():
    overlay = PhysicalCalibrationOverlay(SKU, {"bw_stream_read_gbs": 800.75}, (), True)
    regime = RegimeCalibration("gqa_paged_decode", "enabled", {"bw_gather_read_gbs": 236.5})
    stream = load_fusion_cost_profile(MIG, physical=overlay)
    both = load_fusion_cost_profile(MIG, physical=replace(overlay, regimes=(regime,)))
    gather = both.for_kernel_class("gqa_paged_decode")
    assert both.dram_read_gbs == 800.75 and gather.dram_read_gbs == 236.5
    dims = (1, 4096, 4096, 1024, (32 << 20, 8 << 20, 8 << 20))
    decision = select_qkv(stream, *dims)
    assert select_qkv(both, *dims) == decision
    assert select_qkv(gather, *dims) != decision
