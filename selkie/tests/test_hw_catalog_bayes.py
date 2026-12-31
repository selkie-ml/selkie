"""Offline hardware fixtures, statistical invariants and a live host sanity check."""
from collections import Counter
from dataclasses import FrozenInstanceError, replace
from importlib.resources import files
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest

from selkie import (BayesianHardwareModel, HardwareCatalog, SelkieSim, TargetProfile, cli,
                    detect_hardware, resolve_hardware, target_from_resolved_profile)
from selkie.hw_bayes import PARAM_NAMES, chi2_sf
from selkie.hw_catalog import ParamPrior, load_legacy_calibrated_tables
from selkie.hw_characterize import (CharacterizationResult, auto_characterize,
                                    get_characterizer, register_characterizer)
from selkie.hw_detect import HardwareProbeResult, parse_mig_slice, register_sdk_probe


@pytest.fixture(scope="module")
def catalog():
    return HardwareCatalog.load_default()


def probe(platform, name, **fields):
    return HardwareProbeResult(platform=platform, raw_name=name, confidence=1., **fields)


def offline(platform, **options):
    defaults = dict(system="Linux", machine="", runner=lambda argv: "", read_text=lambda path: "",
                    glob_paths=lambda pattern: [], environ={})
    return detect_hardware(platform, **(defaults | options))


def test_inventory_and_aliases(catalog):
    assert Counter(p.platform for p in catalog.priors) == {
        "apple_silicon": 38, "nvidia_cuda": 18, "amd_rocm": 8, "google_tpu": 4, "host_cpu": 7}
    assert {p.id for p in catalog.priors if p.calibrated} == {
        "m5_ultra_80c", "mi300x", "b300_mig_1g_34gb", "l4"}
    for p in catalog.priors:
        assert p.source and set(PARAM_NAMES) <= p.params.keys()
        for name in (p.id, p.display_name, *p.aliases):
            match = catalog.match_hardware(probe(p.platform, name))
            assert match.prior.id == p.id
        for value in p.params.values():
            if value is None:
                continue
            assert value.unit and 0 < value.mean <= (value.spec_ceiling or math.inf)
            if p.platform == "host_cpu":
                assert .3 <= value.sigma_log <= .6
            elif p.calibrated:
                assert .05 <= value.sigma_log <= .12
            else:
                assert .15 <= value.sigma_log <= .25
            mu, sigma = value.to_log_normal()
            assert math.exp(mu + sigma**2 / 2) == pytest.approx(value.mean)


def test_calibrated_data(catalog):
    rows = {p.id: p for p in catalog.priors}
    for name, expected in {
        "m5_ultra_80c": (1017.82, 1025.87, 1049.77, None, .1536, 4.06, 38.322),
        "mi300x": (4429.6, 4752.5, 3705.1, 6214.3, 1.50, 1.46, 6.88),
        "l4": (270, 255, 262, 1900, .4, 1.4, 1.2),
        "b300_mig_1g_34gb": (800.7, 858.6, 785.4, 1933.5, .6115, .3679, 2.053),
    }.items():
        p = rows[name]
        assert tuple(p.params[k] and p.params[k].mean for k in PARAM_NAMES[:4] + PARAM_NAMES[7:]) == expected
        assert p.params["dram_read_gbs"].spec_ceiling == p.metadata["chip_bw_gbs"]
    apple = rows["m5_ultra_80c"].metadata
    assert apple.items() >= dict(chip_bw_gbs=1228.8, gpu_port_bw_gbs=1111.55, has_nax=True,
                                 cpu_super_cores=12, cpu_perf_cores=24, has_sme2=True,
                                 ane_cores=32, tg_mem_occupancy_cliff_bytes=16384,
                                 tg_mem_max_bytes=32768, graph_us_hybrid_icb4=3.3,
                                 barrier_us_legacy_metal4_v1=2.7925,
                                 handoff_us_warm=38.322, overlapped_handoff_us=14.478,
                                 cold_handoff_us=273.9).items()
    mig = rows["b300_mig_1g_34gb"]
    assert (mig.compute_units, mig.memory_gib, mig.l2_mib, mig.shared_bytes) == (18, 30.5, 15.125, 232448)
    assert mig.metadata["pdl_us"] == 29.7 and mig.metadata["xor_ceiling_gbs"] == 827.75
    assert mig.params["dram_write_gbs"].spec_ceiling == 1000
    assert rows["mi300x"].metadata["mall_mib"] == 256
    assert rows["mi300x"].params["bf16_tops"].spec_ceiling == 1307
    assert rows["l4"].params["fp8_tops"].spec_ceiling == 242.5
    assert rows["rtx_3090"].params["fp4_tops"] is None
    assert rows["rtx_3090"].params["bf16_tops"].spec_ceiling == 35.6
    assert rows["rtx_4090"].params["bf16_tops"].spec_ceiling == 165.2
    assert rows["b300_sxm"].params["bf16_tops"].spec_ceiling == 2250
    tables = load_legacy_calibrated_tables()
    assert tables["apple10"]["profiles"]["m5_ultra_80c"]["cores"] == 80
    assert tables["nvidia_sm103_mig1g"]["shared_bytes"] == 232448
    assert tables["amd_gfx942_mi300x"]["profiles"]["mi300x_gfx942"]["partition"] == "VF"


@pytest.mark.parametrize("corrupt", [
    lambda d: d.update(schema_version=2), lambda d: d.update(platform="bad"),
    lambda d: d["skus"].append(d["skus"][0]), lambda d: d["skus"][0].pop("vendor"),
    lambda d: d["skus"][0].update(arch="invalid"), lambda d: d["skus"][0]["params"].pop("fp4_tops"),
    lambda d: d["skus"][0]["params"]["dram_read_gbs"].update(mean=1e6),
    lambda d: d["skus"][0]["params"]["dram_read_gbs"].update(sigma_log=0),
    lambda d: d["skus"][0]["params"]["dram_read_gbs"].pop("unit"),
    lambda d: d["skus"][0]["params"]["dram_read_gbs"].update(unit="TOPS"),
])
def test_invalid_schema(corrupt):
    doc = json.loads(files("selkie.tables.catalog").joinpath("google_tpu.json").read_text())
    corrupt(doc)
    with pytest.raises(ValueError):
        HardwareCatalog.from_dict(doc)


@pytest.mark.parametrize("value", [0, -1, math.inf, math.nan, True])
def test_invalid_parameters(value):
    for args in ((value, .2), (1., value), (1., .2, value)):
        with pytest.raises(ValueError):
            ParamPrior(*args)


@pytest.mark.parametrize("family,cores,peak", [
    ("M1", 7, 68), ("M1", 8, 68), ("M3 Max", 30, 300), ("M3 Max", 40, 400),
    ("M4 Max", 32, 410), ("M4 Max", 40, 546), ("M5 Ultra", 64, 1228.8), ("M5 Ultra", 80, 1228.8)])
def test_apple_bins(catalog, family, cores, peak):
    fields = {"hw.model": "Mac", "machdep.cpu.brand_string": "Apple " + family,
              "hw.memsize": str(64 << 30), "-json": json.dumps({"sppci_cores": str(cores)})}
    result = offline("apple_silicon", system="Darwin", machine="arm64", runner=lambda a: fields[a[-1]])
    p = catalog.match_hardware(result).prior
    assert result.memory_gib == 64 and p.compute_units == cores
    assert p.params["dram_rw_gbs"].spec_ceiling == peak
    if family == "M5 Ultra":
        assert p.params["bf16_tops"].mean == pytest.approx(132.3 * cores / 80)
        assert p.calibrated == (cores == 80)


@pytest.mark.parametrize("name,cap,memory,sku", [
    ("GeForce RTX 4090", "8.9", 24, "rtx_4090"), ("GeForce RTX 5090", "12.0", 32, "rtx_5090"),
    ("H100 80GB HBM3", "9.0", 80, "h100_sxm"), ("B300 SXM", "10.3", 288, "b300_sxm")])
def test_cuda_detection(catalog, name, cap, memory, sku):
    text = f"NVIDIA {name}, {cap}, {memory * 1024}, Disabled"
    result = offline("nvidia_cuda", runner=lambda a: "" if "-L" in a else text)
    p = catalog.match_hardware(result).prior
    assert (p.id, p.arch, p.memory_gib) == (sku, result.arch, result.memory_gib)


def test_mig_detection_and_scaling(catalog):
    def sample(label):
        listing = f"GPU 0: NVIDIA B300 (UUID: GPU-1)\n  MIG {label} Device 0: (UUID: MIG-1)"
        return offline("nvidia_cuda", runner=lambda a: listing if "-L" in a else
                       "NVIDIA B300, 10.3, 294912, Enabled")
    assert parse_mig_slice("MIG 3g.71gb Device") == (3, 71)
    assert parse_mig_slice("MIG unknown") is None
    p = catalog.match_hardware(sample("1g.34gb"))
    assert p.partition_kind == "mig" and p.prior.calibrated and p.prior.memory_gib == 30.5
    assert p.prior.params["dram_rw_gbs"].sigma_log > .08
    q = catalog.match_hardware(sample("3g.71gb"))
    parent = catalog.match_hardware(probe("nvidia_cuda", "B300 SXM")).prior
    assert q.partition_kind == "mig" and not q.prior.calibrated
    assert q.prior.params["dram_read_gbs"].mean == pytest.approx(parent.params["dram_read_gbs"].mean * 71/288)
    assert q.prior.params["bf16_tops"].sigma_log > parent.params["bf16_tops"].sigma_log
    assert q.prior.params["bf16_tops"].mean == pytest.approx(parent.params["bf16_tops"].mean * 3/7)
    observed = catalog.match_hardware(replace(sample("3g.71gb"), compute_units=54))
    assert observed.scale_factor == pytest.approx(54/148)


def test_identical_devices_have_distinct_cache_keys():
    listing = "GPU 0: NVIDIA L4 (UUID: GPU-a)\nGPU 1: NVIDIA L4 (UUID: GPU-b)"
    def device(index):
        return offline("nvidia_cuda", runner=lambda a: listing if "-L" in a else "",
                       environ={"CUDA_VISIBLE_DEVICES": str(index)})

    assert device(0).fingerprint != device(1).fingerprint
    assert device(0).fingerprint == device(0).fingerprint
    assert "GPU-a" not in json.dumps(device(0).to_dict())


@pytest.mark.parametrize("name,arch", [("Radeon RX 7900 XTX", "gfx1100"), ("RX 9070 XT", "gfx1201"),
                                       ("Strix Halo", "gfx1151"), ("MI300X", "gfx942"), ("MI355X", "gfx950")])
def test_rocm_detection(catalog, name, arch):
    result = offline("amd_rocm", runner=lambda a: json.dumps({"market_name": name}))
    assert catalog.match_hardware(result).prior.arch == arch


def test_rocm_partitions(catalog):
    props = "gfx_target_version 90402\nsimd_count 152\nsimd_per_cu 4\nnum_xcc 1\n"
    p = offline("amd_rocm", glob_paths=lambda _: ["/node/properties"],
                read_text=lambda path: props if path.endswith("properties") else "MI300X")
    assert p.arch == "gfx942" and p.compute_units == 38
    cpx = catalog.match_hardware(p)
    assert cpx.partition_kind == "cpx" and cpx.scale_factor == .125
    full = catalog.match_hardware(probe("amd_rocm", "MI300X"))
    vf = catalog.match_hardware(probe("amd_rocm", "AMD MI300X VF"))
    assert vf.partition_kind == "vf" and vf.notes
    assert vf.prior.params["dram_read_gbs"].sigma_log > full.prior.params["dram_read_gbs"].sigma_log
    reduced = catalog.match_hardware(probe("amd_rocm", "MI300X", compute_units=152, memory_gib=96))
    assert reduced.scale_factor == .5 and reduced.prior.memory_gib == 96


@pytest.mark.parametrize("v,cores,dim", [("v4", 2, 128), ("v5e", 1, 128), ("v5p", 2, 128), ("v6e", 1, 256)])
def test_tpu(catalog, v, cores, dim):
    result = offline("google_tpu", environ={"TPU_ACCELERATOR_TYPE": v+"-8", "TPU_CHIPS_PER_HOST_BOUNDS": "2,2,1"})
    p = catalog.match_hardware(result).prior
    assert result.diagnostics["chips_per_host"] == 4
    assert (p.arch, p.compute_units, p.metadata["mxu_dim"]) == (v, cores, dim)


@pytest.mark.parametrize("vendor,flags,arch", [
    ("Intel", "avx2", "x86_64_avx2"), ("Intel", "avx512f", "x86_64_avx512"),
    ("Intel", "avx512f amx_tile", "x86_64_amx_xeon"),
    ("AMD EPYC", "avx512f", "x86_64_epyc_genoa_turin"),
    ("Apple", "asimd bf16 i8mm", "arm64_neon"), ("NVIDIA", "sve2", "arm64_sve2_grace"),
    ("Apple", "asimd sme2", "arm64_apple_sme2")])
def test_host_isa(catalog, vendor, flags, arch):
    machine = "aarch64" if arch.startswith("arm") else "x86_64"
    text = f"Architecture: {machine}\nVendor ID: {vendor}\nFlags: {flags}"
    result = offline(None, runner=lambda a: text if a[0] == "lscpu" else "",
                     read_text=lambda path: "MemTotal: 1048576 kB" if path.endswith("meminfo") else "")
    assert result.platform == "host_cpu" and result.arch == arch and result.memory_gib == 1
    assert result.fingerprint and catalog.match_hardware(result).prior.id == arch
    if arch == "arm64_neon":
        assert set(result.diagnostics["isa_flags"]) == {"neon", "bf16", "i8mm"}


def test_structural_and_unknown(catalog):
    device = probe("nvidia_cuda", "hidden", arch="sm_89", compute_units=128, memory_gib=24)
    result = catalog.match_hardware(device)
    assert result.match_kind == "structural" and result.prior.id == "rtx_4090"
    assert result.confidence < 1 and result.prior.params["dram_read_gbs"].sigma_log > .25
    assert catalog.match_hardware(replace(device, arch="unknown")) is None
    assert catalog.match_hardware(replace(device, detection_failed=True)) is None


def test_probe_faults_and_sdk(catalog):
    def unavailable(*args):
        raise subprocess.TimeoutExpired("probe", 3)

    register_sdk_probe("nvidia_cuda", unavailable)
    try:
        assert offline("nvidia_cuda", runner=unavailable).detection_failed
        register_sdk_probe("nvidia_cuda", lambda: {"raw_name": "RTX 5090", "confidence": .9})
        result = offline("nvidia_cuda", allow_subprocess=False)
        assert result.source == "sdk" and catalog.match_hardware(result).prior.compute_units == 170
    finally:
        register_sdk_probe("nvidia_cuda", None)
    assert offline(None, runner=unavailable, read_text=unavailable, glob_paths=unavailable).detection_failed


@pytest.mark.parametrize("correlated", [False, True])
def test_closed_form_conditioning(catalog, correlated):
    p = catalog.match_hardware(probe("nvidia_cuda", "L4")).prior
    model = BayesianHardwareModel(p, correlated=correlated)
    assert "fp4_tops" not in model.names
    mu, cov = model.mu.copy(), model.cov.copy()
    np.linalg.cholesky(cov)
    assert cov[0, 1] == pytest.approx((.85 if correlated else 0) * .08**2)
    idx = [0, 2, model.names.index("bf16_tops")]
    h = np.eye(len(mu))[idx]
    noise = np.array([.03, .04, .05])
    y = np.array([285., 272., 105.])
    predictive = h @ cov @ h.T + np.diag(noise**2)
    residual = np.log(y) - h @ mu
    gain = cov @ h.T @ np.linalg.inv(predictive)
    observations = dict(zip((model.names[i] for i in idx), y))
    sigma = dict(zip(observations, noise))
    verdict = model.check_ood(observations, sigma)
    assert not verdict.wildly_off and verdict.df == 3
    assert verdict.mahalanobis_d2 == pytest.approx(residual @ np.linalg.solve(predictive, residual))
    for name, value in observations.items():
        model.update({name: value, "fp4_tops": 1.}, sigma)
    np.testing.assert_allclose(model.mu, mu + gain @ residual, atol=1e-12, rtol=0)
    np.testing.assert_allclose(model.cov, cov - gain @ h @ cov, atol=1e-12, rtol=0)
    result = model.posterior()
    read = result["dram_read_gbs"]
    assert read.n_eff == 1 and read.median == pytest.approx(math.exp(model.mu[0]))
    assert read.mean == pytest.approx(math.exp(model.mu[0] + model.cov[0, 0]/2))
    np.testing.assert_allclose(read.ci90, np.exp(model.mu[0] + np.array([-1, 1]) * 1.64485362695 * read.sigma_log))
    json.dumps(result.to_dict(), allow_nan=False)


def test_repeated_evidence(catalog):
    model = BayesianHardwareModel(catalog.match_hardware(probe("nvidia_cuda", "H100 SXM")).prior)
    previous = model.posterior()
    for i in range(1, 6):
        model.update({"dram_read_gbs": 3100.})
        current = model.posterior()
        for k in PARAM_NAMES[:3]:
            assert current[k].median > previous[k].median
            assert current[k].ci90[1] - current[k].ci90[0] < previous[k].ci90[1] - previous[k].ci90[0]
        assert current["dram_read_gbs"].n_eff == i
        assert current["dram_write_gbs"].n_eff == 0
        previous = current
    with pytest.raises(ValueError):
        model.update({"dram_read_gbs": 0})


@pytest.mark.parametrize("df,critical", list(enumerate([
    10.827566170663733, 13.815510557964274, 16.26623619623813, 18.46682695290317,
    20.515005652432873, 22.457744484825323, 24.321886347856854, 26.12448155837614,
    27.877164871256568, 29.58829844507442], start=1)))
def test_chi_square(df, critical):
    assert chi2_sf(critical, df) == pytest.approx(.001, abs=1e-13)
    assert chi2_sf(0., df) == 1 and chi2_sf(math.inf, df) == 0


def test_ratio_threshold_is_rate_only(catalog):
    prior = catalog.match_hardware(probe("nvidia_cuda", "RTX 4090")).prior
    model = BayesianHardwareModel(prior)
    for k, expected in [("issue_us", False), ("dram_rw_gbs", True)]:
        v = model.check_ood({k: model.posterior()[k].median * 1.5}, .3)
        assert v.max_ratio == pytest.approx(1.5)
        assert v.wildly_off == expected and v.max_abs_z < 3.5 and v.chi2_tail_p > .001


def test_joint_tail_and_single_coordinate_thresholds(catalog):
    p = catalog.match_hardware(probe("nvidia_cuda", "L4")).prior
    model = BayesianHardwareModel(p)
    centers = {k: m.median for k, m in model.posterior().params.items()}
    opposing = {"dram_read_gbs": centers["dram_read_gbs"] * math.exp(.2),
                "dram_write_gbs": centers["dram_write_gbs"] * math.exp(-.2)}
    joint = model.check_ood(opposing, .01)
    assert joint.wildly_off and joint.reason == "chi2_tail"
    centers["issue_us"] *= math.exp(3.6 * math.hypot(.08, .05))
    single = model.check_ood(centers, .05)
    assert single.wildly_off and single.reason == "max_abs_z"


def test_missing_detector_result(monkeypatch):
    monkeypatch.setattr("selkie.hw_bayes.detect_hardware", lambda: None)
    result = resolve_hardware(probe_runner=lambda _: {"dram_read_gbs": 25.}, use_cache=False)
    assert result.probe.detection_failed and result.prior_discarded
    assert result.posterior["dram_read_gbs"].median == pytest.approx(25.)


@pytest.mark.parametrize("device,actual,reason", [
    (probe("nvidia_cuda", "H100 SXM"), 600., "out_of_distribution"),
    (probe("apple_silicon", "Apple M5 Ultra"), 100., "out_of_distribution"),
    (offline("amd_rocm", read_text=lambda p: "corrupt", glob_paths=lambda p: ["/node/properties"]),
     18., "detection_failed"),
    (probe("unknown", "unlisted"), 125., "no_match"),
])
def test_reset_uses_only_live_data(device, actual, reason):
    calls = []

    def run(p):
        calls.append(p)
        return {"dram_read_gbs": actual, "dram_rw_gbs": .95 * actual}

    result = resolve_hardware(device, observations={"dram_read_gbs": actual * 1.1},
                              probe_runner=run, use_cache=False)
    assert calls == [device]
    assert result.prior_discarded and result.fallback_reason == reason
    if reason == "out_of_distribution":
        assert result.ood_verdict.wildly_off and result.ood_verdict.worst_metric == "dram_read_gbs"
    else:
        assert result.match is None
    assert result.provenance == "auto_characterized_fallback"
    assert set(result.posterior.params) == {"dram_read_gbs", "dram_rw_gbs"}
    assert result.posterior["dram_read_gbs"].median == pytest.approx(actual, rel=1e-12)
    assert result.posterior["dram_rw_gbs"].sigma_log <= .05
    assert target_from_resolved_profile(result).dram_read_gbs == pytest.approx(actual, rel=.05)


def test_force_and_registered_runner():
    device = probe("nvidia_cuda", "L4")

    def run(p, *, budget_s):
        assert p == device and 0 < budget_s <= 5
        return CharacterizationResult(p.platform, {"dram_read_gbs": 271.}, .02, .1, {}, 42.)

    register_characterizer(device.platform, run)
    try:
        assert get_characterizer(device.platform) is run
        result = resolve_hardware(device, probe_fn=auto_characterize, use_cache=False)
        assert result.provenance == "bayesian_updated" and not result.ood_verdict.wildly_off
        forced = resolve_hardware(device, force_characterize=True, use_cache=False)
        assert forced.fallback_reason == "forced" and forced.prior_discarded
        assert forced.posterior["dram_read_gbs"].median == pytest.approx(271)
    finally:
        register_characterizer(device.platform, None)


@pytest.mark.parametrize("flag,options", [
    ("OFF", {}), ("0", {}), ("False", {}), ("no", {}), ("on", {"read_only": True}),
    ("on", {"use_cache": False})])
def test_disabled_cache(monkeypatch, tmp_path, catalog, flag, options):
    device = probe("nvidia_cuda", "L4", fingerprint="test")
    monkeypatch.setenv("SELKIE_HW_CACHE", flag)
    root = tmp_path / "profiles"

    def forbidden(*a, **kw):
        pytest.fail("disabled profile cache accessed")

    with monkeypatch.context() as m:
        m.setattr(Path, "mkdir", forbidden)
        m.setattr(Path, "read_text", forbidden)
        m.setattr(Path, "write_text", forbidden)
        result = resolve_hardware(device, catalog=catalog, cache_dir=root, **options)
    assert result.provenance == "calibrated_table" and not list(tmp_path.iterdir())


def test_cache_round_trip_and_refresh(monkeypatch, tmp_path):
    monkeypatch.delenv("SELKIE_HW_CACHE", raising=False)
    device = probe("nvidia_cuda", "H100 SXM", fingerprint="sample")
    result = resolve_hardware(device, cache_dir=tmp_path, observations={"dram_read_gbs": 2900})
    assert (tmp_path / "sample.json").is_file()
    assert resolve_hardware(device, cache_dir=tmp_path).to_dict() == result.to_dict()
    assert resolve_hardware(device, cache_dir=tmp_path, read_only=True).provenance == "catalog_prior"
    forced = resolve_hardware(device, cache_dir=tmp_path, force_characterize=True,
                              probe_runner=lambda p: {"dram_read_gbs": 600.})
    assert resolve_hardware(device, cache_dir=tmp_path).to_dict() == forced.to_dict()
    (tmp_path / "sample.json").write_text("{")
    assert resolve_hardware(device, cache_dir=tmp_path).provenance == "catalog_prior"


def test_cpu_measurements_and_identity():
    start = time.perf_counter()
    result = auto_characterize()
    assert 0 < result.elapsed_s <= time.perf_counter() - start < 5
    assert math.isfinite(result.checksum) and result.checksum > 0
    assert result.backend == "host_cpu" and result.metadata["cpu_fp32_gflops"] > 0
    assert set(result.observations) == {*PARAM_NAMES[:4], "issue_us"}
    assert all(math.isfinite(x) and x > 0 for x in result.observations.values())
    resolved = resolve_hardware(probe("nvidia_cuda", "L4"), probe_fn=lambda p: result, use_cache=False)
    assert resolved.fallback_reason == "host_cpu_fallback"
    target = target_from_resolved_profile(resolved)
    assert target.key.backend == "host_cpu" and not target.matrix_tops
    assert target.alu_f32_tops == pytest.approx(result.metadata["cpu_fp32_gflops"] / 1000)


def test_simulator_bridge(catalog):
    for p in catalog.priors:
        result = resolve_hardware(probe(p.platform, p.id), catalog=catalog, use_cache=False)
        t = target_from_resolved_profile(result)
        assert isinstance(t, TargetProfile) and SelkieSim(t).profile.knowledge
        assert t.dram_read_gbs == pytest.approx(result.posterior["dram_read_gbs"].mean)
        assert TargetProfile.from_dict(t.to_dict()) == t
        if p.platform == "google_tpu":
            assert t.tpu.mxu_dim == p.metadata["mxu_dim"]
        with pytest.raises(FrozenInstanceError):
            t.issue_us = 4.


@pytest.mark.parametrize("option", ["--probe", "--characterize"])
def test_cli_json(capsys, option):
    assert cli.main(["hw-detect", "--json", "--no-cache", option]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data.keys() >= {"probe", "match", "posterior", "ood_verdict", "provenance",
                           "fallback_reason", "prior_discarded"}
    assert data["characterization"]["checksum"] > 0
    if option == "--characterize":
        assert data["prior_discarded"] and data["fallback_reason"] == "forced"
