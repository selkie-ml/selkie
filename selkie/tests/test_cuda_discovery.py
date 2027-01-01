"""CPU-only checks for live probe selection, toolchain guards and timing."""
import subprocess
from unittest.mock import Mock

import pytest

import selkie
from selkie.backends import cuda_cute
from selkie.backends.cuda_cute import graph_runner, nvcc_probe, cuda_driver as probe
from selkie.probe import SyntheticProbeDriver


@pytest.mark.parametrize("target", ["auto", "cuda_cute"])
def test_public_resolution_registers_before_first_probe(monkeypatch, target):
    hardware = selkie._hardware
    monkeypatch.setattr(hardware, "_DRIVERS", {"synthetic": SyntheticProbeDriver})
    monkeypatch.setattr(hardware, "_AVAILABILITY", {})
    monkeypatch.setattr(hardware, "_MEMORY", {})
    monkeypatch.setattr(selkie, "_register_metal", lambda: None)
    monkeypatch.setattr(selkie, "_cuda_available", lambda: True)
    profile = selkie.resolve_profile("a100")
    monkeypatch.setattr(cuda_cute, "CudaProbeDriver", lambda: SyntheticProbeDriver(profile))
    assert selkie.resolve_profile(target) == profile
    hardware._DRIVERS.pop("cuda_cute")

    def custom(name):
        assert name == target and "cuda_cute" in hardware._DRIVERS
        return profile

    assert selkie.resolve_profile(target, probe_fn=custom) == profile
    public = Mock(return_value=profile)
    monkeypatch.setattr(selkie, "probe", public)
    assert selkie.resolve_profile(target) == profile
    public.assert_called_once_with(target)


@pytest.mark.parametrize("version", ["release 12.7", "unparseable"])
def test_current_device_guard_precedes_discovery_and_build(monkeypatch, version):
    monkeypatch.setattr(nvcc_probe, "nvcc_path", lambda: "/selected/nvcc")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: version)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("compiled"))
    monkeypatch.setattr(nvcc_probe, "_device_arch", lambda: "sm100")
    assert not nvcc_probe.cuda_available() and not selkie._cuda_available()
    for driver in (probe.CudaProbeDriver(), probe.CudaProbeDriver("active"), nvcc_probe.NvccProbeDriver()):
        for operation in (driver.device_key, driver.probe):
            driver.compile_s, driver.probe_elapsed_s = 3., 7.
            with pytest.raises(RuntimeError, match="12.8"):
                operation()
            assert driver.compile_s == driver.probe_elapsed_s == 0.
    with pytest.raises(RuntimeError, match="12.8"):
        graph_runner.compile_cuda_library("", "sm100")


@pytest.mark.parametrize("arch", nvcc_probe._ARCHES)
@pytest.mark.parametrize("version", [None, "unparseable"])
def test_failed_version_excludes_cuda_from_auto_probe(monkeypatch, arch, version):
    hardware = selkie._hardware
    monkeypatch.setattr(hardware, "_DRIVERS", {"synthetic": SyntheticProbeDriver})
    monkeypatch.setattr(hardware, "_AVAILABILITY", {})
    monkeypatch.setattr(hardware, "_MEMORY", {})
    monkeypatch.setattr(selkie, "_register_metal", lambda: None)
    monkeypatch.setattr(selkie, "_register_tpu", lambda: None)
    monkeypatch.setattr(nvcc_probe, "nvcc_path", lambda: "/selected/nvcc")
    monkeypatch.setattr(nvcc_probe, "_device_arch", lambda: arch)
    error = subprocess.CalledProcessError(1, ["/selected/nvcc", "--version"])
    check = Mock(side_effect=error) if version is None else Mock(return_value=version)
    monkeypatch.setattr(subprocess, "check_output", check)
    message = "12.8" if arch == "sm100" else "nvcc --version"
    assert not nvcc_probe.cuda_available()
    assert not selkie._cuda_available()
    assert selkie.probe("auto").key.backend == "synthetic"
    for mode in ("active", "nvcc", "auto"):
        driver = probe.CudaProbeDriver(mode)
        assert not driver.available()
        with pytest.raises(RuntimeError, match=message):
            driver.probe()
    with pytest.raises(RuntimeError, match=message):
        nvcc_probe.NvccProbeDriver().device_key()


def test_nvcc_driver_reuses_version_for_build(monkeypatch):
    output = "Cuda compilation tools, release 12.8\nBuild cuda_12.8"
    check = Mock(side_effect=[output])
    monkeypatch.setattr(nvcc_probe, "nvcc_path", lambda: "/selected/nvcc")
    monkeypatch.setattr(nvcc_probe, "_device_arch", lambda: "sm80")
    monkeypatch.setattr(subprocess, "check_output", check)
    build = Mock(side_effect=RuntimeError("stop before compilation"))
    monkeypatch.setattr(nvcc_probe, "_build", build)
    with pytest.raises(RuntimeError, match="stop before compilation"):
        nvcc_probe.NvccProbeDriver().device_key()
    check.assert_called_once_with(["/selected/nvcc", "--version"], text=True, timeout=15)
    assert build.call_args.args[2] == output
