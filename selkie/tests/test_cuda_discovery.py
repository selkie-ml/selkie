"""CPU-only checks for live probe selection, toolchain guards and timing."""
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import selkie
from selkie.backends import cuda_cute
from selkie.backends.cuda_cute import graph_runner, nvcc_probe, probe_driver as probe
from selkie.probe import SyntheticProbeDriver


def _torch(monkeypatch, capability=(10, 0)):
    def properties(device):
        assert device == 1
        return SimpleNamespace(major=capability[0], minor=capability[1])

    cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 1,
                           get_device_properties=properties)
    torch = SimpleNamespace(cuda=cuda, uint8=object(), empty=Mock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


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
    torch = _torch(monkeypatch)
    monkeypatch.setattr(nvcc_probe, "nvcc_path", lambda: "/selected/nvcc")
    monkeypatch.setattr(probe, "_device_arch", lambda: "sm80")
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *a, **kw: version)
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **kw: pytest.fail("compiled"))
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
    torch.empty.assert_not_called()


@pytest.mark.parametrize("arch", nvcc_probe._ARCHES)
@pytest.mark.parametrize("version", [None, "unparseable"])
def test_failed_version_excludes_cuda_from_auto_probe(monkeypatch, arch, version):
    torch = _torch(monkeypatch, divmod(int(arch[2:]), 10))
    hardware = selkie._hardware
    monkeypatch.setattr(hardware, "_DRIVERS", {"synthetic": SyntheticProbeDriver})
    monkeypatch.setattr(hardware, "_AVAILABILITY", {})
    monkeypatch.setattr(hardware, "_MEMORY", {})
    monkeypatch.setattr(selkie, "_register_metal", lambda: None)
    monkeypatch.setattr(selkie, "_register_tpu", lambda: None)
    monkeypatch.setattr(nvcc_probe, "nvcc_path", lambda: "/selected/nvcc")
    monkeypatch.setattr(nvcc_probe, "_device_arch", lambda: arch)
    monkeypatch.setattr(probe, "_device_arch", lambda: arch)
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
    torch.empty.assert_not_called()


def test_forced_active_cpu_does_not_request_ordinal(monkeypatch):
    torch = _torch(monkeypatch)
    torch.cuda.is_available = lambda: False
    torch.cuda.current_device = Mock(side_effect=AssertionError("CPU-only Torch"))
    monkeypatch.setattr(nvcc_probe, "nvcc_path", lambda: "/selected/nvcc")
    driver = probe.CudaProbeDriver("active")
    assert not driver.available()
    with pytest.raises(RuntimeError, match="live CUDA"):
        driver.device_key()
    torch.cuda.current_device.assert_not_called()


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


@pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="CUDA compiler uses anonymous Linux RAM files")
def test_active_compiler_identity_and_timing(monkeypatch, tmp_path):
    torch = _torch(monkeypatch)
    torch.cuda.stream = torch.inference_mode = nullcontext
    torch.cuda.Stream = lambda: object()
    torch.cuda.manual_seed = lambda seed: None
    torch.cuda.max_memory_allocated = lambda: 0
    torch.random = SimpleNamespace(fork_rng=lambda **kw: nullcontext())
    torch.autocast = lambda *a, **kw: nullcontext()
    monkeypatch.setenv("CUDA_HOME", "/selected")
    selected = "/selected/bin/nvcc"
    which = Mock(side_effect={selected: selected, "nvcc": "/other/nvcc"}.get)
    monkeypatch.setattr(nvcc_probe.shutil, "which", which)
    monkeypatch.setattr(probe, "driver", lambda: object())
    monkeypatch.setattr(probe, "metadata", lambda cu, device: {"sm": [10, 0]})
    monkeypatch.setattr(probe, "Path", lambda path: tmp_path if path == "/dev/shm/.selkie_cache" else Path(path))
    monkeypatch.setattr(probe, "parse_ptxas", lambda stderr: {})
    monkeypatch.setattr(probe, "Bench", lambda n, report: SimpleNamespace(
        report=report, rows=[], close=lambda: None, load=lambda *args: None))
    monkeypatch.setattr(probe, "_profile", lambda report: report)
    monkeypatch.setattr(probe, "clocks", lambda report: {})
    elapsed = 0

    def compile_cubin(command, **kwargs):
        nonlocal elapsed
        assert command[0] == selected and "-arch=sm_100" in command
        elapsed += 2
        os.write(kwargs["pass_fds"][0], b"image")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def suite(b, report):
        nonlocal elapsed
        report["dvfs"] = {}
        elapsed += 1

    for name in ("dvfs_suite", "memory_suite", "compute_suite", "control_suite"):
        monkeypatch.setattr(probe, name, suite)
    monkeypatch.setattr(probe, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(probe.subprocess, "run", compile_cubin)
    check = Mock(side_effect=lambda cmd, **kw: "release 12.8" if cmd[0] == selected else "release 12.7")
    monkeypatch.setattr(probe.subprocess, "check_output", check)
    driver = probe.CudaProbeDriver()
    report, _ = driver.probe()
    which.assert_called_once_with(selected)
    check.assert_called_once_with([selected, "--version"], text=True, timeout=15)
    assert report["nvcc_version"] == "release 12.8"
    assert driver.compile_s == 8 and driver.probe_elapsed_s == report["elapsed_s"] == 4
    monkeypatch.setattr(probe, "nvcc_path", lambda: None)
    with pytest.raises(RuntimeError, match="nvcc"):
        driver.probe()
    assert driver.last_report is None and driver.compile_s == driver.probe_elapsed_s == 0
