"""Live CUDA certification. Set SELKIE_W67B_NCU=1 to opt into profiler replay."""
import os
import shutil
from statistics import mean, median
import sys
from timeit import repeat

import pytest

import selkie
from selkie.backends.cuda_cute import counter_driver as driver
from selkie.runtime.learn_contracts import CHANNELS


pytestmark = pytest.mark.skipif(not driver.cuda_driver_available(), reason="CUDA driver unavailable")


def test_live_cuda_calibration(monkeypatch, tmp_path):
    monkeypatch.setenv("SELKIE_LEARN_DIR", str(tmp_path))
    with selkie.open_learning("cuda_cute", strict_calibration=True, budget_s=60) as session:
        fit = session.calibrate(budget_s=60)
        assert fit.channels == CHANNELS and fit.persistable, fit.decisions
        assert session.calibration_provenance.state == "FULL_CALIBRATED"
        assert all(d.accepted and d.candidate_mape <= .02 for d in fit.decisions)
        errors = {d.channel: d.candidate_mape for d in fit.decisions}
        assert errors["bw"] <= .015 and mean(errors.values()) <= .015
        attrs = session.backend.kernel_attrs()
        assert len(attrs) == 10
        for kernel in attrs.values():
            assert kernel.local_bytes == 0 and kernel.occupancy_blocks_per_sm >= 1
            assert kernel.regs > 0 and kernel.max_threads_per_block >= kernel.block_threads
    with selkie.open_learning("cuda_cute", strict_calibration=True) as warm:
        assert warm.calibrate().channels == CHANNELS and warm._cache_hit
        warm_seconds = median(repeat(warm.calibrate, number=30, repeat=5))/30
        print(f"Steady warm calibration {1000 * warm_seconds:.6f} ms")
        assert warm._cache_hit and not warm.backend.last_kernel_attrs
        assert warm_seconds < (.005 if sys.platform == "win32" else .002)
    plan = selkie.optimize(selkie.build_model_spec("decoder_fixture"), "cuda_cute", ctx=128,
                           speculative_ms=(8,), strict_calibration=True)
    assert plan.calibration_provenance.state == "FULL_CALIBRATED"
    assert plan.profile.dram_read_gbs == pytest.approx(fit.dram_read_gbs)


@pytest.mark.skipif(os.getenv("SELKIE_W67B_NCU") != "1", reason="NCU requires explicit opt-in")
def test_live_ncu():
    info = driver.query_device_identity()
    if info["mig"] or not shutil.which("ncu"):
        pytest.skip("requires non-MIG CUDA and ncu")
    command = """
from selkie.backends.cuda_cute import counter_driver as d, learn
import ctypes as ct
with d.CudaTier0Collector() as c:
    image, _ = d.compile_cubin_nvrtc(learn.load_roof_probe_source(), c.identity['arch_target'])
    module = c.load_module_data(image)
    n = 64 << 20
    grid = 8 * c.identity['sm_count']
    src, sink = c.alloc(n), c.alloc(grid * 64)
    try:
        for op, args in [('init_pattern', (src, n//16, ct.c_uint(11))), ('stream_read', (src, sink, n//16))]:
            fn = c.query_kernel_resources(module, 'selkie_roof_' + op, 256)['fn']
            c.launch_and_time(fn, grid, 256, args, warmups=0, repeats=1)
        assert any(c.memcpy_dtoh(sink, grid * 64))
    finally:
        for ptr, size in ((src, n), (sink, grid * 64)):
            c.memset_d8_async(ptr, 0, size)
            assert c.memcpy_dtoh(ptr, size) == bytes(size)
"""
    samples, status = driver.collect_ncu_diagnostic(
        ["--kernel-name-base", "function", "--kernel-name", "selkie_roof_stream_read",
         sys.executable, "-c", command], sku=info["sku"], timeout_s=120,
        manifest={"selkie_roof_stream_read": {"compulsory_read_bytes": 64 << 20}})
    assert status["status"] == "ok", status
    assert all(s.diagnostic_only and s.tier == "tier1_diagnostic" for s in samples)
    assert any(s.static_attrs.get("read_amplification", 0) > 0 for s in samples)
