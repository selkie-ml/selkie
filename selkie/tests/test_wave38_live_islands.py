"""Offline recipe admission, source checks and optional live tail exchanges."""
from dataclasses import replace
import shutil
import subprocess
import sys

import pytest

from selkie.backends.cuda_cute import island_kernels as cu
from selkie.backends.metal4 import island_kernels as metal
from selkie.backends.rocm_hip import island_kernels as hip

METAL = metal.make_three_stage_union_island()
CUDA = cu.CudaIslandDescriptor()
COOP = replace(CUDA, tier=3, name="grid_exchange", cooperative_launch=True,
               device_barriers=1, certified_binary=True)
HIP = hip.HipIslandDescriptor()
PERSISTENT = replace(HIP, tier=3, certified=True, crosses_xcd=True, has_coherent_plain_device_io=True,
                     has_device_acq_rel=True, progress_certified=True, cooperative_launch=True,
                     cross_xcd_certified=True)


@pytest.mark.parametrize("kind,after,before,device", [
    ("NONE", 0, 0, False), ("EXEC_WAR", 1, 1, False), ("DEVICE_RAW", 1, 1, True),
    ("BLIT_TO_DISPATCH", 3, 3, True), ("ORDER_BLIT", 3, 2, True), ("PDL_OVERLAP", 1, 1, True)])
def test_metal_masks(kind, after, before, device):
    mask = metal.map_visibility_mask(kind)
    assert (mask.after_stages, mask.before_stages, mask.device_visibility) == (after, before, device)
    if after:
        assert mask.api_mask == ("MTL4VisibilityOptionDevice" if device else "MTL4VisibilityOptionNone")


@pytest.mark.parametrize("change,reason", [
    (dict(static_tg_bytes=16384, dynamic_tg_bytes=1), "APPLE10_TG_CAP_EXCEEDED"),
    (dict(grid=(321, 1, 1), static_tg_bytes=16385), "APPLE10_PREEMPTION_CLIFF"),
    (dict(grid=320, static_tg_bytes=28672), "APPLE10_PREEMPTION_CLIFF"),
    (dict(grid=481), "APPLE10_GRID_CAP_EXCEEDED"),
    (dict(grid=(16, 31, 1)), "APPLE10_GRID_CAP_EXCEEDED"),
    (dict(spill_bytes=4), "METAL_SPILL_DISALLOWED"),
    (dict(has_device_spin=True), "APPLE10_PERSISTENT_SPIN_FORBIDDEN"),
    (dict(uses_atomic_activation=True), "APPLE10_ATOMIC_ACTIVATION_FORBIDDEN"),
    (dict(has_coherent_device=True), "APPLE10_COHERENT_DEVICE_UNSUPPORTED"),
    (dict(msl_version="3.2"), "UNSUPPORTED_MSL_VERSION"),
    (dict(threads=0), "INVALID_GEOMETRY"), (dict(grid=(-1, -1, 1)), "INVALID_GEOMETRY"),
    (dict(dynamic_tg_bytes=-4), "INVALID_RESOURCE"),
])
def test_metal_gates(change, reason):
    desc = replace(METAL, **change)
    assert metal.validate_metal_island(desc) == (False, reason)
    with pytest.raises(ValueError, match=reason):
        metal.emit_metal_tier1_msl(desc)


def test_metal_uniform_barriers():
    desc = replace(METAL, grid=480, static_tg_bytes=16384, msl_version="4.1")
    assert metal.validate_metal_island(desc)[0]
    source = metal.emit_metal_tier1_msl(desc, warp_skew_debug=True)
    barrier = "threadgroup_barrier(mem_flags::mem_threadgroup)"
    assert source.count(barrier) == 3 and "simd_group_id == 0" in source
    assert source.index("// WAR") < source.index("scratch[lane] = value")
    assert source.rindex(barrier) < source.index("if (i < count)")
    assert all(x not in source for x in ("coherent(device)", "device atomic_", "while", "return"))
    two = metal.make_two_stage_local_island(static_tg_bytes=0, dynamic_tg_bytes=512)
    source = metal.emit_metal_tier1_msl(two)
    assert source.count(barrier) == 1 and "[[threadgroup(0)]]" in source


@pytest.mark.parametrize("change,reason", [
    (dict(spill_store_bytes=1), "SPILL"), (dict(spill_load_bytes=1), "SPILL"),
    (dict(active_blocks_per_sm=1), "OCCUPANCY"),
    (dict(static_smem_bytes=49152, dynamic_smem_bytes=1), "SMEM_CAP_EXCEEDED"),
    (dict(arch="sm100", static_smem_bytes=231425), "SMEM_CAP_EXCEEDED"),
    (dict(arch="sm103", tmem_cols=513), "TMEM_CAP_EXCEEDED"),
    (dict(arch="sm103", n_sms=18), "SM103_SMALL_MIG"),
    (dict(cooperative_launch=False), "NO_COOPERATIVE_LAUNCH"),
    (dict(certified_binary=False), "UNCERTIFIED_BINARY"),
    (dict(weight_bytes=cu.SM89_L2_BYTES // 2 + 1), "WEIGHTS_EXCEED_L2"),
    (dict(weight_bytes=1, other_live_l2_bytes=cu.SM89_L2_BYTES), "LIVE_SET_EXCEEDS_L2"),
    (dict(batch=2), "SM89_BATCH_NOT_CERTIFIED"), (dict(batch=3), "SM89_BATCH_NOT_CERTIFIED"),
    (dict(batch=4), "SM89_BATCH_CROSSOVER"),
    (dict(grid=117), "GRID_EXCEEDS_RESIDENCY"), (dict(grid=0), "GRID_EXCEEDS_RESIDENCY"),
])
def test_cuda_gates(change, reason):
    desc = replace(COOP, **change)
    assert cu.validate_cuda_island(desc) == (False, reason)
    with pytest.raises(ValueError, match=reason):
        cu.emit_cuda_sm89_coop_barrier_cu(desc)


def test_cuda_cooperative_launch_and_probe_limits():
    assert cu.validate_cuda_island(replace(CUDA, static_smem_bytes=49152))[0]
    assert cu.validate_cuda_island(replace(CUDA, arch="sm103", static_smem_bytes=231424, tmem_cols=512))[0]
    for batch in (2, 3, 4):
        assert cu.validate_cuda_island(replace(COOP, batch=batch),
                                       allow_measured_b2_b3_probe=True)[0] == (batch < 4)
    source, spec = cu.emit_cuda_sm89_coop_barrier_cu(COOP)
    assert spec.occupancy_api == "cuOccupancyMaxActiveBlocksPerMultiprocessor"
    assert spec.launch_api == "cuLaunchCooperativeKernel"
    assert spec.max_resident_ctas == 116 and spec.generation_counter_bytes == 8
    assert source.count("__syncthreads()") == 2
    assert "ld.acquire.gpu" in source and "st.release.gpu" in source
    assert "atomicAdd(arrivals, 1ULL)" in source and "acquire_generation(generation) + 1" in source
    assert "atomicExch" not in source
    with pytest.raises(ValueError):
        cu.emit_cuda_sm89_coop_barrier_cu(CUDA)
    with pytest.raises(ValueError, match="device barrier"):
        cu.emit_cuda_sm89_coop_barrier_cu(replace(COOP, device_barriers=0))
    with pytest.raises(ValueError):
        cu.emit_cuda_tier1_cu(COOP)


@pytest.mark.parametrize("change,reason", [
    (dict(static_lds_bytes=32768, dynamic_lds_bytes=1), "GFX942_LDS_CAP_EXCEEDED"),
    (dict(spill_bytes=1), "HIP_SPILL_DISALLOWED"), (dict(active_blocks_per_cu=1), "HIP_OCCUPANCY"),
    (dict(certified=False), "HIP_UNCERTIFIED"),
    (dict(has_coherent_plain_device_io=False), "HIP_PLAIN_IO_UNCERTIFIED"),
    (dict(has_device_acq_rel=False), "HIP_MISSING_ACQ_REL"),
    (dict(progress_certified=False), "HIP_PROGRESS_UNCERTIFIED"),
    (dict(cooperative_launch=False), "NO_COOPERATIVE_LAUNCH"),
    (dict(cross_xcd_certified=False), "HIP_CROSS_XCD_UNCERTIFIED"),
    (dict(grid=609), "GRID_EXCEEDS_RESIDENCY"), (dict(grid=0), "GRID_EXCEEDS_RESIDENCY"),
])
def test_hip_gates(change, reason):
    assert hip.validate_hip_island(replace(PERSISTENT, **change)) == (False, reason)


def test_hip_gate_r():
    assert hip.validate_hip_island(replace(HIP, static_lds_bytes=32768))[0]
    assert hip.validate_hip_island(PERSISTENT)[0]
    assert not hip.validate_hip_island(PERSISTENT, n_cus=15)[0]
    assert not hip.validate_hip_island(replace(HIP, tier=3))[0]
    spec, source = hip.build_gate_r_coherency_probe()
    assert not spec.certified and not spec.cross_xcd_certified
    assert spec.generations == 256 and spec.payload_words == 1024 and spec.watchdog_ms == 25
    assert all(x in source for x in ("__ATOMIC_ACQUIRE", "__ATOMIC_RELEASE", "__HIP_MEMORY_SCOPE_AGENT",
                                     "++generation", "clock64()", "watchdog_ticks", "glc/sc1",
                                     "rendezvous(ready", "rendezvous(consumed", "^", "mismatch"))
    with pytest.raises(ValueError):
        hip.build_gate_r_coherency_probe(generations=0)
    with pytest.raises(ValueError):
        hip.emit_hip_tier1_cpp(PERSISTENT)


@pytest.mark.parametrize("desc,emit", [(CUDA, cu.emit_cuda_tier1_cu), (HIP, hip.emit_hip_tier1_cpp)])
def test_local_exchange(desc, emit):
    source = emit(desc, warp_skew_debug=True)
    assert source.count("__syncthreads()") == 3
    assert source.index("value = tile[peer]") < source.index("// WAR") < source.index("tile[lane] = value")
    assert source.rindex("__syncthreads()") < source.index("if (i < count)")
    assert all(x not in source for x in ("return", "while", "atomicAdd"))
    if desc is HIP:
        assert "s_waitcnt vmcnt(0)" in source
        assert "s_waitcnt" not in emit(replace(desc, emit_waitcnt=False))
    with pytest.raises(ValueError):
        emit(replace(desc, threads=0))


def _live_exchange(tmp_path, compiler, prefix, source):
    """Run a partial final tile and check both rotations and the untouched guard."""
    if not shutil.which(compiler):
        pytest.skip(f"{compiler} unavailable")
    body = """
int main() {
    unsigned *in, *out;
    if (gpuMallocManaged((void**)&in, 1024) || gpuMallocManaged((void**)&out, 1024)) return 1;
    for (int i = 0; i < 256; ++i) { in[i] = i+1; out[i] = 999; }
    local_union<<<2,128>>>(in, out, 253);
    if (gpuDeviceSynchronize()) return 2;
    for (int i = 0; i < 256; ++i) {
        int peer = (i/128)*128 + (i+2)%128;
        if (out[i] != (i >= 253 ? 999 : peer >= 253 ? 0 : peer+1)) return 3;
    }
    gpuFree(in);
    gpuFree(out);
}
"""
    path = tmp_path / ("exchange.cu" if prefix == "cuda" else "exchange.hip")
    path.write_text(source + body.replace("gpu", prefix))
    exe = tmp_path / "exchange"
    flags = ["-arch=native"] if prefix == "cuda" else []
    subprocess.run([compiler, *flags, str(path), "-o", str(exe)], check=True, timeout=60)
    subprocess.run([str(exe)], check=True, timeout=15)


@pytest.mark.parametrize("probe,library,query", [
    (cu.probe_cuda_available, "libcuda.so.1", "cuDeviceGetCount"),
    (hip.probe_hip_available, "libamdhip64.so", "hipGetDeviceCount"),
])
def test_native_device_discovery(monkeypatch, probe, library, query):
    import ctypes as ct
    from unittest.mock import Mock

    driver = Mock()
    load = Mock(return_value=driver)
    monkeypatch.setattr(ct, "CDLL", load)
    driver.cuInit.return_value = 0
    count = getattr(driver, query)
    for devices, status, expected in ((1, 0, True), (0, 0, False), (1, 1, False)):
        def read(pointer):
            pointer._obj.value = devices
            return status

        count.side_effect = read
        assert probe() is expected
        load.assert_called_with(library)
    if probe is cu.probe_cuda_available:
        driver.cuInit.return_value = 1
        count.reset_mock()
        assert not probe()
        count.assert_not_called()
    load.side_effect = OSError("unavailable")
    assert not probe()


@pytest.mark.skipif(not cu.probe_cuda_available(), reason="CUDA unavailable")
def test_live_cuda(tmp_path):
    _live_exchange(tmp_path, "nvcc", "cuda", cu.emit_cuda_tier1_cu(replace(CUDA, grid=2), warp_skew_debug=True))


@pytest.mark.skipif(not hip.probe_hip_available(), reason="HIP unavailable")
def test_live_hip(tmp_path):
    _live_exchange(tmp_path, "hipcc", "hip", hip.emit_hip_tier1_cpp(replace(HIP, grid=2), warp_skew_debug=True))


def probe_metal_available():
    if sys.platform != "darwin" or not shutil.which("xcrun"):
        return False
    from selkie.backends.metal4 import metal4_ext_available
    return metal4_ext_available()


@pytest.mark.skipif(not probe_metal_available(), reason="Metal 4 unavailable")
def test_live_metal():
    source = metal.emit_metal_tier1_msl(replace(METAL, grid=2), warp_skew_debug=True)
    script = '''
import Metal
let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(source: """
SOURCE
""", options: nil)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "local_union")!)
let input = device.makeBuffer(length: 1024, options: .storageModeShared)!
let output = device.makeBuffer(length: 1024, options: .storageModeShared)!
let src = input.contents().bindMemory(to: UInt32.self, capacity: 256)
let dst = output.contents().bindMemory(to: UInt32.self, capacity: 256)
for i in 0..<256 { src[i] = UInt32(i+1); dst[i] = 999 }
let queue = device.makeCommandQueue()!
let cmd = queue.makeCommandBuffer()!
let enc = cmd.makeComputeCommandEncoder()!
enc.setComputePipelineState(pipeline)
enc.setBuffer(input, offset: 0, index: 0)
enc.setBuffer(output, offset: 0, index: 1)
var count: UInt32 = 253
enc.setBytes(&count, length: 4, index: 2)
enc.dispatchThreadgroups(MTLSizeMake(2,1,1), threadsPerThreadgroup: MTLSizeMake(128,1,1))
enc.endEncoding()
cmd.commit()
cmd.waitUntilCompleted()
precondition(cmd.status == .completed)
for i in 0..<256 {
    let peer = (i/128)*128 + (i+2)%128
    precondition(dst[i] == (i >= 253 ? 999 : (peer >= 253 ? 0 : src[peer])))
}
'''
    subprocess.run(["xcrun", "swift", "-"], input=script.replace("SOURCE", source),
                   text=True, check=True, timeout=60)
