"""Wave 58 synchronous publication and lifetime checks."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import pytest

from selkie.backends.cpu_sme import CpuSmeRunner, build_ext


def test_schema_and_bridge():
    runner = CpuSmeRunner(1)
    info = runner.info()
    assert set(info["profile58"]) == set("""
        abi size arch tile built reported tested usable svl_bytes amx_tile_cfg_supported
        hard_affinity ncpu allowed fast_cap wide_cap scalar_fp_in_stream_penalty_x
        pair_ns zero_ns cross_ns tiers cpu_ids sync_ns""".split())
    for tier in runner.profile58["tiers"]:
        assert set(tier) == set("tag cores per_cluster l1d_kib l2_kib id0 nids flags".split())
    assert set(runner.last58) == set("""op kernel contract regime workers predicted_ns wall_ns
                                       pack_ns scan_ns traffic_bytes fallback_reason""".split())
    assert set(runner.probe58) == set("status failed_mask permission_errno inspection_passed".split())
    assert set(runner.pool58) == set("""capacity active owner_participates parked pin_errors qos_errors
                                      completion_skew_ns benchmark_full""".split())
    with pytest.raises(ValueError, match="invalid CPU58 spec"):
        runner.prepare58(32, 0, (), (), ())
    with pytest.raises(ValueError, match="foreign CPU58 plan"):
        runner.run58(None, (), ())


def test_headroom_and_hot_calibration():
    r = CpuSmeRunner(1000, fast_only=False)
    p = r.profile58
    assert r.workers == p["wide_cap"] == min(64, p["allowed"], max(1, p["ncpu"]-4))
    assert CpuSmeRunner().workers == min(10, p["fast_cap"])
    if len(p["tiers"]) == 1:
        assert p["fast_cap"] == min(12, r.workers)
    sync = r.calibrate58()
    assert sync[0] is None and sync[1] == 0
    assert all(v > 0 for v in sync[2:r.workers+1])
    bench = CpuSmeRunner(1000, benchmark_full=True)
    assert bench.workers == min(64, p["allowed"])
    bench.barrier_us(4, wide=True)
    assert bench.pool58["benchmark_full"] and bench.pool58["active"] == bench.workers
    r.barrier_us(3, wide=True)
    assert not r.pool58["benchmark_full"] and r.pool58["active"] == r.workers


def test_alternating_and_parked():
    ext = build_ext.load_cpu_sme_ext()
    before = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    for requested in (1, 12, 4, 24, 1)*4:
        r = CpuSmeRunner(requested, fast_only=False)
        src = np.arange(32769, dtype=np.uint8)
        dst = np.empty_like(src)
        r.memory_sweep(src, dst, "copy")
        assert dst.tobytes() == src.tobytes()
        pool = r.pool58
        assert pool["active"] == r.workers and pool["owner_participates"]
        if requested == 1:
            assert pool["capacity"] == 1 and pool["completion_skew_ns"] == 0
            assert ext.info()["wake_generations"] == ext.info()["last_barrier_ns"] == 0
        else:
            deadline = time.monotonic()+1
            while r.pool58["parked"] != pool["capacity"]-1 and time.monotonic() < deadline:
                time.sleep(.001)
            assert r.pool58["parked"] == pool["capacity"]-1
    if before is not None:
        assert os.sched_getaffinity(0) == before


def test_parallel_scan_reset_and_mutable_weights():
    ext = build_ext.load_cpu_sme_ext()
    a = np.zeros((1, 4096, 32, 2), np.uint16)
    b = np.zeros_like(a)
    out = np.empty((1, 32), np.float32)
    a[0, -1, 0, 1] = (127+126) << 7
    for w in (24, 4, 1, 12, 24):
        b[0, -1, -1, 1] = 1
        ext.gemm(0, a, b, out, 8192, w, False, 1)
        assert ext.info()["last58"]["fallback_reason"] == "bf16_guard"
        assert out[0, -1] == 2**-7
        b.fill(0)
        ext.gemm(0, a, b, out, 8192, w, False, 1)
        assert ext.info()["last58"]["fallback_reason"] != "bf16_guard"
        assert not out.any()


def test_concurrent_owners():
    def run(i):
        r = CpuSmeRunner(1+i%8, fast_only=False)
        x = np.full((2, 131), i, np.int8)
        return (r.int8_gemm(x, x.T) == 131*i*i).all()
    with ThreadPoolExecutor(5) as executor:
        assert all(executor.map(run, range(32)))


def test_dirty_contexts_and_nested_callback():
    # Fake tile state is thread-local. The cleanup callback must run on
    # precisely those contexts that executed a tile across both tiers.
    source = r"""
#include "cpu58_core.h"
#include <cassert>
thread_local bool dirty;
std::atomic<int> live, cleared;
std::thread::id owner;
void clean(void*,int,int) noexcept {
    if (dirty) { ++cleared; --live; dirty=false; }
}
void work(void *arg,int id,int width) noexcept {
    assert((id == 0) == (std::this_thread::get_id() == owner));
    if (!dirty) { dirty=true; ++live; }
    auto h = static_cast<CpuHost *>(arg);
    assert(h->parallel(h->ctx,work,arg,width) == C58_EBUSY);
}
void noop(void *,int,int) noexcept {}
int main() {
    std::mutex mutex;
    Pools pools(mutex);
    pools.profile.fast_cap=4;
    pools.profile.wide_cap=8;
    owner = std::this_thread::get_id();
    {
        std::lock_guard lock(pools.submit);
        auto h = host58(pools,0);
        for (auto w : {4,2,8,1}) pools.select(w).dispatch(work,&h,w,clean);
        // Owner thread cleaned synchronously on submitting thread; 10 workers remain until clear_tiles.
        assert(!dirty && live == 10 && cleared == 4);
        assert(h.parallel(h.ctx,noop,nullptr,9) == C58_EINVAL);
        assert(h.parallel(h.ctx,noop,nullptr,2) == C58_OK);
        pools.clear_tiles(true);
        assert(live == 0 && cleared == 14);
    }
    // Alternating second owner thread must clean its own thread-local state on itself.
    std::thread other([&]{
        std::lock_guard lock(pools.submit);
        owner = std::this_thread::get_id();
        auto h = host58(pools,0);
        pools.select(4).dispatch(work,&h,4,clean);
        assert(!dirty && live == 3 && cleared == 15);
    });
    other.join();
    std::lock_guard lock(pools.submit);
    pools.clear_tiles(true);
    assert(live == 0 && cleared == 18);
}
"""
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        exe = Path(tmp, "cleanup")
        subprocess.run(["c++", "-std=c++20", "-D__STDC_WANT_LIB_EXT1__=1", "-include", "thread",
                        "-pthread", "-I", build_ext._ROOT, "-x", "c++", "-", "-o", exe],
                       input=source, text=True, check=True)
        subprocess.run([exe], check=True, timeout=10)
