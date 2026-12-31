"""Offline decode receipts and CPU execution of the emitted GPU attention loop."""
from dataclasses import replace
import shutil
import subprocess

import numpy as np
import pytest

from selkie.backends.cuda_cute.region_lowering import CudaAdapter
from selkie.backends.metal4.region_lowering import MetalAdapter, _binding_extents
from selkie.backends.rocm_hip.region_lowering import HipAdapter
from selkie.backends.tpu_pallas.region_lowering import TpuAdapter
from selkie.hw_knowledge import reference_hw_knowledge
from selkie.lower.auto_fuse import run_auto_fusion_pipeline
from selkie.lower.decode_work import AttentionWork, folded_attention_work
from selkie.lower.execution_ir import LaunchNode, StorageClass, expand_binding_effects
from selkie.lower.region_lowering import _attention_body, _footprint, _work
from selkie.models import llama3_8b
from selkie.tests.test_region_lowering import _mi300x


def _decode(backend, adapter, target, **options):
    model = llama3_8b(max_verify_m=1, max_len=2049, **options)
    return run_auto_fusion_pipeline(
        model, backend=backend, adapter=adapter, cost_guided=True, discover_clusters=False,
        emit_numcheck=False, profile_or_hw=reference_hw_knowledge(target) if target else _mi300x())


@pytest.mark.parametrize("backend,adapter,target,dispatches,issued,att_issued,dram", [
    ("cuda", CudaAdapter(), "h100_sm90", 456, 241_223_335_936, 1_074_266_112, 15_290_899_048),
    ("hip", HipAdapter(), None, 456, 16_083_582_976, 1_074_266_112, 15_290_899_048),
    ("msl", MetalAdapter(), "m5_ultra_80c", 393, 16_083_582_976, 1_074_266_112, 15_291_716_096),
    ("pallas", TpuAdapter(), "tpu_v6e_1", 458, 122_490_454_016, 2_415_919_104, 15_556_057_752),
])
def test_full_decode(backend, adapter, target, dispatches, issued, att_issued, dram):
    pipeline = _decode(backend, adapter, target)
    result = pipeline.executable
    regions = result.regions
    assert result.coverage.percent == 100 and not result.coverage.unresolved_artifacts
    assert len(regions) == 388 and sum(r.dispatches for r in regions) == dispatches
    assert all(k.entry_name != "selkie_round_bf16" for r in regions for k in r.artifacts)
    assert sum(r.work.logical_flops for r in regions) == 16_083_582_976
    assert sum(r.work.issued_flops for r in regions) == issued
    attention = [r for r in regions if r.region_id.endswith(".attn")]
    assert len(attention) == 32
    assert sum(r.work.logical_flops for r in attention) == 1_074_266_112
    assert all(r.work.issued_flops == att_issued // 32 for r in attention)
    dispatch = result.artifacts[attention[0].artifacts[0].source_key]
    if backend == "pallas":
        assert dispatch.attention.padded_shape == (1, 8, 8, 2304)
    if backend in ("cuda", "hip"):
        assert "score=__shfl" in dispatch.source and dispatch.attention.shared_scores
        assert "__shfl_xor" not in dispatch.source
        logical = next(r for r in pipeline.fused_graph.ops if r.fused_id == "l0.attn")
        renamed = replace(dispatch, entry_name="arbitrary")
        scalar = replace(renamed, attention=AttentionWork(shared_scores=False))
        assert _work(logical, {}, renamed, 2049)[-1] == 1_074_266_112 // 32
        assert _work(logical, {}, scalar, 2049)[-1] == 69_290_164_224 // 32
        assert scalar.source_key != renamed.source_key
    actual = 0
    for r in regions:
        io = r.work.io_accounting
        assert io is not None and io.fast_memory_bytes > 0 and io.io_floor_bytes > 0
        assert io.actual_io_bytes == sum(f.dram_read_bytes + f.dram_write_bytes for f in r.footprints)
        assert io.excess_io_bytes == io.actual_io_bytes - io.io_floor_bytes >= 0
        assert io.excess_io_ratio == io.excess_io_bytes / io.io_floor_bytes
        assert io.floor_underflow_reason is None
        actual += io.actual_io_bytes
    assert actual <= dram if backend == "msl" else actual == dram
    qkv = next(r for r in regions if r.region_id == "l0.q_proj")
    assert qkv.work.io_accounting.compulsory_read_bytes == (48 << 20) + 8192
    assert attention[0].work.io_accounting.compulsory_read_bytes == 8_392_704 + 8192
    if backend == "msl":
        _check_metal_views(pipeline)


def _check_metal_views(pipeline):
    result = pipeline.executable
    native, plan = result.native_payload, result.plan
    extents = _binding_extents(pipeline.fused_graph, native, plan)
    seen = set()
    for e in plan.epochs:
        for op in e.ops:
            if not isinstance(op, LaunchNode):
                continue
            pack = []
            for b in op.bindings:
                slot = plan.slots[b.slot_id]
                key = op.op_id, b.arg_index
                if b.nbytes:
                    assert key not in extents
                    seen.add("explicit")
                elif slot.name.startswith("$pack."):
                    pack.append(extents[key])
                elif slot.storage is StorageClass.WEIGHT_RO:
                    assert extents[key] == slot.nbytes
                    seen.add("weight")
                elif slot.name.startswith("$state."):
                    _, _, stride = native.logical_slot_map["l0.kv"]
                    count = op.grid[1] if op.op_id.startswith("commit_") else 1
                    assert stride == 8_392_704 and extents[key] == count * stride
                    assert expand_binding_effects(slot, b)[0][:2] == (b.byte_offset, slot.nbytes)
                    seen.add("state")
            if pack:
                seen.add(tuple(pack))
    assert seen == {"explicit", "weight", "state", (32 << 20, 8 << 20, 8 << 20), (112 << 20,)*2}


@pytest.mark.parametrize("width", [4, 8])
def test_verify_bucket_metal_views(width):
    pipeline = run_auto_fusion_pipeline(
        llama3_8b(layers=3, max_verify_m=width, max_len=2049), backend="msl", adapter=MetalAdapter(),
        cost_guided=True, discover_clusters=False, emit_numcheck=False,
        profile_or_hw=reference_hw_knowledge("m5_ultra_80c"))
    _check_metal_views(pipeline)
    result = pipeline.executable
    region = next(r for r in result.regions if r.region_id == "l0.q_proj")
    op, = region.epochs[0].ops
    dispatch = result.artifacts[region.artifacts[0].source_key]
    # Explicit scratch extents win even against a conflicting estimate.
    overrides = {(op.op_id, b.arg_index): 1 if b.nbytes else 1 << 40 for b in op.bindings}
    assert _footprint(op, result.plan.slots, 0, dispatch, binding_extents=overrides) == (
        _footprint(op, result.plan.slots, 0, dispatch))
    assert region.footprints[0].dram_read_bytes == (48 << 20) + width * 8192 + 256


def test_metal_q4_planes_and_affine_floor():
    result = _decode("msl", MetalAdapter(), "m5_ultra_80c", layers=1, codec="q4_g64").executable
    regions = {r.region_id: r for r in result.regions}
    for name, n in (("l0.q_proj", 6144), ("l0.o_proj", 4096)):
        io = regions[name].work.io_accounting
        codes = n * 4096 // 2
        scale_bias = n * (4096 // 64) * 4
        assert io.compulsory_read_bytes == codes + scale_bias + 8192
        assert io.materialized_read_bytes == io.compulsory_read_bytes + 256
    assert regions["l0.o_proj"].work.io_accounting.floor_model == "compulsory+hk_het:v1"


def test_folded_tiles_and_invalid_wave():
    # Two complete query tiles and a partial one. The explicit KV tile wins on v5e.
    work = folded_attention_work(batch=2, m=17, heads=32, kv=4, length=513,
                                 tile=128, tile_q=128, tile_kv=256)
    assert work.padded_shape == (2, 4, 192, 768)
    assert work.issued_flops(0, 256) == 4 * 2 * 4 * 192 * 768 * 256
    with pytest.raises(ValueError, match="warp size"):
        _attention_body(dict(H=4, KV=2, HD=96), 8, warp_size=16, hip=True)


@pytest.mark.parametrize("backend,adapter,target,hd", [
    ("cuda", CudaAdapter(), "h100_sm90", 48),
    ("hip", HipAdapter(), None, 32),
    ("hip", HipAdapter(), None, 96),
])
def test_partial_wave_decode(backend, adapter, target, hd):
    result = _decode(backend, adapter, target, layers=1, d_model=4*hd, n_heads=4,
                     kv_heads=2, head_dim=hd, ffn_dim=512, vocab=512).executable
    attn = next(r for r in result.regions if r.region_id == "l0.attn")
    assert attn.work.issued_flops == attn.work.logical_flops == 4 * 4 * hd * 2049
    assert result.artifacts[attn.artifacts[0].source_key].attention.shared_scores


# Two banks keep a lane's next shuffle from overwriting a previous result
# until all its peers have consumed it. Run the emitted body unchanged.
_HOST = r"""
#include <math.h>
#include <stddef.h>
#include <cstdio>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
using bf = float;
float rsqrtf(float x) { return 1.f/sqrtf(x); }
std::mutex lock;
std::condition_variable ready;
int generation=0, arrived=0;
float bank[2][64];
thread_local int lane;
float shuffle(float value, int src) {
    std::unique_lock<std::mutex> guard(lock);
    int step=generation;
    bank[step%2][lane]=value;
    if (++arrived==WIDTH) {
        arrived=0;
        ++generation;
        ready.notify_all();
    } else ready.wait(guard,[&]{return generation!=step;});
    return bank[step%2][src];
}
float __shfl(float v,int src) {return shuffle(v,src);}
float __shfl_sync(unsigned,float v,int src) {return shuffle(v,src);}
struct {int y;} blockIdx{3};
float a0[6*4*HD], a1[6*2*HD], a2[6*2*HD], a6[2*9*2*HD], a7[6*4*HD];
int a3[1], a4[6], a5[1];
void run(int row) { BODY }
int main() {
    for (auto p : {a3,a4,a5}) std::fread(p,sizeof(int),p==a4?6:1,stdin);
    for (auto p : {a0,a1,a2,a6}) std::fread(p,sizeof(float),p==a0?6*4*HD:p==a6?2*9*2*HD:6*2*HD,stdin);
    for (auto &v : a7) v=-99;
    std::vector<std::thread> threads;
    for(int i=0;i<WIDTH;++i) threads.emplace_back([i]{
        lane=i;
        for(int row=0;row<6;++row) run(row);
    });
    for(auto &t : threads) t.join();
    std::fwrite(a7,sizeof(float),6*4*HD,stdout);
}
"""


@pytest.mark.skipif(not shutil.which("g++"), reason="host C++ compiler unavailable")
@pytest.mark.parametrize("warp,hd", [(32, 48), (32, 128), (32, 256),
                                    (64, 32), (64, 96), (64, 128), (64, 256)])
def test_emitted_attention_cpu(tmp_path, hd, warp):
    body = _attention_body(dict(H=4, KV=2, HD=hd), 9, warp_size=warp, hip=warp == 64)
    exe = tmp_path / "wave"
    subprocess.run(["g++", "-std=c++17", "-pthread", "-x", "c++", f"-DHD={hd}", f"-DWIDTH={warp}",
                    "-o", exe, "-"], input=_HOST.replace("BODY", body), text=True, check=True, timeout=15)
    rng = np.random.default_rng(76)
    q = rng.standard_normal((6, 4, hd), dtype=np.float32)
    k, v = rng.standard_normal((2, 6, 2, hd), dtype=np.float32)
    cache = rng.standard_normal((2, 9, 2, hd), dtype=np.float32)
    cache[:, 3:] = np.nan

    def run(parents, pos=3):
        control = np.array([pos, *parents, 5], np.int32)
        data = b"".join(a.tobytes() for a in (control, q, k, v, cache))
        out = subprocess.run([exe], input=data, capture_output=True, check=True, timeout=10)
        return np.frombuffer(out.stdout, np.float32).reshape(q.shape)

    for parents in ([-1, 0, 1, 2, 3, 4], [-1, 0, 0, 1, 2, 2]):
        out = run(parents)
        assert np.all(out[5] == -99) and np.all(out[:, :3] == -99)
        for row in range(5):
            path, cursor = [], row
            while cursor >= 0:
                path.insert(0, cursor)
                cursor = parents[cursor]
            keys, vals = (np.concatenate([old[:3, 1], pending[path, 1]]).astype(np.float64)
                          for old, pending in zip(cache, (k, v)))
            scores = keys @ q[row, 3] / np.sqrt(hd)
            prob = np.exp(scores - scores.max())
            np.testing.assert_allclose(out[row, 3], prob @ vals / prob.sum(), atol=2e-6)

    assert np.all(run(parents, -1) == -99) and np.all(run(parents, 10) == -99)
    q.fill(1)
    # Ordered FP32 loses the 8 before cancellation. The XOR tree retained it.
    k[:2, 1] = 0
    k[0, 1, :3] = (2**28, 8, -(2**28))
    v[0, 1], v[1, 1] = 1, 0
    out = run(parents, 0)
    np.testing.assert_array_equal(out[1, 3], .5)
    assert np.all(out[:, :3] == -99) and np.all(out[5] == -99)
    k[0, 1, 0] = -np.inf
    v[0] = np.nan
    k[1, 1, 0] = np.nan
    k[2, 1, 0] = k[4, 1, 0] = np.inf
    out = run(parents, 0)[:, 3]
    assert np.all(out[0] == 0)
    assert np.isnan(out[[1, 3]]).all()  # Only descendants of the visible NaN are poisoned.
    np.testing.assert_array_equal(out[2], v[2, 1])
    np.testing.assert_array_equal(out[4], (v[2, 1] + v[4, 1]) / 2)
