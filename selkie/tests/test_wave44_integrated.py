"""CPU-only cross-checks of Wave 44 scheduling, emitted ABIs and graph capture."""
from dataclasses import replace
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from selkie import resolve_profile
from selkie.backends.cuda_cute import cascade_attn, emit, graph_runner as cuda, stage_open as cuda_stage
from selkie.backends.rocm_hip import graph_runner as hip, real_model, stage_open as hip_stage
from selkie.lower import gqa_flash_decode as gqa, hw_solver, plan, prefix_tree
from selkie.models.llama import llama3_8b


def _ir(batch, codec="bf16"):
    kv = gqa.fp8_e4m3fn_codec() if codec == "fp8" else gqa.KVCodec(codec)
    return gqa.GQAFlashDecodeIR(batch, 1, 8, 4, 128, 128, gqa.Disjoint(None, None), kv, capacity=512)


@pytest.mark.parametrize("batch,codec,route", [(16, "bf16", "direct"), (1, "fp8", "split")])
def test_cuda_decode_capture(batch, codec, route):
    ir = _ir(batch, codec)
    schedule = hw_solver.select_split_kv(ir, gqa.l4_resources())
    assert schedule == emit.select_cuda_decode_schedule(ir, arch="sm89")
    s = schedule.split_k
    assert schedule.route == route and (s == 1) == schedule.direct_write
    physical = plan.lower(llama3_8b(layers=1, max_batch=batch, max_verify_m=1,
                                    max_len=ir.capacity, kv_codec=codec))
    stages = plan.cuda_launches(physical, "sm89", 1, s, decode_route=route)["l0.attn"]
    graph = cuda.build_cuda_graph_plan(physical, flash_splits=s, decode_route=route)
    nodes = [n for n in graph.nodes if n.route]
    expected = ["selkie_flash_decode"] + (["selkie_flash_merge"] if s > 1 else [])
    assert [k.kernel_name for k in stages] == [n.kernel_name for n in nodes] == expected
    assert nodes[0].grid == (batch * ir.h_q, s, 1) and nodes[0].threads == (32, 1, 1)
    workspace = 0 if s == 1 else batch * ir.h_q * s * (ir.d_v + 2) * 4
    assert schedule.workspace_bytes == workspace
    assert all(k.route == route and k.workspace_bytes == workspace for k in (*stages, *nodes))

    warp = emit.emit_flash_decoding_kernel("sm89", ir.h_q, ir.h_kv, ir.d_k, splits=s,
                                          kv_codec=ir.kv_codec.dtype, route=route)
    grouped = emit.emit_grouped_flash_decode(ir, schedule, arch="sm89")
    assert f"selkie_gqa_decode_{codec}_d128_t4_{route}(" in grouped
    for src in (warp, grouped):
        assert ("selkie_flash_merge" in src) == (s > 1)
        assert ("float* scratch" in src) == (s > 1)
    if s == 1:
        assert "float* out, int L)" in warp
        assert "float* out,\n        int L)" in grouped
    else:
        assert "float* scratch, int L)" in warp
        assert "float k_scale = 0.0625f, float v_scale = 0.03125f" in grouped
        assert any(e.src_id == nodes[0].node_id and e.dst_id == nodes[1].node_id for e in graph.edges)
        with pytest.raises(ValueError, match="workspace"):
            emit.emit_grouped_flash_decode(ir, replace(schedule, workspace_bytes=workspace-1), arch="sm89")

    driver = cuda.MockCudaGraphDriver()
    with cuda.CudaGraphSession(graph, driver=driver) as session:
        assert [n for n in driver.nodes if n.route] == nodes
        controls = cuda.RoundControlBlock(flash_splits=s, max_ctx=ir.capacity)
        for span in (0, ir.capacity):
            assert session.launch_round(replace(controls, kv_span=span).pack()).recaptures == 0
        with pytest.raises(ValueError, match="flash_splits"):
            session.launch_round(replace(controls, flash_splits=s+1).pack())
        assert driver.instantiations == 1


@pytest.mark.parametrize("window,splits,route", [(64, 4, "direct"), (4096, 1, "cascade"), (4096, 4, "cascade")])
def test_prefix_workspace(window, splits, route):
    tree = prefix_tree.plan_tree([-1]*4, [0]*4, [0]*4, 4096, window, splits, suffix_len=64,
                                 profile=prefix_tree.L4_SM89, H=32, KV=8, D=128)
    desc = cascade_attn.lower_prefix_tree_plan(tree, arch="sm89")
    ir = replace(_ir(1), m_tokens=tree.bucket_m, capacity=tree.prefix, prefix_plan=tree, window=window)
    # A dense candidate cannot change the number of records written by the prefix grid.
    schedule = gqa.select_split_kv(ir, gqa.l4_resources(), candidate_splits=[4 if tree.splits == 1 else 1])
    assert (schedule.route, schedule.split_k) == (route, tree.splits)
    assert schedule.direct_write == (route == "direct")
    expected = 0 if route == "direct" else ir.m_tokens * ir.h_q * splits * 130 * 4
    assert schedule.workspace_bytes == desc["partial_bytes"] == expected
    assert len(desc["kernels"]) == (2 if expected else 1)
    assert desc["positions"] == (0,)*4 and "positions[]=" not in desc["source"]
    assert "const unsigned* tree, const int* positions, float* partial" in desc["source"]


def _build_flags(target, directory):
    with patch.object(hip, "_build_dir", return_value=SimpleNamespace(name=directory)), \
            patch.object(hip.subprocess, "run") as run:
        hip.build.__wrapped__(target)  # Avoid caching a mock binary.
    return [arg for arg in run.call_args.args[0] if arg.startswith("-DGFX942_GQA_B4_T4")]


@pytest.mark.parametrize("enabled", [False, True])
def test_hip_build_and_dispatch(tmp_path, monkeypatch, enabled):
    monkeypatch.setenv("GFX942_GQA_B4_T4", str(int(enabled)))
    flags = _build_flags("libgfx942_kernels.so", tmp_path)
    assert flags == ([] if enabled else ["-DGFX942_GQA_B4_T4=0"])
    assert _build_flags("rocm_prof_bench", tmp_path) == flags
    assert not _build_flags("libhip_graph.so", tmp_path)

    # Run the actual HIP dispatch with the existing CPU launch recorder.
    from .test_rocm_hip import _HOST_HIP
    compiler = shutil.which("g++")
    if not compiler or not sys.platform.startswith("linux"):
        pytest.skip("Linux host compiler unavailable")
    headers = tmp_path / "hip"
    headers.mkdir()
    (headers / "hip_fp16.h").touch()
    (headers / "hip_runtime.h").write_text(_HOST_HIP)
    check = tmp_path / "dispatch"
    subprocess.run([compiler, "-std=c++17", *flags, "-I", tmp_path, "-I", Path(hip.__file__).parent,
                    "-x", "c++", "-", "-o", check], input=_DISPATCH, text=True, check=True)
    for batch, heads, tile, splits in [(4, 64, 4 if enabled else 2, 32 if enabled else 16),
                                       (16, 32, 2, 8), (48, 32, 4, 1)]:
        shape = replace(real_model.MODELS["Qwen3-8B"], heads=heads)
        weights = SimpleNamespace(shape=shape, variant=2, q4=False)
        session = real_model.Session(None, int, weights, batch, 512, capacity=4096)
        assert (session.gqa_heads, session.splits) == (tile, splits)
        ir = replace(_ir(batch), group_size=heads // shape.kv, capacity=session.capacity)
        schedule = gqa.select_split_kv(ir, gqa.mi300x_resources(), candidate_splits=[splits])
        assert schedule.split_k == splits and schedule.workspace_bytes == (session.split_tmp or 0)
        assert session.split_tmp == (batch * heads * splits * 528 if splits > 1 else None)
        subprocess.run([check, str(batch), str(heads), str(session.gqa_heads), str(session.splits)], check=True)


_DISPATCH = r"""
#include "gfx942_kernels.hip"
#include <cassert>
int main(int argc, char **argv) {
    int batch = atoi(argv[1]), heads = atoi(argv[2]), tile = atoi(argv[3]), splits = atoi(argv[4]);
    int dims[] = {batch, 1, heads, 8, 128, 4096, 0, splits};
    alignas(16) int span[4]{};
    void *args[] = {span, span, span, span, span, splits > 1 ? span : nullptr};
    assert(!launch("gqa_decode_attn_bf16", nullptr, args, dims, nullptr, 2));
    if (splits == 1) {
        assert(calls.size() == 1 && calls[0].find("gqa_cta_split<4, 8>") != std::string::npos);
        assert(gridDim.x == batch * heads / tile && blockDim.x == 512);
    } else {
        assert(calls[0].find("attn_split_v2<" + std::to_string(tile) + ">") != std::string::npos);
        assert(calls.size() == 2 && calls[1] == "attn_reduce");
        assert(gridDim.x == batch * heads && gridDim.y == 1 && blockDim.x == 64);
        args[5] = nullptr;
        assert(launch("gqa_decode_attn_bf16", nullptr, args, dims, nullptr, 2) == hipErrorInvalidValue);
    }
}
"""


@pytest.mark.parametrize("backend", ["cuda_cute", "rocm_hip"])
def test_staged_imports(tmp_path, backend):
    if backend == "cuda_cute":
        assert "lower/gqa_flash_decode" in cuda_stage.CORE
        files = cuda_stage.manifest(numcheck=False)
        modules = "emit, graph_runner, cascade_attn"
    else:
        assert "lower/gqa_flash_decode.py" in hip_stage.CORE
        files = hip_stage.manifest()
        modules = "real_model, graph_runner"
    assert "selkie/lower/gqa_flash_decode.py" in files
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    subprocess.run([sys.executable, "-E", "-B", "-c", f"""
import sys
from selkie.lower import gqa_flash_decode
from selkie.backends.{backend} import {modules}
assert "torch" not in sys.modules
"""], cwd=tmp_path, check=True, timeout=30)


def test_fresh_process_without_torch():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "torch":
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
assert "torch" not in sys.modules
from selkie.tests import test_wave44_integrated as wave
resources = wave.hw_solver.live_decode_resources(wave.resolve_profile("l4_24gb_sm89"))
assert wave.gqa.select_split_kv(wave._ir(1), resources).split_k > 0
wave.test_cuda_decode_capture(16, "bf16", "direct")
wave.test_cuda_decode_capture(1, "fp8", "split")
wave.test_prefix_workspace(4096, 4, "cascade")
weights = wave.SimpleNamespace(shape=wave.real_model.MODELS["Qwen3-8B"], variant=2, q4=False)
assert wave.real_model.Session(None, int, weights, 4, 512).split_tmp
wave._build_flags("libgfx942_kernels.so", ".")
assert wave.cuda_stage.manifest(numcheck=False) and wave.hip_stage.manifest()
assert "torch" not in sys.modules
"""], check=True, timeout=30)
