"""Offline execution coverage and dispatch receipts for the BF16 decoder ABI."""
from collections import Counter
from dataclasses import replace
import shutil
import subprocess
import sys

import numpy as np
import pytest

from selkie.backends.cuda_cute.region_lowering import CudaAdapter
from selkie.backends.metal4.region_lowering import MetalAdapter
from selkie.backends.rocm_hip.region_lowering import HipAdapter, mock_dispatch
from selkie.backends.tpu_pallas.region_lowering import TpuAdapter
from selkie.dsl import DeploymentOverlay, ObservableContract
from selkie.hw_bayes import resolve_hardware, target_from_resolved_profile
from selkie.hw_detect import HardwareProbeResult
from selkie.hw_knowledge import reference_hw_knowledge
from selkie.lower.auto_fuse import run_auto_fusion_pipeline
from selkie.lower.dsl import lower_overlay_to_target
from selkie.lower.execution_ir import LaunchNode
from selkie.lower.execution_plan import verify_execution_plan
from selkie.lower.fusion import fuse_model
from selkie.lower.physical_pricing import FusionWorkload
from selkie.lower.region_lowering import (
    RegionContext, capabilities_for, realize_graph, resolve_region,
)
from selkie.lower.tpu_plan import verify_tpu_execution_plan
from selkie.model_sim import resolve_profile
from selkie.models import llama3_8b
from selkie.schedule import schedule_arch, schedule_backend


def _mi300x():
    probe = HardwareProbeResult(platform="amd_rocm", raw_name="MI300X", confidence=1.)
    return target_from_resolved_profile(resolve_hardware(probe, read_only=True))


@pytest.mark.parametrize("backend,adapter,target", [
    ("msl", MetalAdapter(), "m5_ultra_80c"), ("hip", HipAdapter(), None),
    ("cuda", CudaAdapter(), "h100_sm90"), ("pallas", TpuAdapter(), "tpu_v6e_1"),
])
def test_reference_coverage(backend, adapter, target):
    model = llama3_8b(layers=1)
    profile = reference_hw_knowledge(target) if target else _mi300x()
    pipeline = run_auto_fusion_pipeline(model, profile_or_hw=profile, backend=backend, adapter=adapter,
                                        cost_guided=True, emit_numcheck=False)
    x = pipeline.executable
    assert x.plan is pipeline.execution_plan and not pipeline.subgraph_programs
    verify_execution_plan(x.plan, profile=resolve_profile(profile))
    assert x.coverage.percent == 100 and not x.coverage.unresolved_artifacts
    assert Counter(x.coverage.covered_op_ids) == Counter(o.op_id for o in model.ops)
    launches = [op for e in x.plan.epochs for op in e.ops if isinstance(op, LaunchNode)]
    baseline = realize_graph(fuse_model(model, enabled_rules=()), adapter, profile=profile)
    unfused = sum(r.dispatches for r in baseline.regions)
    assert len(launches) < unfused
    assert sum(r.dispatches for r in x.regions) == len(launches)
    assert all(r.dispatches == len(r.footprints) == len(r.artifacts) and r.estimated_us > 0
               and r.work.source_op_ids == r.member_ids for r in x.regions)
    assert any(r.dispatches < len(r.member_ids) and r.kind != "decomposed" for r in x.regions)
    assert all(r.delta_fuse == 0. and r.fallback_reason for r in x.regions if r.kind == "decomposed")
    for ref in x.plan.kernels:
        d = x.artifacts[ref.source_key]
        assert d.entry_name == ref.entry_name and ref.entry_name + "(" in d.source
    print(f"{adapter.backend} coverage={len(x.coverage.covered_op_ids)}/{len(model.ops)} "
          f"({x.coverage.percent:g}%) unresolved={len(x.coverage.unresolved_artifacts)} "
          f"dispatches={unfused}->{len(launches)}")
    if backend == "msl":
        merges = [r for r, f in zip(x.regions, pipeline.fused_graph.ops) if f.pattern == "merge_quant"]
        assert len(merges) == 2
        assert all(r.kind == "decomposed" and r.dispatches == 2 and r.delta_fuse == 0 for r in merges)
        assert x.plan is x.native_payload.named_plans["target_vacr"][0]
        assert len(x.native_payload.named_plans["target_verify"][0].epochs) == 17
        print(f"Metal merge_quant dispatches={merges[0].dispatches} delta_fuse={merges[0].delta_fuse}")
    if backend == "cuda":
        assert any("mma.sync" in d.source for d in x.artifacts.values())
        assert all(d.threads == (32, 1, 1) for d in x.artifacts.values())
        assert all(stage.split_k == 1 for stages in x.native_payload.cuda_launches.values()
                   for stage in stages)
        assert not any(d.workspace for d in x.artifacts.values())
        regions = {r.region_id: r for r in x.regions}
        qkv = regions["l0.q_proj"]
        assert qkv.estimated_us < sum(r.estimated_us for r in baseline.regions if r.region_id in qkv.member_ids)
        assert "mma.sync" in x.artifacts[qkv.artifacts[0].source_key].source
        assert qkv.work.issued_shape == (1, 16, 4096)
        assert qkv.work.issued_flops == 2 * qkv.work.logical_flops
        assert regions["embedding"].footprints[0].dram_read_bytes == 8 * (4 + 4096 * 2)
    if backend in ("cuda", "hip"):
        attn = next(r for r in x.regions if r.region_id == "l0.attn")
        assert x.artifacts[attn.artifacts[0].source_key].attention.shared_scores
        assert attn.work.issued_flops == attn.work.logical_flops > 0
    if backend == "pallas":
        verify_tpu_execution_plan(x.native_payload, resolve_profile(profile))
        assert any("pl.pallas_call" in d.source and len(d.native.launches) == 3
                   for d in x.artifacts.values())
        flash, = (d for d in x.artifacts.values() if d.entry_name == "flash_attn_fp8_kv")
        assert flash.native.launches[0].family == flash.entry_name
        embed = next(iter(x.artifacts.values())).native
        table = np.arange(12).reshape(4, 3)
        np.testing.assert_array_equal(embed(np.array([1, 3]), table, jnp=np, jax=None, pl=None,
                                            pltpu=None), table[[1, 3]])


def test_gfx942_verified_deployment_and_cpu_mock():
    profile, model = _mi300x(), llama3_8b(layers=1)
    assert schedule_arch(profile) == "gfx942" and schedule_backend(profile) == "rocm_hip"
    report = lower_overlay_to_target(model, DeploymentOverlay(), profile)
    tape = report.execution_plan
    verify_execution_plan(tape)
    seen = []

    def issue(stage, args):
        assert stage.arch == "gfx942" and stage.wave_size == 64
        assert stage.threads == (64, 1, 1) and "#include <hip/hip_runtime.h>" in stage.source
        assert tuple(tape.slots[b.slot_id].name for b in args) == stage.reads + stage.writes
        seen.append(stage.entry_name)

    mock_dispatch(report, issue)
    assert len(seen) == len(model.ops) and seen[-1] == "selkie_hip_TreeVerifyCommit"
    assert report.cuda_launches is report.tpu_plan is None
    print(f"gfx942 backend={report.backend} Wave{profile.warp_size} epochs={len(tape.epochs)} "
          f"verify_execution_plan=PASS CPU_mock_dispatches={len(seen)}")
    with pytest.raises(ValueError, match="HIP"):
        replace(report, execution_plan=replace(tape, plan_digest="bad"))
    with pytest.raises(ValueError, match="Wave64"):
        lower_overlay_to_target(model, DeploymentOverlay(), replace(profile, warp_size=32))


def test_fail_closed_and_legacy_ownership():
    model = llama3_8b(layers=1)
    profile = resolve_profile("h100_sm90")
    graph = fuse_model(model)
    with pytest.raises(ValueError, match="mismatch"):
        realize_graph(graph, HipAdapter(), profile=profile)
    with pytest.raises(ValueError, match="unsupported leaf"):
        realize_graph(fuse_model(llama3_8b(layers=1, codec="q4_g64")), CudaAdapter(), profile=profile)
    report = lower_overlay_to_target(model, DeploymentOverlay(), profile)
    ctx = RegionContext(report, profile, lambda *_: pytest.fail("incompatible emitter called"))
    first = capabilities_for(profile, ())[0]
    for bad in (dict(arch="sm75"), dict(dtypes=()), dict(codecs=()), dict(layouts=()), dict(orders=()),
                dict(abi_version=2), dict(sync_kinds=()), dict(supports_dynamic_m=False)):
        with pytest.raises(ValueError, match="unsupported leaf"):
            resolve_region(graph.ops[0], ctx, (replace(first, **bad),))
    old = run_auto_fusion_pipeline(model, backend="cuda", profile_or_hw=profile, emit_numcheck=False)
    tape = lower_overlay_to_target(model, DeploymentOverlay(), "m5_ultra_80c").execution_plan
    current = run_auto_fusion_pipeline(model, backend="cuda", profile_or_hw=profile, adapter=CudaAdapter(),
                                       programs=old.subgraph_programs, execution_plan=tape,
                                       emit_numcheck=False, schedule_dag_opt=False)
    assert current.execution_plan is tape and current.executable.plan is not tape
    assert current.emitted_kernels == old.emitted_kernels and current.subgraph_programs
    template = run_auto_fusion_pipeline(model, backend="cuda", profile_or_hw=profile,
                                        adapter=CudaAdapter(), materialize=False)
    assert not hasattr(template, "executable")


def test_reject_unlinked_source_and_duplicate_coverage():
    graph = fuse_model(llama3_8b(layers=1))
    profile = resolve_profile("h100_sm90")
    result = realize_graph(graph, CudaAdapter(), profile=profile)
    key = next(iter(result.artifacts))
    artifacts = dict(result.artifacts)
    artifacts[key] = replace(artifacts[key], source="extern void missing();")

    class Broken:
        backend = "cuda_cute"

        def realize(self, graph, profile, overlay):
            return self.result

    adapter = Broken()
    adapter.result = replace(result, artifacts=artifacts)
    with pytest.raises(ValueError, match="unresolved"):
        realize_graph(graph, adapter, profile=profile)
    adapter.result = replace(result, regions=result.regions + result.regions[:1])
    with pytest.raises(ValueError, match="duplicate"):
        realize_graph(graph, adapter, profile=profile)


def test_broadcast_activation_rejected_before_gpu_emission():
    m = llama3_8b(layers=1)
    v, = m.visits
    o = next(o for o in v.ops if o.op_id == "l0.o_proj")
    out = replace(o.outputs[0], shape=(1, 8, 1), strides=(8, 1, 1))
    scalar = replace(o, outputs=(out,), attrs=tuple(sorted(dict(o.attrs, segments=(1,)).items())))
    packs = tuple(replace(p, weights=tuple(replace(w, shape=(1, 4096)) if w.name in o.weights else w
                                           for w in p.weights)) for p in m.weight_packs)
    v = replace(v, ops=tuple(scalar if node == o else node for node in v.ops))
    graph = fuse_model(replace(m, weight_packs=packs, visits=(v,)), enabled_rules=())
    for adapter, profile in ((CudaAdapter(), "h100_sm90"), (HipAdapter(), _mi300x())):
        with pytest.raises(ValueError, match="activation broadcast"):
            realize_graph(graph, adapter, profile=profile)


def test_norm_fence_and_stale_receipt():
    m = llama3_8b(layers=1)
    norm = m.post_ops[0]
    def graph(**options):
        return fuse_model(replace(m, post_ops=(replace(norm, **options), *m.post_ops[1:])), enabled_rules=())

    fenced = graph(attrs=tuple(sorted(dict(norm.attrs, bf16_before_scale=True).items())))
    for adapter, profile in ((CudaAdapter(), "h100_sm90"), (TpuAdapter(), "tpu_v6e_1"),
                             (HipAdapter(), _mi300x())):
        result = realize_graph(fenced, adapter, profile=profile)
        row = next(r for r in result.regions if r.region_id == "final_norm")
        source = result.artifacts[row.artifacts[0].source_key].source
        assert ("y.astype(jnp.bfloat16)" if profile == "tpu_v6e_1" else "float(bf(") in source
        with pytest.raises(ValueError, match="unsupported"):
            realize_graph(graph(weights=()), adapter, profile=profile)

    class Replay:
        backend = "rocm_hip"

        def realize(self, *args):
            return result

    with pytest.raises(ValueError, match="stale executable"):
        realize_graph(graph(), Replay(), profile=_mi300x())


def test_reject_unexecutable_scope():
    for options in (dict(contract=ObservableContract("prefill_chunk", 128)),
                    dict(workload=FusionWorkload(active_m=128))):
        with pytest.raises(ValueError, match="unsupported executable"):
            run_auto_fusion_pipeline(llama3_8b(layers=1), backend="cuda", adapter=CudaAdapter(),
                                     profile_or_hw=resolve_profile("h100_sm90"), **options)


def test_compare_emitted_fanout_to_native_leaves(monkeypatch):
    from selkie.backends.cuda_cute import region_lowering as cuda
    from selkie.lower.region_lowering import gpu_dispatch

    profile = resolve_profile("h100_sm90")
    graph = fuse_model(llama3_8b(layers=1), profile_or_hw=profile, cost_guided=True)
    original = cuda._emit
    def scalar(region, ctx, cap):
        if region.pattern == "fanout_linear":
            return (gpu_dispatch(region, ctx, hip=False),)
        return original(region, ctx, cap)

    monkeypatch.setattr(cuda, "_emit", scalar)
    x = realize_graph(graph, CudaAdapter(), profile=profile)
    qkv = next(r for r in x.regions if r.region_id == "l0.q_proj")
    assert qkv.kind == "decomposed" and qkv.dispatches == 3 and qkv.delta_fuse == 0
    assert all(d.entry_name != "selkie_cuda_fanout_linear" for d in x.artifacts.values())
    assert all(len(x.artifacts[k.source_key].writes) == 1 for k in qkv.artifacts)


def test_large_commit_is_partitioned():
    graph = fuse_model(llama3_8b(layers=9))
    for adapter, profile in ((CudaAdapter(), "h100_sm90"), (TpuAdapter(), "tpu_v6e_1"),
                             (HipAdapter(), _mi300x())):
        x = realize_graph(graph, adapter, profile=profile)
        commit = x.regions[-1]
        assert x.coverage.percent == 100 and commit.dispatches == 2
        assert all(len(op.bindings) <= 30 for e in commit.epochs for op in e.ops)
        assert tuple(name for k in commit.artifacts for name in x.artifacts[k.source_key].writes[1:]) == (
            graph.model.ops[-1].state_writes)
        if isinstance(adapter, HipAdapter):
            seen = []
            mock_dispatch(x.native_payload, lambda d, args: seen.append(d))
            assert len(seen) == len(graph.model.ops) + 1


def test_no_accelerator_imports():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
from selkie.backends.cuda_cute.region_lowering import CudaAdapter
from selkie.backends.rocm_hip.region_lowering import HipAdapter
from selkie.backends.metal4.region_lowering import MetalAdapter
from selkie.backends.tpu_pallas.region_lowering import TpuAdapter
from selkie.lower.region_lowering import realize_graph
from selkie.lower.fusion import fuse_model
from selkie.models import llama3_8b
realize_graph(fuse_model(llama3_8b(layers=1)), TpuAdapter(), profile="tpu_v6e_1")
assert not {"torch", "mlx", "jax", "jaxlib", "cuda", "cupy"}.intersection(sys.modules)
"""], check=True, timeout=30)


@pytest.mark.skipif(not shutil.which("g++"), reason="host C++ compiler unavailable")
@pytest.mark.parametrize("width", [1, 8])
def test_generated_gpu_bodies_parse_as_cpp(width):
    # Substitute only device declarations and intrinsics. Compile each
    # specialization in its own namespace without linking or loading an SDK.
    graph = fuse_model(llama3_8b(layers=1, max_verify_m=width))
    units = ["""
#include <cmath>
#include <cstdint>
#include <cstddef>
using namespace std;
struct { int x,y,z; } blockIdx, threadIdx, blockDim;
using hip_bfloat16 = float;
using __nv_bfloat16 = float;
float __float2bfloat16_rn(float x) {return x;}
float rsqrtf(float x) {return 1/std::sqrt(x);}
float __shfl_xor_sync(unsigned, float x, int) {return x;}
float __shfl_xor(float x, int) {return x;}
float __shfl_sync(unsigned, float x, int) {return x;}
float __shfl(float x, int) {return x;}
void __syncwarp() {}
#define SELKIE_CUDA_OPS_CUH
#define __shared__
#define __global__
"""]
    for adapter, target in ((CudaAdapter(), "h100_sm90"), (HipAdapter(), _mi300x())):
        result = realize_graph(graph, adapter, profile=target)
        for d in result.artifacts.values():
            body = "\n".join(s for s in d.source.splitlines() if not s.startswith("#include"))
            body = body.replace('extern "C" ', '')
            units.append(f"namespace unit{len(units)} {{\n{body}\n}}")
    subprocess.run(["g++", "-std=c++17", "-x", "c++", "-fsyntax-only", "-"],
                   input="\n".join(units), text=True, timeout=15, check=True)
