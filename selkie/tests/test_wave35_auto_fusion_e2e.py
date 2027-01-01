"""CPU-only checks for the opt-in compiler and backend entry points."""
from dataclasses import replace
import subprocess
import sys
from types import SimpleNamespace

import pytest

from selkie import REFERENCE_TARGET_PROFILES, cli, models
from selkie.backends.cuda_cute.graph_runner import build_cuda_graph_plan, emit_cuda_subgraph
from selkie.backends.metal4.compile_model import compile_model_metal4, emit_metal4_subgraph
from selkie.backends.metal4.qwen4_plan import Qwen4Config, build_qwen4_execution_plans
from selkie.backends.rocm_hip.graph_runner import emit_hip_subgraph
from selkie.backends.tpu_pallas.emit import emit_pallas_subgraph
from selkie.codegen import BACKEND_TARGETS
from selkie.codegen.common import _CEmitter
from selkie.contracts import VerificationError
from selkie.dsl import AlgebraicExposurePolicy, ObservableContract
from selkie.lower import AutoFusionResult, execution_plan as ep, run_auto_fusion_pipeline
from selkie.lower.algebraic_exposure import expose_algebraic_dead_work
from selkie.lower.bytespan_annotator import annotate_plan_bytespans
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.lower.dag_scheduler import eliminate_scratch_war_aliases, verify_dag_schedule
from selkie.lower.fusion import verify_fused_graph
from selkie.lower.plan import auto_fuse_cuda_model
from selkie.lower.prefusion import build_prefusion_plan, verify_prefusion
from selkie.lower.subgraph_ir import ReductionStage
from selkie.lower.tpu_plan import auto_fuse_tpu_model
from selkie.numcheck.registry import CPUAdapter, NumcheckRegistry
from . import test_dag_acyclic
from .test_w35_dag_scheduler import (
    KERNELS, RAW, READ, SLOTS, WRITE, _Hip, _build, _counts, _epoch, _op, _ops, _scratch_sources,
)
from .test_w35_subgraph_codegen import compare, post_qkv, read_norm_quant


def _fork():
    return _build((_epoch(0, _op("a")), _epoch(1, _op("b", 128)), _epoch(2, _op("c", 0, READ))))


def _reuse():
    return _build((_epoch(0, _op("prior", access=READ)), _epoch(1, _op("new")),
                   _epoch(2, _op("use", access=READ))))


def _audit(original, scheduled, layout=None):
    annotated = annotate_plan_bytespans(original, layout)
    moved, moves = eliminate_scratch_war_aliases(annotated.epochs, annotated.slots)
    report = verify_dag_schedule(
        _ops(replace(annotated, epochs=moved)), scheduled.epochs, scheduled.slots,
        rcb_slot=original.rcb_slot, ltw_slab_slot=original.ltw_slab_slot)
    assert report["hazard_violations"] == report["fixed_edge_violations"] == 0
    assert report["proof_exceptions"] == sum(len(e.partition_proofs) for e in original.epochs)
    assert scheduled.slots == original.slots and scheduled.wipe_slots == original.wipe_slots
    ep.verify_execution_plan(scheduled, cache_line_bytes=128)
    return moves


@pytest.mark.parametrize("backend,emit", [
    ("msl", emit_metal4_subgraph), ("cuda", emit_cuda_subgraph),
    ("hip", emit_hip_subgraph), ("pallas", emit_pallas_subgraph),
])
def test_pipeline_and_offline_emitters(backend, emit):
    model = models.llama3_8b(layers=1)
    contract = ObservableContract("prefill_chunk", 4, last=4, finite_scope="declared",
                                  values=((model.post_ops[-1].outputs[0].name, 15),))
    cert = expose_algebraic_dead_work(
        model, specialize_causal_slice(model, contract),
        AlgebraicExposurePolicy(2, chain_only=True, indexed_loads=True))
    programs = (read_norm_quant(4), post_qkv(4))
    original = _reuse()
    result = run_auto_fusion_pipeline(
        model, backend=backend, programs=programs, certificate=cert, prefusion_kwargs={"contract": contract},
        execution_plan=original, numcheck_seed=19)
    assert isinstance(result, AutoFusionResult)
    verify_prefusion(model, result.prefusion_plan)
    assert result.prefusion_plan.consumed_witness_count == len(cert.rewrites) > 0
    graph = result.fused_graph
    assert graph.cost_guided and graph.cost_decisions and graph.allow_sibling_fusion
    assert graph.prefusion_digest == result.prefusion_plan.digest
    verify_fused_graph(graph, proof_carrying=True)
    assert result.subgraph_programs == programs and result.backend == backend
    assert result.target_spec == BACKEND_TARGETS[backend] and result.emission_ms > 0
    assert result.dag_stats.epoch_count == 2 and result.dag_stats.war_relocations == 1
    assert result.dag_stats.barrier_counts == {"NONE": 1, "DEVICE_RAW": 1}
    assert _audit(original, result.execution_plan) == result.war_relocations
    registry = NumcheckRegistry(result.numcheck_cases)
    for program, kernel in zip(programs, result.emitted_kernels, strict=True):
        assert program.validate() and kernel.source and kernel.entry_points
        assert kernel.target == result.target_spec and kernel.backend == backend
        assert kernel == emit(program)
        case = registry.get_case(program.name)
        assert dict(case.metadata)["seed"] == 19
        shape = dict(case.default_shape)
        inputs, _ = case.make_inputs(7, shape, ())
        candidate = CPUAdapter().run_case(case, shape=shape, arch=None, cold=True)
        compare(candidate(inputs), case.make_reference()(inputs))


def test_derived_program_and_controls():
    spec = models.llama3_8b(layers=1)
    plan = _reuse()
    result = run_auto_fusion_pipeline(spec, execution_plan=plan, schedule_dag_opt=False, emit_numcheck=False)
    assert result.execution_plan is plan and result.dag_stats is None
    assert not result.war_relocations and not result.numcheck_cases
    assert result.prefusion_plan.consumed_witness_count == 0
    program, = result.subgraph_programs
    source = next(o for o in spec.ops if o.op_id == dict(program.metadata)["source_op"])
    assert dict(source.attrs)["op"] == "add" and dict(program.dims)["d"] == source.outputs[0].shape[-1]
    for helper, backend, key in ((auto_fuse_cuda_model, "cuda", "h100_sm90"),
                                 (auto_fuse_tpu_model, "pallas", "tpu_v6e_1")):
        run = helper(spec, prefusion=result.prefusion_plan, profile=REFERENCE_TARGET_PROFILES[key],
                     programs=(program,), execution_plan=plan, eliminate_war_aliases=False)
        assert run.emitted_kernels[0].backend == backend
        assert run.dag_stats.war_relocations == 0 and not run.war_relocations
        _counts(run.execution_plan, epochs=3, raw=1, war=1)
    with pytest.raises(VerificationError):
        run_auto_fusion_pipeline(spec, prefusion=replace(result.prefusion_plan, digest="invalid"))
    with pytest.raises(ValueError, match="target"):
        run_auto_fusion_pipeline(spec, backend="hip", target="cuda")
    with pytest.raises(ValueError, match="axes"):
        run_auto_fusion_pipeline(spec, programs=(replace(program, dims=()),))


def test_legacy_digest_and_verified_partition():
    plan = _fork()
    assert plan.plan_digest == "de06d0416534c1ede09f99ab7234a15360fcf71c82cf8510bdefea00034cb7a6"
    assert plan == plan.with_epochs(plan.epochs, schedule_dag_opt=False, dag_arena=object())
    proof = ep.PartitionProof("split", 2, 0, 256, 128, (0, 1), (0, 1), source_op_id="classify")

    def writer(i, *, broad=False):
        lo, hi = (0, 256) if broad else (128*i, 128*(i + 1))
        span = ep.ByteSpan(lo, hi, WRITE, ("split", i))
        return replace(_op(f"writer{i}"), bindings=(ep.BufferBinding(0, 2, 0, WRITE, 256, (span,)),))

    epochs = (_epoch(0, _op("classify", 256)),
              replace(_epoch(1, writer(0), writer(1), barrier=RAW), partition_proofs=(proof,)))
    with pytest.raises(VerificationError, match="uncertified span"):
        _build((epochs[0], replace(epochs[1], ops=(writer(0, broad=True), writer(1, broad=True)))))
    original = _build(epochs)
    scheduled = ep.build_execution_plan(1, SLOTS, epochs, KERNELS, rcb_slot=0, out_slot=1,
                                        schedule_dag_opt=True)
    assert scheduled.epochs[1].partition_proofs == (proof,)
    _audit(original, scheduled)


@pytest.mark.parametrize("builder,legacy,epochs,raw,war,optimized,cut,fused_epochs", [
    (models.qwen3_30b_a3b, "ea11d68db71f3ddc7fe625ec7b6b4371d03b7dcb07063b27bf58c69a3a68e0f2",
     778, 729, 0, 680, 288, 490),
    (models.llama3_8b, "23042699d3c43ec5e0c86a2ef5e4af1e8768277d3cd86fe1d44e689654c33ea3",
     393, 360, 32, 359, 128, 265),
])
def test_metal_real_tapes(builder, legacy, epochs, raw, war, optimized, cut, fused_epochs):
    model = builder()
    bundle = compile_model_metal4(model, buckets=(1,), enable_glue=False)
    plan, = bundle.named_plans["target_ar"]
    assert plan.plan_digest == legacy
    _counts(plan, epochs=epochs, raw=raw, war=war)
    fused = compile_model_metal4(model, buckets=(1,)).execution_plan
    _counts(fused, epochs=fused_epochs, raw=fused_epochs - 1)
    assert len(_ops(plan)) - len(_ops(fused)) == cut
    layout = bundle.logical_slot_map
    assert plan == plan.with_epochs(plan.epochs, schedule_dag_opt=False, dag_layout_map=layout)
    rebuilt = ep.build_execution_plan(
        1, plan.slots, plan.epochs, plan.kernels, rcb_slot=plan.rcb_slot, out_slot=plan.out_slot,
        ltw_slab_slot=plan.ltw_slab_slot, physical=plan.physical, force_direct=True,
        schedule_dag_opt=True, dag_layout_map=layout)
    _counts(rebuilt, epochs=optimized, raw=optimized - 1)
    moves = _audit(plan, rebuilt, layout)
    assert len(moves) == war
    if war:
        scratch, = (s for s in plan.slots if s.storage is ep.StorageClass.SCRATCH_TEMP)
        assert _scratch_sources(rebuilt, scratch) == _scratch_sources(plan, scratch)
    prefusion = build_prefusion_plan(model)
    compiled = compile_model_metal4(model, buckets=(1,), enable_glue=False,
                                    cost_guided=True, schedule_dag_opt=True,
                                    prefusion=prefusion, proof_carrying_verify=True)
    assert compiled.graph.cost_guided and compiled.graph.prefusion_digest == prefusion.digest
    assert compiled.named_plans["target_ar"] == (rebuilt,)


def test_qwen4_buckets():
    config = Qwen4Config()
    original = build_qwen4_execution_plans(config)
    plan, = original.named_plans["target_ar"]
    assert plan.plan_digest == "6bfea5560448b5d8eeb1357dc5a1fa30f6b077968cbce273831719b0fb89fe73"
    compiled = build_qwen4_execution_plans(config, schedule_dag_opt=True)
    scheduled, = compiled.named_plans["target_ar"]
    _counts(scheduled, epochs=616, raw=615)
    _audit(plan, scheduled, original.logical_slot_map)
    assert compiled.named_plans.keys() == original.named_plans.keys()
    for kind, plans in compiled.named_plans.items():
        for old, new in zip(original.named_plans[kind], plans, strict=True):
            assert old.slots == new.slots and old.bucket_m == new.bucket_m
            ep.verify_execution_plan(new, cache_line_bytes=128)


def test_cuda_graph_and_hip_capture():
    plan = _fork()
    assert build_cuda_graph_plan(plan).concurrent_epochs == 0
    graph = build_cuda_graph_plan(plan, schedule_dag_opt=True)
    assert graph.concurrent_epochs == 1
    assert {graph.nodes[e.src_id].op_id for e in graph.edges if graph.nodes[e.dst_id].op_id == "c"} == {"a"}
    with _Hip() as driver:
        options = dict(schedule_dag_opt=True, launcher=driver.emit, event_api=driver)
        with pytest.raises(ValueError, match="slots"):
            driver.build_dag(plan.epochs, **options)
        for source, extra in ((plan, {}), (plan.epochs, {"slots": plan.slots})):
            captured = driver.build_dag(source, **options, **extra)
            assert (captured.epoch_count, captured.op_count, captured.concurrent_epochs) == (2, 3, 1)
            assert captured.edges == ((0, 1, "DEVICE_RAW"),)
            assert (captured.fork_events, captured.join_events) == (1, 2)
            captured.close()
    assert not driver.handles


def test_cuda_renamed_bindings_and_explicit_fence():
    graph = build_cuda_graph_plan(_reuse(), schedule_dag_opt=True)
    offsets = {n.op_id: n.bindings[0].byte_offset for n in graph.nodes if n.bindings}
    assert offsets["prior"] == 0 and offsets["new"] == offsets["use"] != 0
    plan = _build((_epoch(0, _op("a")), _epoch(1, _op("b", 128), barrier=RAW)))
    graph = build_cuda_graph_plan(plan, schedule_dag_opt=True)
    assert not graph.concurrent_epochs
    assert any(graph.nodes[e.src_id].op_id == "a" and graph.nodes[e.dst_id].op_id == "b"
               and e.kind == "DEVICE_RAW" for e in graph.edges)


def test_wave_and_vmem_limits():
    program = read_norm_quant(4)
    assert emit_hip_subgraph(program, wave_size=32).target.wave_size == 32
    assert emit_hip_subgraph(program, "gfx942", wave_size=64).target.wave_size == 64
    target = BACKEND_TARGETS["pallas"]
    size = emit_pallas_subgraph(program, target).vmem_bytes
    assert 0 < size <= target.vmem_limit_bytes
    for limit in (size - 1, 0, None):
        with pytest.raises(ValueError, match="VMEM"):
            emit_pallas_subgraph(program, replace(target, vmem_limit_bytes=limit))


def test_offline_imports_and_layers():
    assert test_dag_acyclic._layer("selkie.codegen") == cli._layer("selkie.codegen") == 3
    subprocess.run([sys.executable, "-c", """
import sys
from selkie import models
from selkie.backends.tpu_pallas.emit import emit_pallas_subgraph
from selkie.lower.tpu_plan import auto_fuse_tpu_model
result = auto_fuse_tpu_model(models.llama3_8b(layers=1))
assert emit_pallas_subgraph(result.subgraph_programs[0]).source
assert not {'jax', 'jaxlib', 'mlx', 'torch', 'triton', 'cupy', 'cuda'}.intersection(sys.modules)
"""], check=True)


def test_strip_guard_requires_split_coordinate():
    stage = ReductionStage(mode="split_2pass", split_axis="d", split_factor=2)
    lines = []
    emitter = SimpleNamespace(stage=SimpleNamespace(reduction_stage=stage), d={"d": 64}, put=lines.append)
    _CEmitter.strip_guard(emitter, {"m": "row"})
    assert not lines
    _CEmitter.strip_guard(emitter, {"d": "col"})
    assert len(lines) == 1 and "col < part * 64 / 2" in lines[0]
