"""CUDA optimizer admission and runtime regressions using CPU graph drivers."""
from dataclasses import replace

import pytest

from selkie import model_sim
from selkie.backends.cuda_cute import CudaBackendRunner, MockCudaGraphDriver, build_cuda_graph_plan
from selkie.ir import OpNode, TensorSpec
from selkie.lower.counters import BACKING_WORDS
from selkie.lower.execution_plan import RoundControlBlock
from selkie.lower.plan import lower, verify_plan
from selkie.models import (
    Qwen4Config, shortlist_decoder, sparse_decoder, llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp,
)
from selkie.ops import OpKind
from selkie.optimize import optimize
from selkie.schedule import Schedule
from selkie.target import replace_profile_consistent


@pytest.mark.parametrize("model", [shortlist_decoder, sparse_decoder, llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b])
def test_model_specific_mock_abba(model, tmp_path):
    profile = model_sim.resolve_profile("a100")
    runner = CudaBackendRunner(profile, allow_mock=True)
    log = tmp_path / "residuals"
    result = optimize(model(), profile, runner=runner, residual_log_path=log)
    assert result.incumbent.executable and runner.driver.instantiations >= 2
    assert not result.residuals and not result.alerts and not log.exists()
    for candidate in result.candidates:
        assert candidate.executable
        if model in (qwen3_30b_a3b, qwen4_35b_a3b):
            assert candidate.split_k_qkv == candidate.split_k_oproj == 1
        assert runner.benchmark_abba(result.incumbent, candidate, blocks=1) == (
            result.incumbent.gpu_ms_per_round, candidate.gpu_ms_per_round)
    assert result.best.gpu_ms_per_round == min(c.gpu_ms_per_round for c in result.candidates)


@pytest.mark.parametrize("target", ["a100", "t4", "l4"])
def test_unsupported_width_is_prediction_only(target):
    profile = model_sim.resolve_profile(target)
    runner = CudaBackendRunner(profile, allow_mock=True)
    result = optimize(shortlist_decoder(max_verify_m=2), profile, runner=runner)
    assert result.candidates and runner.driver.instantiations == 0
    for candidate in (*result.candidates, *result.pareto_frontier):
        assert candidate.gpu_ms_per_round > 0
        assert not candidate.executable and candidate.physical_plan is None


def test_unsupported_cuda_precision_and_arch_are_prediction_only():
    spec = llama3_8b(layers=1)
    t4 = model_sim.resolve_profile("t4")
    with pytest.raises(ValueError, match="BF16"):
        verify_plan(lower(spec), t4)
    a100 = model_sim.resolve_profile("a100")
    unsupported = replace(a100, key=replace(a100.key, arch="sm120"))
    for target in (t4, unsupported):
        result = optimize(spec, target)
        assert result.incumbent.backend == "cuda_cute"
        assert all(not c.executable and c.physical_plan is None
                   for c in (*result.candidates, *result.pareto_frontier))


def test_cuda_rechecks_q4_schedules_after_portable_lowering():
    spec = qwen3_30b_a3b(layers=1)
    split = Schedule(split_k=2, sync_mode="ltw_slab")
    choices = tuple(split if op.op_id.endswith("q_proj") else Schedule() for op in spec.ops)
    plan = lower(spec, choices=choices)
    with pytest.raises(ValueError, match="Q4 linear"):
        verify_plan(plan, model_sim.resolve_profile("a100"))
    with pytest.raises(ValueError, match="Q4 linear"):
        build_cuda_graph_plan(plan, arch="sm80", bucket_m=8)


@pytest.mark.parametrize("model", [shortlist_decoder, sparse_decoder, llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b])
def test_cuda_memory_cap_includes_round_storage(model):
    spec = model()
    profile = model_sim.resolve_profile("a100")
    base = model_sim.weight_pack_bytes(spec)[0] + model_sim.state_slot_bytes(spec)
    small = optimize(spec, profile, ctx=1, max_ram_bytes=base)
    assert not small.incumbent.executable and small.incumbent.physical_plan is None
    assert small.incumbent.peak_ram_bytes <= base
    candidate = optimize(spec, profile, ctx=1).incumbent
    graph = build_cuda_graph_plan(candidate.physical_plan, arch="sm80",
                                  bucket_m=spec.max_verify_m, flash_splits=candidate.flash_splits)
    slab_count = max(1, len({c.slab_id for c in candidate.physical_plan.counters}))
    assert sum(n for name, _, n in graph.wipe_spans if name.startswith("__ltw_")) == slab_count * BACKING_WORDS * 4
    # scratch_bytes includes the Qwen4 journals already in graph.wipe_spans.
    required = base + candidate.scratch_bytes + slab_count * BACKING_WORDS * 4 + 256
    assert required >= model_sim.weight_pack_bytes(spec)[0] + sum(n for _, _, n in graph.wipe_spans)
    assert candidate.peak_ram_bytes == required
    assert optimize(spec, profile, ctx=1, max_ram_bytes=required).incumbent.executable
    assert not optimize(spec, profile, ctx=1, max_ram_bytes=required - 1).incumbent.executable


def test_verification_uploads_selected_context_with_inactive_rows():
    class Capture(MockCudaGraphDriver):
        def launch(self, rcb):
            uploads.append(RoundControlBlock.unpack(rcb))
            return super().launch(rcb)

    uploads = []
    profile = model_sim.resolve_profile("a100")
    runner = CudaBackendRunner(profile, allow_mock=True, driver=Capture())
    candidate = optimize(shortlist_decoder(max_verify_m=4), profile, ctx=1031).incumbent
    assert runner.compile_and_verify(candidate)
    assert [r.ltw_epoch for r in uploads] == [1, 2]
    for r in uploads:
        assert r.active_M == r.bucket_M == r.tree_depth == 4
        assert (r.pos, r.kv_span, r.max_ctx, r.flash_splits) == (1027, 1031, 4096, candidate.flash_splits)
        assert (r.ring_cursor, r.conv_cursor) == (3, 3)
        assert r.anc == (-1, 0, 1, 2, -2, -2, -2, -2)
        assert r.row_pos == (1027, 1028, 1029, 1030, 0, 0, 0, 0)
        assert r.tree_mask == (1, 3, 7, 15, 0, 0, 0, 0)


@pytest.mark.parametrize(("build", "reason"), [
    (lambda: qwen4_35b_a3b(Qwen4Config.tiny()), "DeltaNet"),
    (lambda: qwen4_35b_a3b(layers=4, head_dim=64), "sparse attention"),
    (lambda: qwen4_35b_a3b(layers=1, expert_codec="fp16"), "grouped MoE"),
    (lambda: llama3_8b(layers=1, head_dim=514), "HD <= 512"),
])
def test_unsupported_cuda_entries_are_prediction_only(build, reason):
    profile = model_sim.resolve_profile("a100")
    spec = build()
    plan = lower(spec)
    with pytest.raises(ValueError, match=reason):
        verify_plan(plan, profile)
    with pytest.raises(ValueError, match=reason):
        build_cuda_graph_plan(plan, arch="sm80", bucket_m=spec.max_verify_m)
    runner = CudaBackendRunner(profile, allow_mock=True)
    result = optimize(spec, profile, runner=runner)
    assert all(not c.executable and c.physical_plan is None
               for c in (*result.candidates, *result.pareto_frontier))
    assert runner.driver.instantiations == 0


def test_cuda_delta_dynamic_value_width_and_state_index_bound():
    profile = model_sim.resolve_profile("a100")
    config = Qwen4Config.tiny(layers=1, D_k=64, D_v=16)
    plan = lower(qwen4_35b_a3b(config), profile)
    graph = build_cuda_graph_plan(plan, arch="sm80")
    delta = next(node for node in graph.nodes if node.kernel_name == "selkie_delta_verify_dk64")
    assert delta.grid == (config.H_v * config.D_v, 1, 1)
    # The grid fits, but a per-batch state element index would overflow uint32.
    oversized = qwen4_35b_a3b(config, D_v=2**32 // (config.H_v * config.D_k) + 1)
    with pytest.raises(ValueError, match="DeltaNet"):
        lower(oversized, profile)
    with pytest.raises(ValueError, match="DeltaNet"):
        build_cuda_graph_plan(lower(oversized), arch="sm80")


def test_cuda_repeated_projection_preserves_weight_dimensions():
    spec = qwen4_mtp()
    plan = lower(spec, model_sim.resolve_profile("a100"))
    graph = build_cuda_graph_plan(plan, arch="sm80", bucket_m=spec.max_verify_m)
    node = next(n for n in graph.nodes if n.op_id == "fc_hidden")
    assert node.kernel_shape == (4 * spec.max_verify_m, spec.d_model, spec.d_model)


def test_no_implicit_cuda_row_kernel_for_unsupported_operation():
    spec = shortlist_decoder()
    region = OpNode("region", OpKind.RegionEpoch, ("x",),
                    (TensorSpec("region", "bf16", (1, spec.max_verify_m, spec.d_model)),),
                    attrs=(("disjoint_effects", True), ("mode", "serial")))
    plan = lower(replace(spec, pre_ops=(*spec.pre_ops, region)))
    with pytest.raises(ValueError, match="unsupported CUDA operation"):
        verify_plan(plan, model_sim.resolve_profile("a100"))
    with pytest.raises(ValueError, match="unsupported CUDA operation"):
        build_cuda_graph_plan(plan, arch="sm80")


@pytest.mark.parametrize(("build", "too_small", "enough"), [
    (shortlist_decoder, 512, 768),
    (lambda: qwen4_35b_a3b(layers=1), 1023, 1024),
])
def test_cuda_static_and_dynamic_shared_memory(build, too_small, enough):
    profile = model_sim.resolve_profile("a100")
    small = replace_profile_consistent(profile, shared_bytes=too_small)
    spec = build()
    runner = CudaBackendRunner(small, allow_mock=True)
    result = optimize(spec, small, runner=runner)
    assert not result.incumbent.executable and runner.driver.instantiations == 0
    with pytest.raises(ValueError, match="CUDA target limits"):
        runner.compile_plan(lower(spec), bucket_m=spec.max_verify_m)
    exact = replace_profile_consistent(profile, shared_bytes=enough)
    assert optimize(spec, exact).incumbent.executable


def test_cuda_reduction_threads_checked_independently_of_schedule():
    spec = shortlist_decoder()
    profile = model_sim.resolve_profile("a100")
    small = replace_profile_consistent(profile, max_threads=128)
    split = Schedule(split_k=2, simdgroups=1, sync_mode="ltw_slab")
    choices = tuple(split if op.op_id.endswith(".q_proj") else Schedule() for op in spec.ops)
    plan = lower(spec, choices=choices)
    verify_plan(plan, replace_profile_consistent(profile, max_threads=256))
    with pytest.raises(ValueError, match="CUDA target limits"):
        verify_plan(plan, small)
    with pytest.raises(ValueError, match="CUDA target limits"):
        CudaBackendRunner(small, allow_mock=True).compile_plan(plan)


@pytest.mark.parametrize("build", [shortlist_decoder, sparse_decoder])
def test_cuda_short_allocation_rejected_before_verification_or_abba(build):
    profile = model_sim.resolve_profile("a100")
    runner = CudaBackendRunner(profile, allow_mock=True)
    spec = build(max_len=1)
    result = optimize(spec, profile, ctx=1, runner=runner)
    assert all(not c.executable and c.physical_plan is None
               for c in (*result.candidates, *result.pareto_frontier))
    # Even when handed an unverified portable plan or a precompiled graph,
    # the runner must reject the invalid arm before opening either episode.
    bad = replace(result.incumbent, physical_plan=lower(spec))
    graph = runner.compile_plan(bad, bucket_m=spec.max_verify_m)
    good = replace(bad, speculative_m=1)
    with pytest.raises(ValueError, match="max_len"):
        runner.compile_and_verify(bad)
    with pytest.raises(ValueError, match="max_len"):
        runner.compile_and_verify(graph)
    with pytest.raises(ValueError, match="max_len"):
        runner.benchmark_abba(good, bad, blocks=1)
    with pytest.raises(ValueError, match="max_len"):
        runner.benchmark_abba(good, graph, blocks=1)
    assert runner.driver.instantiations == 0
    assert runner.compile_and_verify(good)
