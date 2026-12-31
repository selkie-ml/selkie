"""Regression tests for backend, runtime, speculative decoding and model contracts."""

import numpy as np
import pytest
from selkie.tests.graphs import stencil_block


# Runtime scheduling, realized credit, and shared hardware.
from dataclasses import replace as _rt_replace

import selkie.runtime as _rt
from selkie.runtime import credit_kkt as _rt_credit, whole_chip_conc as _rt_chip
from selkie.tests.test_dynamic_scheduler import DENSE as _RT_DENSE, _job as _rt_job
from selkie.tests.test_ragged_ms_spec import _job as _rt_client, _point as _rt_point


@pytest.fixture(scope="module")
def rt_surface():
    from selkie.models import llama3_8b

    return _rt.CostSurface.from_models("m5_ultra_80c", {_RT_DENSE: llama3_8b(codec="q4_g64")},
                                       runtime="m4_direct")


def _rt_tick(queue, now):
    step = queue.select_next_step(now)
    receipt = _rt.StepReceipt(step.predicted_step_ms, dict.fromkeys(step.decode_job_ids, 1),
                              {}, dispatch_id=step.dispatch_id)
    now += receipt.actual_ms
    queue.commit_step(step, receipt, now)
    return now


def test_runtime_paced_sleeper_cannot_starve_backlogged_weighted_job(rt_surface):
    q = _rt.DynamicHeterogeneousScheduler(rt_surface, max_burst_k=1)
    paced = _rt.SLAConfig("interactive", target_tok_s=1, max_credit_tokens=0,
                          max_stall_ms=2000, p99_itl_cap_ms=2000, wfq_weight=3)
    q.on_job_arrival(_rt_job(0, alpha=0, sla=paced), 0)
    sla = _rt.SLAConfig("batch", max_stall_ms=10000)
    batch = _rt_job(1, alpha=0, sla=_rt_replace(sla, wfq_weight=2))
    q.on_job_arrival(batch, 0)
    now = 0.
    for _ in range(5):
        now = _rt_tick(q, now)
    before = batch.generated
    for i in range(5, 50):
        q.on_job_arrival(_rt_replace(_rt_job(i, alpha=0, sla=sla), arrival_ms=now, gen_target=1), now)
        now = _rt_tick(q, now)
    assert batch.generated - before >= 15


@pytest.mark.parametrize("stall_ms", [50, 101])
def test_runtime_zero_credit_stall_must_cover_pace_and_service(rt_surface, stall_ms):
    sla = _rt.SLAConfig("interactive", target_tok_s=10, max_credit_tokens=0, max_stall_ms=stall_ms)
    job = _rt_replace(_rt_job(sla=sla), gen_target=4)
    report = _rt.check_schedulability([job], rt_surface)
    assert not report.feasible and any("stall" in reason for reason in report.reasons)


def test_runtime_bounded_credit_cannot_sustain_stalls_shorter_than_pace(rt_surface):
    sla = _rt.SLAConfig("interactive", target_tok_s=10, max_credit_tokens=2, max_stall_ms=50)
    assert not _rt.check_schedulability([_rt_job(sla=sla)], rt_surface).feasible


def test_runtime_continuous_limits_prompt_streams(rt_surface):
    from copy import copy
    from selkie.runtime.serve_sim import _Continuous

    surface = copy(rt_surface)
    surface.max_t = 1
    step = _Continuous(surface, True, True).select([_rt_job(i, prompt=1) for i in range(16)], 0)
    assert len(step.prefill_alloc) == 1 and not step.decode_job_ids


def test_runtime_completion_burst_reprices_linear_number_of_cohorts(rt_surface):
    class Counter(_rt.DynamicHeterogeneousScheduler):
        work = 0

        def _prepare(self, *args):
            self.work += 1
            return super()._prepare(*args)

    q = Counter(rt_surface)
    for i in range(256):
        q.on_job_arrival(_rt_replace(_rt_job(i), gen_target=1), 0)
    now = 0.
    for _ in range(16):
        now = _rt_tick(q, now)
    assert not q.jobs and q.work <= 2 * 16


def test_runtime_credit_fallback_excludes_pacing_from_stall():
    sla = _rt.SLAConfig("interactive", target_tok_s=50, max_stall_ms=10, max_credit_tokens=1)
    paced = _rt_client("paced", sla=sla, gen_target=3)
    urgent = _rt_client("urgent", arrival_ms=24., gen_target=1,
                        sla=_rt.SLAConfig("interactive", ttft_cap_ms=6))
    table = _rt.RaggedPriceTable.from_points([_rt_point()])
    replay = _rt.replay_credit_serving([paced, urgent], table, policy="realized_credit_kkt",
                                       duration_ms=32., jitter_ms=2.)
    assert replay.total_produced == 4 and replay.deadline_misses == 0
    _rt.update_realized_credit(paced, 4., 2)
    assert _rt.realized_credit_slack_ms(paced, 24.) == pytest.approx(8.)


def test_runtime_unpriced_deadline_expires_once():
    job = _rt_client(gen_target=1, sla=_rt.SLAConfig("interactive", ttft_cap_ms=2))
    table = _rt.RaggedPriceTable.from_points([_rt_point(ctx=8)])
    replay = _rt.replay_credit_serving([job], table, policy="realized_credit_kkt", duration_ms=5.)
    assert replay.total_produced == 0 and replay.deadline_misses == 1


@pytest.mark.parametrize("prefix", [0, 2, 7])
def test_runtime_private_price_covers_undersized_shared_point(prefix):
    jobs = tuple(_rt_client(str(i), shared_prefix_len=p, gen_target=1)
                 for i, p in enumerate((2, prefix)))
    private = _rt_point(batch=2)
    table = _rt.RaggedPriceTable.from_points([private, _rt_point(batch=2, shared_prefix=True, ctx=8)])
    selected, _, point = _rt.select_ragged_spec_plan(jobs, table)
    assert selected == jobs and point == private
    replay = _rt.replay_credit_serving(jobs, table, policy="realized_credit_kkt", duration_ms=4.)
    assert replay.total_delivered == 2


@pytest.mark.parametrize("parameter", ["jitter_ms", "switch_ms"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_runtime_admission_rejects_nonfinite_reserves(parameter, invalid):
    with pytest.raises(ValueError):
        _rt.admit_microburst_cohort([_rt_client()], lambda _: 10., now_ms=0., **{parameter: invalid})


@pytest.mark.parametrize("field", ["row_budget", "max_nodes_by_stream", "max_path_by_stream"])
@pytest.mark.parametrize("invalid", [True, 1.0])
def test_runtime_warm_allocator_still_validates_integer_inputs(field, invalid):
    curves = [_rt.SpecCurve(.95)]
    args = dict(row_budget=1, max_nodes_by_stream=(1,), max_path_by_stream=(1,))
    _rt.allocate_ragged_trees(curves, **args)
    args[field] = invalid if field == "row_budget" else (invalid,)
    with pytest.raises(ValueError):
        _rt.allocate_ragged_trees(curves, **args)


def test_runtime_one_extra_row_skips_redundant_allocations():
    b = 32
    curves = tuple(_rt.SpecCurve(.9, draft_ms_per_token=1 + i / 1024) for i in range(b))
    before = _rt_credit._allocate.cache_info().misses
    plans = _rt_credit._options(curves, (8,) * b, b + 1, True, False)
    assert sorted(p.m_eff for p in plans) == [b, b + 1]
    assert _rt_credit._allocate.cache_info().misses - before <= 2
    assert max(p.expected_tokens for p in plans) == pytest.approx(b + .9)


@pytest.mark.parametrize("wall", [1., 1000.])
def test_runtime_one_extra_row_compares_heterogeneous_rates_once(wall):
    b = 32
    curves = tuple(_rt.SpecCurve(i / b, draft_ms_per_token=(i / b) ** 2) for i in range(b))
    jobs = tuple(_rt_client(str(i), spec_curve=c) for i, c in enumerate(curves))
    table = _rt.RaggedPriceTable.from_points([_rt_point(batch=b, rows=b + 1, wall=wall)])
    # Each wall time must exercise a cold planner independently.
    _rt_credit._options.cache_clear()
    _rt_credit._allocate.cache_clear()
    before = _rt_credit._allocate.cache_info().misses
    _, plan, _ = _rt.select_ragged_spec_plan(jobs, table, row_budgets=(b + 1,))
    rates = [(b + c.alpha) / (wall + c.draft_ms_per_token) for c in curves]
    assert plan.expected_tokens / (wall + plan.draft_ms) == pytest.approx(max(rates))
    assert _rt_credit._allocate.cache_info().misses - before <= 2


def _rt_fabric(units=2, port=100, handoff=0):
    gpu = _rt_chip.EngineProfile("gpu", _rt_chip.EngineClass.SIMT_GPU, units, port, 1, 1)
    fabric = _rt_chip.WholeChipFabric(100, (gpu,), handoff_spatial_us=handoff)
    return _rt_chip.attach_aux_engines(fabric, cpu_bw_gbs=100, cpu_units=1,
                                       accel_bw_gbs=100, accel_units=1)


@pytest.mark.parametrize("port,second", [(200, "gpu"), (20, "cpu")])
def test_runtime_service_respects_chip_and_port_bandwidth(port, second):
    fabric = _rt_fabric(port=port)
    a = _rt_chip.WorkloadDemand("primary", "gpu", 10, 80)
    b = _rt_chip.WorkloadDemand("other", second, 10, 80 if second == "gpu" else 1)
    rates = _rt_chip.predict_joint_rates(fabric, a, b)
    assert rates.x * a.dram_gbs + rates.y * b.dram_gbs <= fabric.chip_bw_gbs
    assert rates.x * a.dram_gbs <= port


def test_runtime_single_unit_exclusive_in_every_admission_order():
    fabric = _rt_fabric(units=1)
    primary = _rt_chip.WorkloadDemand("primary", "gpu", 10, 0)
    cpu = _rt_chip.WorkloadDemand("cpu", "cpu", 1, 0)
    other = _rt_chip.WorkloadDemand("other", "gpu", .1, 0)
    for order in ((cpu, other), (other, cpu)):
        assert _rt_chip.admit_bg_engines(fabric, primary, order).bg_admitted == ("cpu",)


def test_runtime_rechecks_earlier_complete_chunk_profit():
    primary = _rt_chip.WorkloadDemand("primary", "gpu", 10, 40)
    cpu = _rt_chip.WorkloadDemand("cpu", "cpu", 1.1, 20, chunk_ms=.6)
    accel = _rt_chip.WorkloadDemand("accel", "accel", 1.2, 40)
    decision = _rt_chip.admit_bg_engines(_rt_fabric(handoff=600), primary, (cpu, accel))
    assert decision.bg_admitted == ("cpu",)


# TPU ownership, training, launch admission and offline counter evidence.
@pytest.fixture
def tpu_training():
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas import train_emit
    return jax, jax.numpy, train_emit


@pytest.mark.parametrize("proxy", [False, True])
def test_tpu_wipe_mapping_wrappers(proxy):
    from collections import UserDict
    from types import MappingProxyType
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper

    host, device = np.array([42]), jnp.ones(1)
    data = {"cache": (host, device)}
    with TpuEpisodeWiper() as wiper:
        wiper.own(MappingProxyType(data) if proxy else UserDict(data))
        data.clear()
    assert not host.any() and device.is_deleted() and not wiper.quarantined


def test_tpu_deltanet_chunk_future_nan(tpu_training):
    _, j, tr = tpu_training
    q = j.ones((1, 2, 1, 1))
    v = q.at[:, 1].set(j.nan)
    for size in (1, 2):
        y, _ = tr.gated_deltanet_vjp(
            j.zeros((1, 1, 1, 1)), q, q, v, j.zeros_like(q[..., 0]), q[..., 0], chunk_c=size)
        np.testing.assert_allclose(y[0, 0], 1., atol=1e-5)
        assert np.isnan(y[0, 1]).all()


@pytest.mark.parametrize("label", [2**32, 2**32-100])
def test_tpu_ce_rejects_aliased_host_int64(tpu_training, label):
    _, j, tr = tpu_training
    loss = tr.tiled_linear_ce_vjp(
        j.ones((1, 1)), j.array([[0.], [1.]]), np.array([label], np.int64))
    assert np.isnan(loss)


@pytest.mark.parametrize("explicit", [False, True])
def test_tpu_bigram_history_full_token_range(tpu_training, explicit):
    _, j, tr = tpu_training
    u, target = j.ones((1, 4, 8)), j.ones((1, 4, 2))
    tokens = j.array([[2, 32768, 32768, 32768]])
    pairs = j.stack((tokens, j.array([[-1, 2, 32768, 32768]])), axis=-1)

    def loss(history):
        return tr._prediction_loss(u, 0*u, target, tokens, labels=j.arange(4)[None],
                                   fjepa={"history": history})

    np.testing.assert_allclose(loss(pairs if explicit else None), loss(j.array([[0, 1, 2, 2]])),
                               atol=1e-5)


def test_tpu_dense_launch_respects_verified_tile(tpu_training):
    jax, j, _ = tpu_training
    from selkie.backends.tpu_pallas.emit import emit
    from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr
    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.models import sparse_decoder
    from selkie.target import TPU_HARDWARE_PROFILES

    profile = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
    plan = lower_tpu_execution_plan(sparse_decoder(max_batch=2), profile)
    launch = next(l for l in plan.launches if l.family == "w8a8_dense")
    shape = jax.ShapeDtypeStruct
    report = audit_mosaic_jaxpr(emit(launch), shape((16, 2304), j.int8),
                                shape((8600, 2304), j.int8), shape((16,), j.float32),
                                shape((8600,), j.float32))
    assert report["vmem_bytes"] <= launch.vmem_bytes
    assert (launch.schedule.tile_m, launch.schedule.tile_k) in report["block_shapes"]


def test_tpu_unfused_down_projection_budget(tpu_training):
    jax, j, _ = tpu_training
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu

    gu = jax.ShapeDtypeStruct((1, 131072, 128), j.bfloat16)
    down = jax.ShapeDtypeStruct((1, 128, 65536), j.bfloat16)
    with pytest.raises(ValueError, match="VMEM"):
        pack_moe_weights_tpu(gu, down, codec="bf16", arch="v5e")


def test_tpu_transposed_arithmetic_mask_rejected(tpu_training):
    jax, j, _ = tpu_training
    from jax.experimental import pallas as pl
    from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr

    def kernel(x, y, out):
        out[...] = (x[...] > 0).astype(j.float32).T * y[...]

    shape = jax.ShapeDtypeStruct((128, 128), j.float32)
    with pytest.raises(ValueError, match="unguarded"):
        audit_mosaic_jaxpr(pl.pallas_call(kernel, out_shape=shape), shape, shape)


def test_tpu_host_row_bounds(tpu_training):
    _, j, _ = tpu_training
    from selkie.backends.tpu_pallas.host_ple import HostPleTable

    with HostPleTable(np.zeros((1, 128), j.bfloat16), shard_rows=1) as table:
        for index in (-1, 1):
            with pytest.raises(ValueError, match="outside"):
                table.gather_rows(np.full(16, index))


def test_tpu_offline_export_uses_profile_vmem(tpu_training):
    jax, j, _ = tpu_training
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu
    from selkie.backends.tpu_pallas.runtime import TpuBackendRunner
    from selkie.target import TPU_HARDWARE_PROFILES, replace_profile_consistent

    profile = replace_profile_consistent(TPU_HARDWARE_PROFILES["tpu_v6e_1"], shared_bytes=32 << 20)
    shape = jax.ShapeDtypeStruct
    w = pack_moe_weights_tpu(shape((1, 2048, 2048), j.bfloat16), codec="bf16",
                             arch="v6e", tile_n=2048, tile_k=2048)
    module = TpuBackendRunner(profile, interpret=True).compile_and_verify(
        "ragged_gmm_moe", shape((1, 2048), j.bfloat16), w, shape((1, 1), j.int32),
        shape((1, 1), j.bfloat16))
    assert "@tpu_custom_call" in module


def test_tpu_optimizer_rejects_step_wrap(tpu_training):
    _, j, tr = tpu_training
    from selkie.autodiff import OptimizerSpec

    w = {"a": j.ones((2, 2))}
    updated, state, info = tr.hybrid_optimizer_step_jax(
        w, w, {"step": j.int16(32767)}, OptimizerSpec())
    assert not info["finite"] and int(state["step"]) == 32767
    np.testing.assert_allclose(updated["a"], w["a"], atol=1e-5)


def test_tpu_xprof_explicit_false_flush():
    from selkie.backends.tpu_pallas.counter_capture import parse_xprof_trace

    row, = parse_xprof_trace({"name": "k", "duration_us": 100, "per_iter_flush": "false",
                              "capture_mode": "cold_flushed_micro"})
    assert not row.per_iter_flush


def test_tpu_xprof_container_metadata_and_identity():
    from selkie.backends.tpu_pallas.counter_capture import parse_xprof_trace

    row, = parse_xprof_trace({
        "capture_mode": "hot_isolated_invalid", "perturbation_pct": 12,
        "ops": [{"name": "k", "duration_us": 100, "op_ids": ["proj"],
                 "capture_mode": "in_situ_whole_graph", "perturbation_pct": 1}]})
    assert row.capture_mode == "hot_isolated_invalid" and row.perturbation_pct == 12
    assert row.op_ids == ("proj",)


def test_zero_target_offer_with_rounded_away_residual():
    import selkie.speculate as sp

    law = sp.OfferLaw(np.arange(2), np.array([2.**-54, 1.]))
    tree = sp.CandidateTree((1, 0), (-1, 0), {(): [law]}, 2, "R3", 1.)
    cfg = sp.SamplingConfig(sp.DecodeMode.REJECTION, temperature=1., top_p=.5)
    decision = sp.verify_tree_exact(tree, np.tile([0., 1.], (2, 1)), cfg, 0,
                                    np.random.default_rng(0), max_tokens=1)
    assert decision.emitted == (1,)
    masses, miss, _, _, residual = sp.offer_masses_q([0], [0., 1.], [law])
    assert masses == [0.] and miss == 1.
    np.testing.assert_allclose(residual, [0., 1.])


def test_nucleus_extreme_finite_temperature():
    from selkie.speculate import target_nucleus

    with np.errstate(over="raise"):
        actual = target_nucleus([1e308, -1e308], 1e308, 1.)
    np.testing.assert_allclose(actual, target_nucleus([1., -1.], 1., 1.), atol=1e-12)


@pytest.mark.parametrize("mode", ["GREEDY", "COUPLED", "REJECTION"])
def test_sparse_verify_widths_can_always_decode(mode):
    from dataclasses import replace

    import selkie.speculate as sp
    from selkie.tests.test_speculate import _SessionDraft, _SessionTarget

    target = _SessionTarget()
    target.capabilities = replace(target.capabilities, verify_widths=(1, 4, 12))
    costs = sp.RoundCostModel({1: 10, 4: 11, 12: 12}, {12: 1})
    session = sp.TieredSpeculator(target, _SessionDraft(), costs=costs)
    with session.start_episode([1, 2, 3, 1, 2], sp.SamplingConfig(sp.DecodeMode[mode])):
        assert session.generate(1) == (3,)


def test_anchor_cache_tracks_changed_projection_in_reused_row():
    from selkie.speculate import Tier0Speculator
    from selkie.tests.test_speculate import BYTES

    index = Tier0Speculator(BYTES)
    x = np.eye(64, dtype=np.float32)
    index.register_page(range(64), x)
    row = x[1].copy()
    assert index.candidates(100, row)[0].tail == (2, 3, 4)
    row[:] = x[7]
    assert index.candidates(100, row)[0].tail == (8, 9, 10)
    index.wipe()


def test_tiny_mixed_expert_shards_are_packable():
    from selkie.models import sparse_decoder
    from selkie.pack import _pack

    model = stencil_block(mixed=True, max_batch=2)
    experts = [w for pack in model.weight_packs for w in pack.weights if w.codec == "nvfp4"]
    assert experts
    for w in experts:
        codes = np.zeros((*w.shape[:-1], w.shape[-1] // 8), np.uint32)
        scales = np.ones((*w.shape[:-1], w.shape[-1] // 16), np.uint8)
        _pack(w, (codes, scales))


@pytest.mark.parametrize("budget", [8, 12])
def test_sparse_launch_selects_only_budgeted_blocks_and_tail(budget):
    jnp = pytest.importorskip("jax.numpy")
    from selkie.backends.tpu_pallas.emit import emit
    from selkie.lower.tpu_plan import lower_tpu_execution_plan
    from selkie.models import qwen4_mtp
    from selkie.numpy_ref import ref_sparse_indexer_indices
    from selkie.target import TPU_HARDWARE_PROFILES

    model = qwen4_mtp(max_len=16, budget=budget)
    plan = lower_tpu_execution_plan(model, TPU_HARDWARE_PROFILES["tpu_v6e_1"])
    launch = next(x for x in plan.launches if x.family == "sparse_indexer_attn")
    lengths = np.array([[4, 11, 15, 16]], np.int32)
    keys = jnp.zeros((1, 16, 1, 256))
    values = jnp.broadcast_to(jnp.arange(16, dtype=jnp.float32)[None, :, None, None], keys.shape)
    query = jnp.ones((1, 4, 4, 128))
    index = jnp.broadcast_to(jnp.arange(4, dtype=jnp.float32)[None, :, None], (1, 4, 128))
    output, ids = emit(launch, interpret=True)(
        jnp.zeros((1, 4, 8, 512)), keys, values, query, index, lengths)
    for row, length in enumerate(lengths[0]):
        _, expected = ref_sparse_indexer_indices(np.arange(length // 4), length, budget=budget)
        active = np.asarray(ids[0, row])
        np.testing.assert_array_equal(active[active >= 0], expected)
        np.testing.assert_allclose(output[0, row], .5 * expected.mean(), atol=1e-5)
    with pytest.raises(ValueError, match="budget"):
        emit(launch, budget=budget + 4)


# CUDA graph ownership, emitted kernels and offline counter capture.
@pytest.fixture(scope="module")
def cuda_model_r2():
    from selkie.models import llama3_8b

    return llama3_8b(layers=1, max_verify_m=4, max_len=64)


@pytest.fixture(scope="module")
def cuda_graph_r2(cuda_model_r2):
    from selkie.backends.cuda_cute import build_cuda_graph_plan
    from selkie.lower.plan import lower

    return build_cuda_graph_plan(lower(cuda_model_r2), arch="sm90")


@pytest.mark.parametrize("supplied", [True, False])
def test_cuda_cleanup_keeps_original_views(cuda_graph_r2, supplied):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver

    key = cuda_graph_r2.rcb_slot
    original = np.full(256, 69, np.uint8)
    with CudaGraphSession(cuda_graph_r2, driver=MockCudaGraphDriver(),
                          episode_buffers={key: original} if supplied else {}) as session:
        session.write_canary()
        removed = session.episode_buffers.pop(key)
        session.episode_buffers[key] = np.zeros_like(removed)
    assert session.wipe_receipt.passed
    assert not removed.any()
    if supplied:
        assert not original.any()


def test_cuda_lease_outlives_driver_and_public_mappings(cuda_graph_r2):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver

    class RetainingDriver(MockCudaGraphDriver):
        def create(self, plan, buffers):
            self.created = buffers
            super().create(plan, buffers)

    key = cuda_graph_r2.rcb_slot
    driver = RetainingDriver()
    with CudaGraphSession(cuda_graph_r2, driver=driver) as session:
        session.write_canary()
        removed = session.episode_buffers.pop(key)
        driver.created.pop(key)
        driver.buffers.pop(key)
    assert session.wipe_receipt.passed and not removed.any()


def test_cuda_flash_merge_owns_fp32_output(cuda_model_r2):
    from selkie.backends.cuda_cute import build_cuda_graph_plan
    from selkie.lower.dsl import DeploymentOverlay, lower_overlay_to_target

    report = lower_overlay_to_target(cuda_model_r2, DeploymentOverlay(), "h100_sm90", ctx=16)
    graph = build_cuda_graph_plan(report, arch="sm90")
    sizes = {name: size for name, _, size in graph.wipe_spans}
    assert sizes["l0.attn"] >= report.cuda_launches["l0.attn"][-1].grid[0] * 128 * 4


@pytest.mark.parametrize("remove_all", [True, False])
def test_cuda_graph_cannot_drop_dependencies(cuda_graph_r2, remove_all):
    from dataclasses import replace

    edges = cuda_graph_r2.edges
    assert len(edges) > 1
    with pytest.raises(ValueError):
        replace(cuda_graph_r2, edges=() if remove_all else edges[:-1])


@pytest.mark.parametrize("overrides", [
    dict(max_ctx=65), dict(kv_span=65), dict(row_pos=[64]),
    dict(active_m=2, row_pos=[2, 64]), dict(flash_splits=0), dict(flash_splits=33),
])
def test_cuda_round_rejected_before_update(cuda_graph_r2, overrides):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, pack_round_control_block

    controls = dict(bucket_m=4, max_ctx=64, kv_span=16, row_pos=[15]) | overrides
    with CudaGraphSession(cuda_graph_r2, driver=MockCudaGraphDriver()) as session:
        with pytest.raises(ValueError):
            session.launch_round(pack_round_control_block(**controls), staging_offset=256)
        assert session.round_index == session.driver.exec_updates == 0


@pytest.mark.parametrize("value", [1e10, 1e-30])
def test_cuda_q4_rejects_unrepresentable_scales(value):
    from selkie.backends.cuda_cute import repack_weights_cuda

    with pytest.raises(ValueError):
        repack_weights_cuda((np.ones((64, 8), np.uint32),
                             np.full((64, 1), value, np.float32)), "q4_g64")


def test_cuda_q4_metadata_matches_half_pointer():
    from selkie.backends.cuda_cute import repack_weights_cuda

    packed = repack_weights_cuda((np.full((1, 64, 8), 0x11111111, np.uint32),
                                  np.ones((1, 64, 1), np.float32),
                                  np.full((1, 64, 1), .5, np.float32)), "q4_g64")
    for field, value in (("scales", 1.), ("biases", .5)):
        assert packed[field].dtype == np.float16
        assert packed[field].flat[0] == pytest.approx(value)


@pytest.mark.parametrize("dtype", [np.float16, np.float64])
def test_cuda_nvfp4_expert_gains_match_float_pointer(dtype):
    from selkie.backends.cuda_cute import repack_weights_cuda

    packed = repack_weights_cuda((np.zeros((2, 32, 2), np.uint32),
                                  np.full((2, 32, 1), 56, np.uint8),
                                  np.array([1., 2.], dtype=dtype)), "nvfp4")
    assert packed["global_scale"].dtype == np.float32
    np.testing.assert_allclose(packed["global_scale"], [1., 2.], rtol=1e-5)


def test_cuda_delta_journal_second_root_leaves_state_unchanged(tmp_path):
    """Run one lane of the emitted device helpers. Zero inputs make all warp sums zero."""
    import shutil
    import subprocess
    from selkie.backends.cuda_cute.ops_cuh import _DELTA

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("host C++ compiler unavailable")
    harness = """
#include <cmath>
#include <cstdint>
#define __device__
#define __forceinline__ inline
#define fmax_nan fmaxf
float rsqrtf(float x) { return 1 / sqrtf(x); }
float selkie_warp_sum(float x) { return x; }
float selkie_sigmoid(float x) { return 1 / (1 + expf(-x)); }
struct RoundControlBlock { unsigned bucket_m, active_m; int anc[8]; };
""" + _DELTA + """
int main() {
    float s[64] = {1}, zero[128] = {}, keys[128], y[2], u[2], g[2], out[64];
    for (int parent : {0, -1}) {
        RoundControlBlock ctrl = {2, 2, {-1, parent}};
        gated_deltanet_verify_journal_device<64>(s,zero,zero,zero,zero,zero,zero,zero,
            y,keys,u,g,ctrl,1,1,1,0,0);
        int path[] = {0, 1};
        bool invalid = parent == -1;
        gated_deltanet_commit_journal_device<64>(s,keys,u,g,path+invalid,2-invalid,
            ctrl,out,1,1,1,0,0);
        if (!(fabsf(out[0] - (invalid ? 1.f : .25f)) < 1e-5f)) return 1;
        if (invalid && fabsf(g[1]) > 1e-5f) return 2;
    }
}
"""
    exe = tmp_path / "journal"
    subprocess.run([compiler, "-std=c++17", "-include", "initializer_list", "-x", "c++",
                    "-", "-o", str(exe)], input=harness, text=True, check=True)
    subprocess.run([str(exe)], check=True)


def test_cuda_moe_wide_gate_up_stride():
    from selkie.backends.cuda_cute import emit_grouped_moe_kernel, kernel_launch_geometry
    from selkie.lower.plan import verify_cuda_geometry

    width = 2**30 + 1
    verify_cuda_geometry(*kernel_launch_geometry("grouped_moe_gate_up", (2, width)))
    source = emit_grouped_moe_kernel("sm90", 2, 1, 1, width, codec="bf16")
    # Both the doubled expert stride and the up-projection offset must be
    # wide before arithmetic and remain wide at the weight helper boundary.
    assert "size_t N, int K, size_t offset" in source
    assert "size_t rows = down ? N : 2*N" in source
    assert "moe_weight(MoeWeights w, int e, size_t n, int k, size_t N" in source


def test_cuda_training_rejects_stale_remat(cuda_model_r2):
    from selkie.autodiff import build_training_graph
    from selkie.backends.cuda_cute.train_emit import emit_cuda_training_plan
    from selkie.lower.checkpointing import solve_remat

    small, large = (build_training_graph(cuda_model_r2, seq_len=n) for n in (8, 64))
    plan = solve_remat(small, "h100_sm90", policy="per_layer")
    assert emit_cuda_training_plan(small, plan).remat_ops
    with pytest.raises(ValueError):
        emit_cuda_training_plan(large, plan)


def test_cuda_probe_pre_123_lacks_graph_pdl():
    from selkie import resolve_profile
    from selkie.backends.cuda_cute.nvcc_probe import _profile_from_cuda_measurements
    from selkie.tests.test_cuda_cute import _cuda_probe_rows

    profile = resolve_profile("h100_sm90")
    limits = profile.max_threads, profile.shared_bytes, profile.max_vgprs
    result = _profile_from_cuda_measurements(profile.key, limits, profile.ram_bytes,
                                             _cuda_probe_rows(profile, (12, 2)),
                                             arch="sm90", toolkit_version=(12, 2))
    assert not result.has_pdl


@pytest.mark.parametrize("direction", ["ld", "st"])
def test_cuda_partial_direction_is_missing(direction):
    from selkie.backends.cuda_cute.counter_capture import parse_ncu_json

    record, = parse_ncu_json({
        "name": "k", "gpu_us": 90,
        f"l1tex__t_bytes_pipe_lsu_mem_local_op_{direction}.sum.per_second": "1 GB/s",
        f"l1tex__data_pipe_lsu_wavefronts_mem_shared_op_{direction}.sum": 3,
    })
    assert record.combined_spill_gbs is record.scratchpad_bw_gbs is None


@pytest.mark.parametrize("flag,measured", [("False", 1), ("false", 104857600), ("true", 100)])
def test_cuda_csv_respects_explicit_flush_evidence(flag, measured):
    from selkie import resolve_profile
    from selkie.backends.cuda_cute.counter_capture import parse_ncu_csv
    from selkie.counters import validate_counter_record

    profile = resolve_profile("h100_sm90")
    record, = parse_ncu_csv("Kernel Name,gpu_us,per_iter_flush,flush_bytes\n"
                            f"k,100,{flag},{measured}\n", hw_or_profile=profile)
    assert record.per_iter_flush is (flag == "true")
    assert record.flush_bytes == measured
    with pytest.raises(ValueError):
        validate_counter_record(record, profile)


@pytest.mark.parametrize("container", ["kernels", "activities"])
def test_cuda_capture_wrapper_preserves_invalid_evidence(container):
    from selkie.backends.cuda_cute.counter_capture import parse_cupti_records, parse_ncu_json

    parse = parse_ncu_json if container == "kernels" else parse_cupti_records
    record, = parse({"capture_mode": "hot_isolated_invalid", "perturbation_pct": 12,
                     container: [{"name": "k", "duration_us": 100}]})
    assert record.capture_mode == "hot_isolated_invalid"
    assert record.perturbation_pct == 12


def test_cuda_counter_conflicting_provenance_rejected():
    from selkie.backends.cuda_cute.counter_capture import parse_ncu_json

    with pytest.raises(ValueError):
        parse_ncu_json({"capture_mode": "cold_flushed_micro", "kernels": [
            {"name": "k", "gpu_us": 100, "capture_mode": "in_situ_whole_graph"}]})


def test_cuda_launch_id_survives_vertical_grouping():
    from selkie.backends.cuda_cute.counter_capture import parse_ncu_csv, parse_cupti_records

    first, second = parse_ncu_csv("ID,Kernel Name,Metric Name,Metric Value\n"
                                  "1,k,gpu_us,10\n2,k,gpu_us,11\n")
    assert first.op_ids and second.op_ids and first.op_ids != second.op_ids
    row, = parse_cupti_records([dict(name="k", gpu_us=10, op_ids=["proj", "merge"])])
    assert row.op_ids == ("proj", "merge")


@pytest.mark.parametrize("payload", [[None], {"name": "k", "gpu_us": 1, "counters": []},
                                     {"kernels": None}, {"name": "k", "gpu_us": 1, "metrics": [None]}])
def test_cuda_malformed_capture_is_value_error(payload):
    from selkie.backends.cuda_cute.counter_capture import parse_ncu_json

    with pytest.raises(ValueError):
        parse_ncu_json(payload)
