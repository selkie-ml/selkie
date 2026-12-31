"""Convergence regressions for plan validation, numerical isolation, and scheduling."""
from dataclasses import replace

import numpy as np
import pytest


@pytest.fixture(scope="module")
def runtime_surface():
    from selkie.models import llama3_8b
    from selkie.runtime import CostSurface

    return CostSurface.from_models("m5_ultra_80c", {"llama3_8b": llama3_8b(codec="q4_g64")},
                                   runtime="m4_direct")


@pytest.mark.parametrize("change_before_commit", [True, False])
def test_runtime_completion_reprices_live_bus(runtime_surface, change_before_commit):
    import selkie.runtime as rt
    from selkie.tests.test_dynamic_scheduler import _job

    engine = rt.EngineBudget("other", "cpu_matrix", 2000, 1)
    bus = rt.SharedMemoryBus(True, 1000, 1000, engines=(engine,))
    queue = rt.DynamicHeterogeneousScheduler(runtime_surface, bus)
    for i in range(33):
        sla = rt.SLAConfig("interactive", ttft_cap_ms=10 if i < 16 else 39)
        job = replace(_job(i, sla=sla, alpha=.95), gen_target=1 if i < 16 else 8)
        queue.on_job_arrival(job, 0)
    first = queue.select_next_step(0)
    if change_before_commit:
        engine.active_gbs = 1200
    receipt = rt.StepReceipt(10., dict.fromkeys(first.decode_job_ids, 1), {},
                             dispatch_id=first.dispatch_id)
    queue.commit_step(first, receipt, 10)
    engine.active_gbs = 1200
    step = queue.select_next_step(10)
    stretch = bus.live_gpu_stretch(step.predicted_dram_gbs)
    assert 10 + step.predicted_step_ms + step.predicted_gpu_ms * (stretch - 1) <= 39
    assert max(step.stream_verify_m) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_runtime_port_cap_survives_solo_tail(reverse):
    from selkie.runtime import whole_chip_conc as chip
    from selkie.tests.test_hardening_r2_tpu_cuda_rt import _rt_fabric

    fabric = _rt_fabric(port=20)
    primary = chip.WorkloadDemand("a", "gpu", 10, 80, is_primary_sla=True)
    other = chip.WorkloadDemand("b", "cpu", 1, 0)
    pair = (other, primary) if reverse else (primary, other)
    decision = chip.decide_whole_chip_schedule(fabric, *pair)
    finish, makespan = chip._completion(fabric, (primary, other))
    assert finish > primary.solo_ms * primary.max_stretch
    assert decision.rates.union_ms == pytest.approx(makespan)
    assert decision.mode == "time_slice"
    assert decision.predicted_serial_ms == pytest.approx(41.8 + 1 + .025)


@pytest.mark.parametrize("paced,vary_deadline", [(False, False), (True, False), (True, True)])
def test_runtime_completion_work_scales_with_drained_cohorts(runtime_surface, paced, vary_deadline):
    import selkie.runtime as rt
    from selkie.tests.test_dynamic_scheduler import _job
    from selkie.tests.test_hardening_r2_tpu_cuda_rt import _rt_tick

    class Counter(rt.DynamicHeterogeneousScheduler):
        prepared = indexed = 0

        def _prepare(self, *args):
            self.prepared += 1
            return super()._prepare(*args)

        def _index_candidates(self, candidates):
            self.indexed += len(candidates)
            return super()._index_candidates(candidates)

    def drain(count):
        queue = Counter(runtime_surface)
        sla = rt.SLAConfig("interactive", target_tok_s=10) if paced else rt.SLAConfig()
        for i in range(count):
            if vary_deadline:
                sla = replace(sla, ttft_cap_ms=30 + i)
            queue.on_job_arrival(replace(_job(i, sla=sla), gen_target=1), 0)
        now = 0.
        for _ in range(count // 16):
            now = _rt_tick(queue, now)
        assert not queue.jobs
        return queue.prepared, queue.indexed

    small, large = drain(64), drain(512)
    assert large[0] <= 16 * small[0]
    assert large[1] <= 16 * small[1]


def test_algebra_committed_write_checks_transitive_prefix():
    from selkie.algebra.fidelity import StochasticNode
    from selkie.tests.test_hardening_r2_algebra import STATE, _verify

    mix = StochasticNode("mix", row_coupling_axes=frozenset({1}))
    relay = StochasticNode("relay", ("mix",))
    write = StochasticNode("commit", ("relay",), ancestor_mask=frozenset({0}), state_writes=(STATE,))
    assert _verify(replace(mix, ancestor_mask=frozenset({1})), relay, write).ok
    assert "prefix_invariant_violation" in _verify(mix, relay, write).codes


@pytest.mark.parametrize("mode", ["rejection", "coupled", "greedy"])
def test_algebra_pairwise_draft_prefix_matches_dag(mode):
    from selkie.algebra import fidelity as f

    rng = f.RngDomain("shared", "gumbel_field") if mode == "coupled" else f.RngDomain("none", "none")
    draft = f.StochasticNode("draft", is_draft_only=True, rng_domain=rng, has_rollback=True,
                             rollback_kind="shadow_copy", row_coupling_axes=frozenset({1}))
    target = f.StochasticNode("target", ("draft",), rng_domain=rng, verify_mode=mode)
    assert f.StochasticTransitionDAG((draft, target)).aggregate_fidelity().kind == "BOTTOM"
    assert f.effective_verify_fidelity(draft, target, mode).kind == "BOTTOM"


def test_algebra_simultaneous_weight_completion_after_elapsed_compute():
    from selkie.algebra import fidelity as f, timeline as tl, resource_fabric as rf
    from selkie.tests.test_hardening_algebra import _timeline_fabric, _visit
    from selkie.tests.test_hardening_r2_algebra import CACHE

    size = 114688
    duration = size / 100000
    fabric = _timeline_fabric(replace(CACHE, full_hit_bytes=2**20, partial_hit_tail_bytes=2**20))
    fabric = replace(fabric, engines=(replace(fabric.engines[0], peak_read_gbs=100),))
    prefix = _visit("prefix", engine_id="gpu", solo_compute_us=64)
    load = _visit("load", engine_id="gpu", dram_bytes=size,
                  weight_slices=(f.SlotSlice(1, "weight_ro", 0, size),))
    compute = _visit("compute", engine_id="gpu", lane_id="other", solo_compute_us=duration)
    reader = replace(load, op_id="reader", lane_id="third")
    edges = tuple(tl.SyncEdge(src, dst, rf.Scope.DEVICE) for src, dst in (
        ("prefix", "load"), ("prefix", "compute"), ("compute", "reader")))
    report = tl.evaluate_timeline(tl.TimelineGraph((prefix, load, compute, reader), edges), fabric)
    assert report.reused_weight_bytes == size
    assert report.makespan_us == pytest.approx(64 + duration)


def test_algebra_atomic_writes_avoid_quadratic_overlap_checks():
    from selkie.algebra import timeline as tl, verify as v
    from selkie.tests.test_compile_scaling import LIMIT, _count
    from selkie.tests.test_hardening_algebra import _verification_fabric, _visit
    from selkie.tests.test_hardening_r2_algebra import STATE

    fabric = _verification_fabric()

    def events(count):
        nodes = tuple(_visit(str(i), lane_id=str(i), is_concurrent_epoch=True,
                             write_slices=(replace(STATE, offset=i*8),), is_atomic=True) for i in range(count))
        graph = tl.TimelineGraph(nodes)
        steps, errors = _count(lambda: v.check_timeline_coherence(graph, fabric))
        assert not errors
        mixed = tl.TimelineGraph((replace(nodes[0], is_atomic=False,
                                          write_slices=(replace(STATE, nbytes=count*8),)), *nodes[1:]))
        assert len(v.check_timeline_coherence(mixed, fabric)) == count - 1
        return steps

    small, large = events(32), events(256)
    assert large / small <= LIMIT, (small, large)


def test_algebra_subnormal_retention_keeps_positive_share_within_caps():
    from fractions import Fraction
    from selkie.algebra.resource_fabric import SharedBus

    bus = SharedBus("bus", 0.5)
    _, rates = bus.water_fill((10.0, 10.0), retentions=(1.0, 5e-324))
    assert all(rate > 0 for rate in rates)
    assert sum(map(Fraction, rates)) <= bus.cap_gbs

    # At zero marginal bandwidth, both tiny demands must share one unit.
    limited = replace(bus, marginal_conc_kappa=0.0)
    _, rates = limited.water_fill((10.0, 5e-324, 5e-324))
    assert sum(map(Fraction, rates[1:])) <= 5e-324

    # Even when a tiny demand disappears in the rounded total, it still
    # competes for bandwidth with an engine at the capacity limit.
    _, rates = bus.water_fill((0.5, 5e-324), retentions=(1.0, 5e-324))
    assert all(rate > 0 for rate in rates)
    assert sum(map(Fraction, rates)) <= bus.cap_gbs


def test_algebra_underflowing_bandwidth_resumes_after_competitor_drains():
    from selkie.algebra import timeline as tl
    from selkie.tests.test_hardening_algebra import _timeline_fabric, _visit

    fabric = _timeline_fabric()
    gpu, other = fabric.engines
    fabric = replace(fabric, engines=(gpu, replace(other, retention=5e-324)),
                     bus=replace(fabric.bus, cap_gbs=0.5))
    nodes = tuple(_visit(name, engine_id=name, lane_id=name, dram_bytes=10000) for name in ("gpu", "other"))
    report = tl.evaluate_timeline(tl.TimelineGraph(nodes), fabric)
    assert report.makespan_us == pytest.approx(40)
    assert report.dram_bytes_total == 20000


def test_algebra_fractional_tax_preserves_integer_pin_order():
    from selkie.algebra.timeline import PinItem, solve_pin_packing

    items = (PinItem("low", 1, 2**53), PinItem("high", 2, 2**53 + 1))
    plan = solve_pin_packing(items, 2, victim_eviction_fn=lambda _: 0.5)
    assert plan.pinned_ids == ("high",)


@pytest.fixture(scope="module")
def compiled_graph():
    from selkie.backends.cuda_cute import build_cuda_graph_plan
    from selkie.lower.plan import lower
    from selkie.models import llama3_8b

    return build_cuda_graph_plan(lower(llama3_8b(layers=1, max_verify_m=4, max_len=64)), arch="sm90")


@pytest.mark.parametrize("change", [dict(flash_splits=32), dict(max_ctx=1024)])
def test_cuda_plan_rejects_geometry_change_even_with_matching_controls(compiled_graph, change):
    from selkie.backends.cuda_cute import CudaGraphSession, MockCudaGraphDriver, pack_round_control_block

    controls = dict(bucket_m=4, flash_splits=16, max_ctx=64) | change
    block = pack_round_control_block(**controls, kv_span=controls["max_ctx"])
    driver = MockCudaGraphDriver()
    with pytest.raises(ValueError):
        with CudaGraphSession(replace(compiled_graph, **change), driver=driver) as session:
            session.launch_round(block, staging_offset=256)
    assert driver.exec_updates == 0


def test_cuda_plan_rejects_shrunken_storage(compiled_graph):
    spans = compiled_graph.wipe_spans
    blit_targets = {node.dst_slot for node in compiled_graph.nodes}
    largest = max((span for span in spans if span[0] not in blit_targets), key=lambda span: span[-1])
    with pytest.raises(ValueError):
        replace(compiled_graph, wipe_spans=tuple(
            (slot, offset, 1 if slot == largest[0] else size) for slot, offset, size in spans))


def test_cuda_flash_grid_and_shape_must_match_original_allocation(compiled_graph):
    from selkie.lower.plan import kernel_launch_geometry

    nodes = list(compiled_graph.nodes)
    decode = next(node for node in nodes if node.kernel_name == "selkie_flash_decode")
    rows, heads, splits = decode.kernel_shape
    changed = (rows * 2, heads, splits)
    grid, threads, shared = kernel_launch_geometry(decode.kernel_name, changed)
    nodes[decode.node_id] = replace(decode, kernel_shape=changed, grid=grid, threads=threads,
                                    shared_bytes=shared)
    with pytest.raises(ValueError, match="geometry"):
        replace(compiled_graph, nodes=tuple(nodes))


@pytest.mark.parametrize("suffix,contents", [
    (".csv", "Kernel Name,gpu_us\nk,20\n"),
    (".json", '{"kernels":[{"name":"k","gpu_us":20}]}'),
])
def test_cuda_trace_requires_explicit_flush_evidence(tmp_path, suffix, contents):
    from selkie import load_counter_trace, resolve_profile
    from selkie.counters import detect_hot_cache_mirage

    path = tmp_path / ("capture" + suffix)
    path.write_text(contents, encoding="utf-8")
    profile = resolve_profile("h100_sm90")
    options = dict(hw_or_profile=profile, capture_mode="cold_flushed_micro")
    record, = load_counter_trace(path, cache_control_all="false", **options)
    assert record.capture_mode == "hot_isolated_invalid"
    assert record.flush_bytes == 0 and not record.per_iter_flush
    assert detect_hot_cache_mirage(record, profile).is_mirage
    with pytest.raises(ValueError):
        load_counter_trace(path, cache_control_all="unknown", **options)
    flushed, = load_counter_trace(path, cache_control_all="true", **options)
    assert flushed.per_iter_flush and flushed.flush_bytes > 0


@pytest.mark.parametrize("dtype,gain", [(np.float32, 1e-42), (np.float64, 5e-324)])
def test_cuda_gain_cannot_vanish_during_stripping(dtype, gain):
    from selkie.backends.cuda_cute import repack_weights_cuda

    def pack(value):
        return repack_weights_cuda({"metal_global_scale": np.array([value], dtype)}, "nvfp4")

    with pytest.raises(ValueError, match="range"):
        pack(gain)
    assert not pack(0)["global_scale"].any()
    assert pack(1e-38)["global_scale"][0] > 0


@pytest.mark.parametrize("metric,loop", [("reg_spill_gbs", False), ("stack_spill_gbs", True)])
def test_lower_spill_threshold_jitter_uses_hardware_floor(metric, loop):
    from selkie.tests.test_hardening_counters_conc_audit import _record
    from selkie.tests.test_hardening_r2_autodiff_lower import _spill_rewrite

    before = _record("other", has_loop_carried_accum=loop, **{metric: 38})
    after = replace(before, **{metric: 39})
    assert _spill_rewrite([before], [after]).accepted
    spike = replace(after, combined_spill_gbs=100)
    assert "new_pathologies" in _spill_rewrite([before], [spike]).rejection_reasons


@pytest.mark.parametrize("defect", ["undersized", "writable_decoy", "short_binding"])
def test_core_embedding_requires_full_bound_weight(defect):
    from selkie import dsl, lower_overlay_to_target, resolve_profile
    from selkie.contracts import VerificationError
    from selkie.lower import execution_plan as ep
    from selkie.models import shortlist_decoder
    from selkie.verifier import verify_execution_plan_static_isolation

    model = shortlist_decoder(tiny=True, max_verify_m=1, max_len=8)
    plan = lower_overlay_to_target(model, dsl.DeploymentOverlay(), resolve_profile("m5u"), ctx=8).execution_plan
    slots, epochs = list(plan.slots), list(plan.epochs)
    op = epochs[0].ops[0]
    binding = op.bindings[1]
    weight = slots[binding.slot_id]
    if defect == "undersized":
        slots[weight.slot_id] = replace(weight, nbytes=1)
    elif defect == "writable_decoy":
        slots.append(replace(weight, slot_id=len(slots)))
        slots[weight.slot_id] = replace(weight, name="temp", storage=ep.StorageClass.SCRATCH_TEMP,
                                        wipe_on_exit=True)
        clear = ep.FillNode("clear_weight", weight.slot_id, 0, weight.nbytes)
        epochs.append(ep.EpochStep(len(epochs), False, ep.BarrierKind.NONE, (), (clear,)))
    else:
        bindings = list(op.bindings)
        bindings[1] = replace(binding, nbytes=1)
        epochs[0] = replace(epochs[0], ops=(replace(op, bindings=tuple(bindings)), *epochs[0].ops[1:]))
    with pytest.raises(VerificationError):
        rebuilt = ep.build_execution_plan(1, slots, tuple(epochs), plan.kernels, rcb_slot=plan.rcb_slot,
                                          out_slot=plan.out_slot, physical=plan.physical)
        verify_execution_plan_static_isolation(rebuilt)


def test_core_split_projection_cannot_read_scratch_in_one_slice():
    from selkie import VerificationError, lower_overlay_to_target
    from selkie.lower import execution_plan as ep
    from selkie.tests.test_dsl_refinements import _fixture

    model, overlay = _fixture()
    plan = lower_overlay_to_target(model, overlay, "m5u", ctx=16).execution_plan
    epochs = list(plan.epochs)
    index = next(i for i, epoch in enumerate(epochs) if epoch.ops[0].op_id == "o_gate")
    op = epochs[index].ops[0]
    args = list(op.bindings)
    weight = plan.slots[args[2].slot_id]
    assert weight.name == "l0.packed"
    shadow = replace(weight, name="temp", slot_id=len(plan.slots),
                     storage=ep.StorageClass.SCRATCH_TEMP, wipe_on_exit=True)
    args[2] = replace(args[2], slot_id=shadow.slot_id)
    epochs[index] = replace(epochs[index], ops=(replace(op, bindings=tuple(args)),))
    with pytest.raises(VerificationError, match="weight"):
        ep.build_execution_plan(plan.bucket_m, (*plan.slots, shadow), epochs, plan.kernels,
                                rcb_slot=plan.rcb_slot, out_slot=plan.out_slot,
                                ltw_slab_slot=plan.ltw_slab_slot, physical=plan.physical)


def test_core_native_tied_weight_must_reach_both_consumers():
    from selkie import VerificationError, compile_model_metal4
    from selkie.lower import execution_plan as ep
    from selkie.tests.test_full_model_dsl_compile import _tiny_decoder

    model = _tiny_decoder("llama")
    packs = tuple(replace(p, weights=tuple(
        replace(w, tied_to="embed_tokens") if w.name == "lm_head" else w for w in p.weights
    )) for p in model.weight_packs)
    compiled = compile_model_metal4(replace(model, weight_packs=packs), buckets=(1,),
                                    pack_state_slabs=False, enabled_rules=())
    plan = compiled.execution_plan
    slot = plan.slots[compiled.slot_ids["embed_tokens"]]
    shadow = replace(slot, name="temp", slot_id=len(plan.slots), storage=ep.StorageClass.SCRATCH_TEMP,
                     wipe_on_exit=True)
    epochs = list(plan.epochs)
    index = next(i for i, epoch in enumerate(epochs) if hasattr(epoch.ops[0], "bindings"))
    op = epochs[index].ops[0]
    first, *rest = op.bindings
    assert first.slot_id == slot.slot_id
    swapped = replace(op, bindings=(replace(first, slot_id=shadow.slot_id), *rest))
    epochs[index] = replace(epochs[index], ops=(swapped, *epochs[index].ops[1:]))
    with pytest.raises(VerificationError, match="weight"):
        ep.build_execution_plan(plan.bucket_m, (*plan.slots, shadow), epochs, plan.kernels,
                                rcb_slot=plan.rcb_slot, out_slot=plan.out_slot,
                                ltw_slab_slot=plan.ltw_slab_slot, physical=plan.physical)


def test_core_rotated_rmsnorm_requires_complete_feature_blocks():
    from selkie.contracts import VerificationError
    from selkie.tests.test_hardening_r2_core import _row_model, _row_norm
    from selkie.verifier import verify_model_spec

    def model(width):
        norm = _row_norm("y", (1, 2, width))
        attrs = tuple(sorted(dict(norm.attrs, rot128=True).items()))
        return _row_model(replace(norm, attrs=attrs))

    verify_model_spec(model(128))
    with pytest.raises(VerificationError):
        verify_model_spec(model(64))


@pytest.mark.parametrize("gate_shapes", [(), (None,), ((2, 2),)])
def test_core_bound_rmsnorm_requires_explicit_matching_gate(gate_shapes):
    from selkie.contracts import VerificationError
    from selkie.tests.test_hardening_r2_core import _row_norm
    from selkie.verifier import verify_feature_axes

    x = (2, 2, 2)
    node = replace(_row_norm("y", x), inputs=("x", "q"))
    attrs = dict(node.attrs, gate="sigmoid")
    verify_feature_axes(node, attrs, (x, x))
    with pytest.raises(VerificationError):
        verify_feature_axes(node, attrs, (x, *gate_shapes))


def test_core_autodiff_gate_cannot_broadcast_future_rows():
    from selkie import autodiff as ad

    x = np.ones((2, 2, 2))

    def first(gate):
        return ad.kernel_numpy("RMSNorm", (x, gate), attrs=dict(dim=2, gate="sigmoid"))[0][0, 0, 1]

    _, (grad,) = ad.vjp_numpy(first, np.zeros_like(x))
    assert grad[0, 0, 1] > 0 and not grad[:, 1].any()
    with pytest.raises(ValueError):
        ad.vjp_numpy(first, np.zeros((2, 2)))


def test_core_gumbel_noise_survives_common_logit_shift():
    from selkie.numpy_ref import eval_numpy
    from selkie.tests.test_hardening_r2_core import _row_model, _row_pick

    model = _row_model(_row_pick((1, 1), ("x", "rng"), 1e-16), rows=1)
    rng = np.array([[[.4, .6, .5, .5]]])
    for offset in (0., 1.):
        inputs = dict(x=np.full(rng.shape, offset, np.float32), rng=rng)
        assert eval_numpy(model, {}, inputs, {})["ids"].item() == 1
