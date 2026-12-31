"""CPU checks for replay, physical hazards, placement and offline bucket selection."""
from dataclasses import replace
import gc
from itertools import combinations
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest

from selkie import REFERENCE_TARGET_PROFILES, models
from selkie.backends.metal4 import compile_model_metal4
from selkie.lower import dag_scheduler as dag, execution_plan as ep, run_auto_fusion_pipeline
from selkie.lower.physical_ir import PhysicalPlan
from selkie.runtime.bucket_dp import select_buckets
from selkie.runtime.cost_surface import BUCKETS_CTX, CostSurface
from selkie.sim import OpSpec, predict_column_shard, predict_pool_op, simulate_heterogeneous
from .test_heterogeneous_partition import ACCEL, HOST, HW, LAW, _linear, _partition
from .test_w35_dag_scheduler import (
    KERNELS, NONE, RAW, READ, SLOTS, WAR, WRITE, _build, _epoch, _op,
)


def _times(call):
    call()
    assert gc.isenabled()
    samples = []
    for _ in range(100):
        start = perf_counter_ns()
        call()
        samples.append((perf_counter_ns() - start) / 1e6)
    assert gc.isenabled()
    return sorted(samples)


@pytest.mark.parametrize("builder", [models.llama3_8b, models.qwen3_30b_a3b, models.qwen4_35b_a3b])
def test_composed_replay(builder):
    dag.clear_scheduler_cache()
    # Replay the original WAR hazards before glue removes the rotary scratch.
    bundle = compile_model_metal4(builder(), buckets=(1,), enable_glue=False)
    plan = bundle.named_plans["target_ar"][0]
    kwargs = dict(layout_map=bundle.logical_slot_map, annotate_spans=True,
                  eliminate_war=True, cost_guided=False)

    def annotated():
        return dag.schedule_annotated_epochs(
            plan.epochs, plan.slots, kernels=plan.kernels, bucket_m=plan.bucket_m,
            rcb_slot=plan.rcb_slot, ltw_slab_slot=plan.ltw_slab_slot, **kwargs)

    def replay():
        return dag.reschedule_execution_plan_with_stats(plan, **kwargs)

    rebuilt, stats, moves = replay()
    result, renamed = annotated()
    assert renamed == moves and result.epochs == rebuilt.epochs
    ep.verify_execution_plan(rebuilt, cache_line_bytes=128)
    report = dag.verify_dag_schedule(result.orig_ops, rebuilt.epochs, rebuilt.slots,
                                     kernels=plan.kernels, fixed_deps=result.dependencies,
                                     rcb_slot=plan.rcb_slot, ltw_slab_slot=plan.ltw_slab_slot)
    assert report["hazard_violations"] == 0
    if builder is models.llama3_8b:
        _, before, _ = dag.reschedule_execution_plan_with_stats(plan, **dict(kwargs, eliminate_war=False))
        assert (before.epoch_count, before.concurrent_epochs, before.barrier_counts["EXEC_WAR"]) == (391, 1, 32)
        assert (stats.epoch_count, stats.concurrent_epochs, len(moves)) == (359, 33, 32)
        assert stats.barrier_counts == {"NONE": 1, "DEVICE_RAW": 358}
        assert plan.slots == rebuilt.slots
        assert sum(s.nbytes for s in rebuilt.slots if s.storage is ep.StorageClass.SCRATCH_TEMP) == 56320
    else:
        assert not moves
        for source in (plan.epochs, tuple(list(plan.epochs))):
            assert dag.eliminate_scratch_war_aliases(source, plan.slots)[0] is source
    times = [_times(fn)[95] for fn in (lambda: dag.reschedule_execution_plan(plan, **kwargs),
                                       replay, annotated)]
    print(builder.__name__, "p95 ms (plan, stats, annotated)", times)
    assert max(times) < 1.


def test_cache_invalidation_and_copy_on_return():
    dag.clear_scheduler_cache()
    plan = _build((_epoch(0, _op("a")), _epoch(1, _op("b", 128))))
    run = dag.reschedule_execution_plan_with_stats
    layout = {"view": (2, 0, 64)}
    profile = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    settings = dict(layout_map=layout, profile_or_hw=profile)
    with patch.object(ep, "build_execution_plan", wraps=ep.build_execution_plan) as build:
        original, stats, _ = run(plan, **settings)
        stats.barrier_counts.clear()
        clone = replace(plan, epochs=tuple(replace(e) for e in plan.epochs))
        cached, stats, _ = run(clone, **settings)
        assert cached is original and stats.barrier_counts and build.call_count == 1
        for change in (dict(cache_line_bytes=64), dict(cost_guided=False), dict(force_direct=False),
                       dict(allow_reorder=False), dict(preserve_pdl=False), dict(annotate_spans=True),
                       dict(eliminate_war=True), dict(auto_barriers=False), dict(max_concurrent_per_epoch=1),
                       dict(fixed_fence_prefixes=("test",)), dict(op_specs={"a": OpSpec("norm", 40, 0)}),
                       dict(profile_or_hw=replace(profile, issue_us=profile.issue_us + .1))):
            prior = build.call_count
            run(plan, **(settings | change))
            assert build.call_count == prior + 1, change
        layout["view"] = (2, 128, 64)
        prior = build.call_count
        run(plan, **settings)
        assert build.call_count == prior + 1
        physical = PhysicalPlan(models.llama3_8b(layers=1), (), (), (), ())
        # Same executable digest, but the substituted physical plan has no wipe manifest.
        with pytest.raises(ValueError, match="wipe manifest"):
            run(replace(plan, physical=physical), **settings)
        for changed in (replace(plan, kernels=(replace(KERNELS[0], source_key="other"),)),
                        replace(plan, slots=(*SLOTS[:2], replace(SLOTS[2], nbytes=2048)))):
            prior = build.call_count
            rebuilt, _, _ = run(changed, **settings)
            assert build.call_count == prior + 1 and rebuilt.physical == changed.physical
        with pytest.raises(ValueError, match="strict wipes"):
            run(plan, strict_wipes=True, **settings)
        with pytest.raises(ValueError, match="shared_prefix"):
            run(plan, shared_prefix_slots=(2,), **settings)


def test_audit_cache_and_mutable_provider():
    dag.clear_scheduler_cache()
    epochs = (_epoch(0, _op("a")), _epoch(1, _op("b", 128)))

    class Arena:
        calls = 0

        def annotate(self, op, binding, slot):
            self.calls += 1
            return binding

    provider = Arena()
    with patch.object(dag, "verify_dag_schedule", wraps=dag.verify_dag_schedule) as audit:
        first, _ = dag.schedule_annotated_epochs(epochs, SLOTS)
        first.stats.barrier_counts.clear()
        hit, _ = dag.schedule_annotated_epochs(tuple(list(epochs)), SLOTS)
        assert hit.stats.barrier_counts == {"NONE": 1} and audit.call_count == 1
        for _ in range(2):
            dag.schedule_annotated_epochs(epochs, SLOTS, arena=provider)
        assert provider.calls == 4 and audit.call_count == 3


def test_no_relocation_across_inexact_uses():
    source = (_epoch(0, _op("old", access=READ)), _epoch(1, _op("new"), barrier=WAR),
              _epoch(2, _op("use", access=READ), barrier=RAW))
    binding = _op("later").bindings[0]
    for changed in (replace(binding, nbytes=32), replace(binding, nbytes=0),
                    replace(binding, access=ep.AccessMode.ATOMIC_ADD),
                    replace(binding, access=READ, nbytes=32)):
        epochs = (*source, _epoch(3, replace(_op("later"), bindings=(changed,))))
        assert dag.eliminate_scratch_war_aliases(epochs, SLOTS)[0] is epochs


def test_concurrent_writer_needs_device_visibility():
    a, b = _op("a"), _op("b", 128)
    read = _op("read", access=READ)
    first = _epoch(0, a, b)
    middle = _epoch(1, _op("unrelated", 256))
    for barrier in (RAW, NONE, WAR):
        epochs = first, middle, _epoch(2, read, barrier=barrier)
        ops = (*first.ops, *middle.ops, read)
        if barrier is RAW:
            dag.verify_dag_schedule(ops, epochs, SLOTS)
        else:
            with pytest.raises(ValueError, match="visibility"):
                dag.verify_dag_schedule(ops, epochs, SLOTS)


def _partition_tape(runtime):
    proof = ep.PartitionProof("split", 2, 0, 256, 128, (0, 1), () if runtime else (0, 1),
                              source_op_id="classifier", cutoff=1 if runtime else None,
                              run_length_owners=(0, 1) if runtime else ())
    classifier = replace(_op("classifier"), kernel_id="source", bindings=(
        ep.BufferBinding(0, 2, 384, READ, 64), ep.BufferBinding(1, 2, 256, WRITE, 64)))
    kernels = [ep.KernelArtifactRef("source", "source", "src", classify_cutoff=proof.cutoff)]
    writers = []
    for owner in (0, 1):
        name = f"writer{owner}"
        kernels.append(ep.KernelArtifactRef(name, name, name, run_owner=owner if runtime else None))
        lo, hi = (0, 256) if runtime else (owner * 128, (owner + 1) * 128)
        span = ep.ByteSpan(lo, hi, WRITE, (proof.domain, owner))
        writers.append(replace(_op(name), kernel_id=name, bindings=(
            ep.BufferBinding(0, 2, 256, READ, 64), ep.BufferBinding(1, 2, 0, WRITE, 256, (span,)))))
    pair = replace(_epoch(1, *writers, barrier=RAW), partition_proofs=(proof,))
    return (_epoch(0, classifier), pair), tuple(kernels)


def test_runtime_split_requires_scoped_writer_pair():
    (source, epoch), kernels = _partition_tape(True)
    runtime = ep.RuntimeOwners(SLOTS, kernels)
    runtime.step(source)
    pairs = runtime.step(epoch)
    with pytest.raises(ValueError, match="classifier"):
        dag.split_aliased_quotient_epoch(epoch, SLOTS)
    with pytest.raises(ValueError, match="stale"):
        dag.split_aliased_quotient_epoch(replace(epoch, epoch_id=2), SLOTS, pairs=pairs)
    other = replace(epoch.ops[0], op_id="other")
    with pytest.raises(ValueError, match="uncertified"):
        dag.split_aliased_quotient_epoch(replace(epoch, ops=(other, epoch.ops[1])), SLOTS, pairs=pairs)
    assert dag.guard_concurrent_quotient_splits((source, epoch), SLOTS, pairs=pairs) == ((source, epoch), 0)


def test_runtime_proof_requires_visible_intact_classifier_and_masked_writers():
    epochs, kernels = _partition_tape(True)
    ops = tuple(op for e in epochs for op in e.ops)
    dag.verify_dag_schedule(ops, epochs, SLOTS, kernels={k.kernel_id: k for k in kernels})
    dag.schedule_annotated_epochs(epochs, SLOTS, kernels=kernels)
    for invalid in (None, (replace(kernels[0], classify_cutoff=2), *kernels[1:]),
                    (*kernels[:2], replace(kernels[2], run_owner=0))):
        with pytest.raises(ValueError, match="classifier|writer"):
            dag.verify_dag_schedule(ops, epochs, SLOTS, kernels=invalid)
        with pytest.raises(ValueError, match="classifier|writer"):
            dag.schedule_dag(epochs, SLOTS, kernels=invalid)
        with pytest.raises(ValueError, match="classifier|writer"):
            dag.schedule_annotated_epochs(epochs, SLOTS, kernels=invalid)
    with pytest.raises(ValueError, match="precede"):
        dag.verify_dag_schedule(ops, (epochs[0], replace(epochs[1], pre_barrier=NONE)),
                                SLOTS, kernels=kernels)
    for offset in (256, 384):
        stale = (epochs[0], _epoch(1, _op("overwrite", offset), barrier=RAW),
                 replace(epochs[1], epoch_id=2))
        with pytest.raises(ValueError, match="stale"):
            dag.verify_dag_schedule([op for e in stale for op in e.ops], stale, SLOTS,
                                    kernels=(*kernels, *KERNELS))


def test_element_ownership_in_cache_key():
    (source, pair), kernels = _partition_tape(False)
    dag.schedule_annotated_epochs((source, pair), SLOTS, kernels=kernels)
    invalid = replace(pair.partition_proofs[0], element_owners=(1, 1))
    with pytest.raises(ValueError, match="ownership"):
        dag.schedule_annotated_epochs((source, replace(pair, partition_proofs=(invalid,))),
                                      SLOTS, kernels=kernels)


@pytest.mark.parametrize("direct,expected", [
    (True, "f0b9c434b84c5494c693890564798d0408d79afcd8c4ee00c8b969f3f5f2cfb1"),
    (False, "6c1aa3c1ab4ed3bc668ce8896ef6a664538063d5490dbe79277a34c528d6f7b7"),
])
def test_auto_fuse_preserves_legacy_policy(direct, expected):
    model = models.llama3_8b(layers=1)
    plan = _build((_epoch(0, _op("prior", access=READ)), _epoch(1, _op("new")),
                   _epoch(2, _op("use", access=READ))))
    plan = plan.with_epochs(plan.epochs, force_direct=direct)
    assert dag.reschedule_execution_plan(plan) == dag.reschedule_execution_plan_with_stats(plan)[0]
    off = run_auto_fusion_pipeline(model, execution_plan=plan, schedule_dag_opt=False, emit_numcheck=False)
    assert off.execution_plan is plan and off.dag_stats is None
    on = run_auto_fusion_pipeline(model, execution_plan=plan, emit_numcheck=False)
    assert on.execution_plan.plan_digest == expected and len(on.war_relocations) == 1


def _brute_force(p, latency, fixed, transitions, switch_cost, k, exact):
    n = len(p)
    # Enumerate every assignment, charging directed edges only across labels.
    best = (float("inf"), ())
    for m in range(k if exact else 1, k + 1):
        for prefix in combinations(range(n - 1), m - 1):
            cuts = prefix + (n - 1,)
            owner = np.array(cuts)[np.searchsorted(cuts, np.arange(n))]
            service = p @ latency[owner, np.arange(n)]
            switching = transitions[owner[:, None] != owner].sum()
            cost = fixed[list(cuts)].sum() + service + switch_cost * switching
            best = min(best, (cost, cuts))
    return best


@pytest.mark.parametrize("n,k", [(12, 4), (16, 4), (16, 6)])
def test_exact_bucket_cost_and_cuts(n, k):
    rng = np.random.default_rng(42)
    domain = np.sort(rng.integers(1, 512, size=n))
    p = rng.dirichlet(np.ones(n))
    fixed = rng.uniform(.05, .2, size=n)
    latency = np.tril(1 + .015 * domain[:, None] + .005 * (domain[:, None] - domain))
    transitions = rng.random((n, n))
    np.fill_diagonal(transitions, 0.)
    transitions /= transitions.sum()
    args = domain, p, latency, fixed, transitions, .8, k
    for exact in (False, True):
        expected, cuts = _brute_force(p, latency, fixed, transitions, .8, k, exact)
        plan = select_buckets(*args, exact_k=exact)
        diff = abs(plan.cost - expected)
        assert diff <= 1e-12 and plan.cuts == cuts
        assert plan.buckets == tuple(domain[list(cuts)]) and not plan.rcb_safe
        times = _times(lambda: select_buckets(*args, exact_k=exact))
        print(n, k, "exact", exact, "error", diff, "median ms", median(times), "p95 ms", times[95])
        assert times[95] < .5
    np.fill_diagonal(transitions, 1e16)
    assert select_buckets(*args, exact_k=True) == plan


def test_bucket_limits_ties_and_validation():
    zeros = np.zeros((3, 3))

    def choose(domain=(1, 4, 8), k=2, **options):
        return select_buckets(domain, [1, 2, 3], zeros, 0., zeros, 0., k, **options)

    assert choose(rcb_lane_cap=8).buckets == (8,)
    assert choose(rcb_lane_cap=8).rcb_safe
    assert choose(exact_k=True).cuts == (0, 2)
    assert not choose((8, 16, 32), rcb_lane_cap=None).rcb_safe
    for options in (dict(max_bucket=7), dict(rcb_lane_cap=0), dict(rcb_lane_cap=7),
                    dict(k=4, exact_k=True), dict(k=0), dict(domain=(1, 1, 4)),
                    dict(domain=(4, 1, 8)), dict(domain=(1., 4, 8))):
        with pytest.raises(ValueError):
            choose(**options)
    for bad in (-1., float("nan"), float("inf")):
        with pytest.raises(ValueError):
            select_buckets((1, 2, 3), [1, bad, 1], zeros, 0., zeros, 0., 1)


def test_context_plan_is_offline():
    surface = CostSurface.from_models("m5_ultra_80c", {"dense": models.llama3_8b(layers=1, codec="q4_g64")},
                                      runtime="m4_direct")
    original = surface.compiled_buckets
    plan = surface.plan_ctx_buckets("dense", 3, 3, 2, prefill_tokens=23, exact_k=True)
    assert len(plan.buckets) == 2 and plan.buckets[-1] == BUCKETS_CTX[-1]
    assert set(plan.buckets) <= set(BUCKETS_CTX) and not plan.rcb_safe
    assert surface.compiled_buckets is original
    with pytest.raises(ValueError, match="capacity"):
        surface.plan_ctx_buckets("dense", 3, 9, 2)
    surface._points = {idx: replace(p, fits_ram=False) for idx, p in surface._points.items()}
    assert surface.plan_ctx_buckets("dense", 3, 3, 2, prefill_tokens=23, exact_k=True) == plan
    with pytest.raises(ValueError, match="RAM"):
        surface.estimate_step("dense", 3, 3, plan.buckets[0], prefill_tokens=23)
    assert surface.compiled_buckets is original


def test_fabric_legacy_defaults_and_validation():
    fabric = HW.fabric
    assert (fabric.handoff_us, fabric.roundtrip_us, fabric.handoff_source,
            fabric.use_handoff_proxy) == (18.53, 37.36, "metal4_warm", False)
    data = fabric.to_dict()
    for name in ("handoff_us", "roundtrip_us", "handoff_source", "use_handoff_proxy"):
        del data[name]
    legacy = type(fabric).from_dict(data)
    assert legacy == replace(fabric, handoff_us=0., roundtrip_us=0., handoff_source=None)
    ops = (_linear(0), _linear(1))
    assert _partition(ops) == _partition(ops, replace(HW, fabric=legacy), heft=False)
    for invalid in (dict(handoff_us=-1), dict(roundtrip_us=float("inf")),
                    dict(handoff_us=float("nan")), dict(handoff_source=" "),
                    dict(handoff_source=1), dict(use_handoff_proxy=1)):
        with pytest.raises(ValueError):
            replace(fabric, **invalid)


@pytest.mark.parametrize("codec,zero_copy", [("fp16", True), ("fp16", False), ("bf16", True)])
def test_one_way_and_paired_handoff(codec, zero_copy):
    fabric = replace(HW.fabric, use_handoff_proxy=True)
    links = tuple(replace(edge, zero_copy=zero_copy) for edge in HW.links)
    hw = replace(HW, fabric=fabric, links=links)
    ops = (_linear(0, fp16_safe=False, weight_codec=codec, dynamic_routing=True),
           _linear(1, k=4096, n=14336, weight_codec=codec))
    single = _partition(ops, hw, allow_chunk_pipeline=False)
    edge, = single.program.boundaries
    copying = codec != "fp16" or not zero_copy
    expected = 18.53 + (2 * edge.nbytes / (1000 * fabric.cast_gbs) if copying else 0.)
    assert edge.exposed_us == pytest.approx(expected)
    assert simulate_heterogeneous(single.program, hw).boundary_ms * 1000 == pytest.approx(expected)
    # Replaying a pre-proxy program must also honor the active floor.
    stale = replace(single.program, boundaries=(replace(edge, exposed_us=0.),))
    assert simulate_heterogeneous(stale, hw).boundary_ms * 1000 == pytest.approx(expected)
    op = _linear(0, m=1, k=4096, n=14336, weight_codec=codec)
    paired = predict_column_shard(HOST, ACCEL, op, fabric, fwd_link=links[0], rev_link=links[1])
    size = op.act_in_bytes + op.act_out_bytes * paired["accel_fraction"]
    charge = 2 * size / (1000 * fabric.cast_gbs) if copying else 0.
    assert paired["boundary_us"] == pytest.approx(37.36 + charge)
    slow = predict_column_shard(HOST, ACCEL, op, fabric,
                                fwd_link=replace(links[0], sync_us=60.), rev_link=links[1])
    assert slow["boundary_us"] == pytest.approx(60. + charge)
    legacy = _partition((op,))
    assert legacy.program.regions[0].mode == "column_shard"
    replay = simulate_heterogeneous(legacy.program, hw)
    assert replay.wall_ms * 1000 == pytest.approx(paired["us"])


@pytest.mark.parametrize("n,delta,engine", [(2048, 25., 0), (2304, 58.41285920554182, 1)])
def test_heft_offload_threshold(n, delta, engine):
    op = _linear(0, n=n, k=n, weight_codec="fp16")
    accel = replace(ACCEL, chain=(replace(LAW, sync_dispatch_us=101.861054844226345),))
    hw = replace(HW, engines=(HOST, accel))
    legacy = _partition((op,), hw, allow_chunk_pipeline=False)
    assert legacy.program.regions[0].engine_idx == 1
    assert predict_pool_op(HOST, op)["us"] - legacy.estimated_us == pytest.approx(delta)
    proxy = replace(hw, fabric=replace(hw.fabric, use_handoff_proxy=True))
    plan = _partition((op,), proxy, allow_chunk_pipeline=False, heft=True)
    assert plan.guardrails.passed and plan.program.regions[0].engine_idx == engine
    assert plan == _partition((op,), proxy, allow_chunk_pipeline=False)


def test_heft_prioritizes_longer_branch_and_preserves_source_order():
    hw = replace(HW, engines=(HOST, HOST), points=())
    ops = tuple(_linear(i, n=n, k=n, weight_codec="fp16", preds=() if i < 2 else (0, 1))
                for i, n in enumerate((2048, 2304, 2048)))
    incumbent = _partition(ops, hw)
    heft = _partition(ops, hw, heft=True)
    assert tuple(r.engine_idx for r in incumbent.program.regions) == (0, 0, 0)
    assert tuple(r.engine_idx for r in heft.program.regions) == (1, 0, 0)
    assert tuple(r.op_indices for r in heft.program.regions) == ((0,), (1,), (2,))
    assert len(heft.guardrails.checks) == 6 and heft.guardrails.passed
    before, after = (simulate_heterogeneous(p.program, hw).wall_ms for p in (incumbent, heft))
    print("DP and HEFT wall ms", before, after)
    assert after < before
    # A faster candidate that violates the GPU exclusion must be discarded.
    blocked = replace(hw, engines=(HOST, replace(HOST, uses_gpu=True)))
    assert _partition(ops, blocked, heft=True) == _partition(ops, blocked)
