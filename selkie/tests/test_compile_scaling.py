"""Offline planner scaling. Run with pytest -s to see all four measurements.

Each factory prepares a zero-argument invocation outside the measurement.
Immutable inputs are reused. Stateful schedulers start fresh on every call.
Trace one invocation separately so tracing cannot bias wall time. Python line
events include inner loops and callees. Wall time also covers work inside C
functions (list shifts, sorting, etc.) that generates no Python line events.
"""
from dataclasses import replace
from functools import cache, partial
import gc
from itertools import combinations
from math import prod
from statistics import median
import sys
from time import perf_counter_ns

import pytest
from selkie.tests.graphs import stencil_block

from selkie._schedule import Schedule
from selkie.algebra import resource_fabric as rf, timeline as tl
from selkie.algebra.fidelity import SlotSlice
from selkie.algebra.verify import check_execution_plan_line_aliasing, check_timeline_coherence
from selkie.contracts import StructuralCertificate, VerificationError
from selkie.ir import CheckedPlan, KernelSpec, TensorSpec, kernel_recipe
from selkie.lower import execution_plan as ep, hw_solver, sku_planner
from selkie.lower.fusion import fuse_model
from selkie.lower.regions import lower_region
from selkie.models import llama3_8b
from selkie.regions import RegionOpSpec, RegionSpec, View
from selkie.runtime import (CostSurface, DynamicHeterogeneousScheduler, Job, SLAConfig,
                            SpecCurve, StepReceipt)
from selkie.sim import HeteroOp
from selkie.target import REFERENCE_TARGET_PROFILES, load_hardware_profile


SCALES = (1, 2, 4, 8)
LIMIT = 9.5
TARGET = "m5_ultra_80c"


class ScalingError(AssertionError):
    """Distinguish a deterministic growth failure from a noisy wall-time sample."""

    def __init__(self, ratio, report):
        self.ratio = ratio
        super().__init__(f"steps exceed {LIMIT}x: {report}")


def _count(run):
    steps = 0

    def trace(frame, event, arg):
        nonlocal steps
        if event == "call":
            module = frame.f_globals.get("__name__", "")
            if frame.f_code is not _quadratic.__code__ and (
                    module == __name__ or not module.startswith("selkie.")):
                return None
        elif event == "line":
            steps += 1
        return trace

    previous = sys.gettrace()
    try:
        sys.settrace(trace)
        result = run()
    finally:
        sys.settrace(previous)
    assert steps > 0
    return steps, result


def _wall(prepare, n, target_ns):
    def sample(repeats):
        runs = [prepare(n) for _ in range(repeats)]
        enabled = gc.isenabled()
        try:
            gc.disable()
            start = perf_counter_ns()
            for run in runs:
                run()
            return (perf_counter_ns() - start) / repeats
        finally:
            if enabled:
                gc.enable()

    warm = sample(1)
    repeats = max(1, min(64, round(target_ns / max(1, warm))))
    return median(sample(repeats) for _ in range(3))


def _gate(name, base, prepare, check, *, stateful=False):
    if not stateful:
        prepare = cache(prepare)
    sizes = [base * scale for scale in SCALES]
    counts = []
    for n in sizes:
        prepare(n)()  # Warm lazy imports and price caches before tracing.
        count, result = _count(prepare(n))
        check(n, result)
        counts.append(count)
    work = counts[-1] / counts[0]
    # Confirm a timing-only miss independently, with longer samples. A
    # deterministic miss always fails, even if the small run was preempted.
    for target_ns in (1_000_000, 3_000_000, 5_000_000):
        times = [_wall(prepare, n, target_ns) for n in sizes]
        wall = times[-1] / times[0]
        report = (f"{name} n={sizes} steps={counts} ({work:.3f}x) "
                  f"median_us={[round(t / 1000, 3) for t in times]} ({wall:.3f}x)")
        print(report)
        if work > LIMIT:
            raise ScalingError(work, report)
        if wall <= LIMIT:
            return
    pytest.fail(f"wall time repeatedly exceeds {LIMIT}x: {report}")


def _quadratic(n):
    total = 0
    for _ in range(n):
        for _ in range(n):
            total += 1
    return total


def test_planted_quadratic_is_rejected():
    def check(n, total):
        assert total == n * n

    with pytest.raises(ScalingError, match="steps exceed") as exc:
        _gate("quadratic control", 64, lambda n: partial(_quadratic, n), check)
    assert 60 <= exc.value.ratio <= 68


def test_extract_layers():
    def check(n, ops):
        assert sum(op.op_kind == "GQAAttention" for op in ops) == n
        assert ops[-1].preds

    _gate("extract layers", 4, lambda n: partial(hw_solver.extract_hetero_ops,
                                                llama3_8b(layers=n)), check)


def _fan_in(n):
    # The final join keeps all independent branches live and prevents
    # partition_heterogeneous from interpreting an edgeless tuple as a chain.
    branches = tuple(HeteroOp(str(i), "Linear", "dense", 1, 32, 32, "bf16", 2048, 64, 64)
                     for i in range(n))
    return (*branches, replace(branches[0], op_id="join", preds=tuple(range(n))))


def test_liveness():
    def check(n, result):
        assert result == ([n] * (n + 1), 64 * (n + 1))

    _gate("live branches", 128, lambda n: partial(hw_solver._liveness, _fan_in(n)), check)


def test_partition():
    hw = load_hardware_profile().knowledge

    def prepare(n):
        return partial(hw_solver.partition_heterogeneous, _fan_in(n),
                       engines=hw.engines, fabric=hw.fabric, links=hw.links)

    def check(n, plan):
        assert plan.estimated_us > 0 and plan.program.ops == _fan_in(n)
        assert plan.program.scratch_bytes == 64 * (n + 1)

    _gate("partition branches", 32, prepare, check)


def test_fusion_layers():
    def check(n, graph):
        assert len(graph.model.visits) == n
        assert len(graph.ops) < sum(len(op.member_indices) for op in graph.ops) == len(graph.model.ops)

    _gate("fuse layers", 4, lambda n: partial(fuse_model, llama3_8b(layers=n)), check)


def test_fusion_fanout():
    model = llama3_8b(layers=1)
    proj = model.visits[0].ops[1]

    def prepare(n):
        # Two siblings per signature, separated by every other signature.
        nodes = tuple(replace(
            proj, op_id=f"proj{i}", inputs=("embedding",),
            outputs=(replace(proj.outputs[0], name=f"out{i}"),),
            attrs=tuple((k, float(i % (n // 2)) if k == "softcap" else v)
                        for k, v in proj.attrs)) for i in range(n))
        spec = replace(model, visits=(), state_slots=(), commit_bindings=(), post_ops=(),
                       pre_ops=model.pre_ops + nodes)
        return partial(fuse_model, spec, enabled_rules=("fanout_linear",))

    def check(n, graph):
        assert [op.member_indices for op in graph.ops[1:]] == [
            (i, i + n // 2) for i in range(1, n // 2 + 1)]

    _gate("fuse siblings", 32, prepare, check)


def _copy_plan():
    x = TensorSpec("x", "float32", (8,))
    y = replace(x, name="y")
    spec = KernelSpec("copy", None, (x,), (y,))
    kernel = kernel_recipe(spec, Schedule(), grid=(1, 1, 1), sram={}, body=())
    return CheckedPlan(kernel, kernel.grid, (128, 1, 1), (x,), (y,), {}, (),
                       StructuralCertificate(kernel.contract, ()))


@pytest.mark.parametrize("widen", [False, True], ids=["more-regions", "wider-regions"])
def test_lower_regions(widen):
    plan = _copy_plan()

    def prepare(n):
        # RegionSpec permits 2..12 launches. Keep exact totals 6,12,24,48
        # by adding a fourth region at the widest point (4 x 12).
        width = min(12, n // 3) if widen else 6
        ops = tuple(RegionOpSpec(str(i), (("y", View("out", 32 * i, 32)),)) for i in range(n))
        regions = [RegionSpec(ops[i:i + width]) for i in range(0, n, width)]
        plans = (plan,) * width
        return lambda: [lower_region(region, plans) for region in regions]

    def check(n, results):
        assert all(len(r.epochs) == 1 for r in results)
        assert sum(len(r.epochs[0]) for r in results) == n

    _gate("widen regions" if widen else "more regions", 6, prepare, check)


def test_region_reports_first_unordered_alias_in_source_order():
    # The first pair aliases by tensor despite different groups. The third
    # launch aliases the first by group and sorts before it by byte offset.
    a = RegionOpSpec("a", (("x", View("x", 512, 32)),
                           ("y", View("out", 256, 32, alias_group="left"))))
    b = RegionOpSpec("b", (("x", View("out", 260, 32, alias_group="right")),))
    c = RegionOpSpec("c", (("x", View("src", 0, 32)),
                           ("y", View("other", 0, 32, alias_group="x", dynamic=True))))
    plans = (_copy_plan(),) * 3
    with pytest.raises(VerificationError, match="^overlapping sibling effects on left$"):
        lower_region(RegionSpec((a, b, c)), plans)
    with pytest.raises(VerificationError, match="^overlapping sibling effects on x$"):
        lower_region(RegionSpec((a, replace(b, depends_on=("a",)), c)), plans)


def test_fabric_allocation():
    def prepare(n):
        # Unit velocities and prefix ceilings i² freeze one engine per event.
        demands = tuple(float(i * i) for i in range(1, n + 1))
        bus = rf.SharedBus("bus", demands[-1], marginal_conc_kappa=0.)
        return partial(bus.water_fill, demands, retentions=tuple(1 / d for d in demands))

    def check(n, result):
        assert result[1] == pytest.approx(range(1, 2 * n, 2))

    _gate("water fill engines", 16, prepare, check)


def test_water_fill_matches_exhaustive_subset_freezes():
    # Independent small oracle. At each event enumerate all subsets, including
    # non-prefix sets whose slow members have not yet crossed their thresholds.
    demands = [24, 4, 12, 4, 32, 8]
    contended = [12, 4, 12, 2, 24, 8]
    free = [d - c for d, c in zip(demands, contended)]
    rates = [0.125, 1, 0.5, 1, 0.25, 0.25]
    speeds = [d * r for d, r in zip(demands, rates)]
    indices = range(len(demands))
    for kappa in (0., 0.25, 0.75, 1.):
        for cap in (19, 55, sum(demands)):
            bounds = {s: min(cap, (1 - kappa) * max(contended[i] for i in s)
                             + sum(free[i] + kappa * contended[i] for i in s))
                      for n in range(1, len(demands) + 1) for s in combinations(indices, n)}
            active = set(indices)
            expected = [0.] * len(demands)
            while active:
                time, tight = min(
                    ((bound - sum(expected[i] for i in s)) / sum(speeds[i] for i in s if i in active), s)
                    for s, bound in bounds.items() if not active.isdisjoint(s))
                for i in active.intersection(tight):
                    expected[i] = time * speeds[i]
                active.difference_update(tight)
            actual = rf._polymatroid_water_fill(demands, rates, cap, kappa,
                                                contended=contended, uncontended=free)
            assert actual == pytest.approx(expected, rel=0, abs=1e-12)


@pytest.fixture
def fabric():
    main = rf.MemoryTier("main", 0, "main", "device_main", 1 << 20, 1 << 20, 100, 100, 100)
    cache = rf.MemoryTier("cache", 1, "hw_cache", "chip_shared", 65536, 65536, 200, 200, 200)
    gpu = rf.EngineNode("gpu", "gpu", 1, 1, False, rf.Scope.DEVICE, rf.Scope.NONE)
    return rf.ResourceFabricGraph("test", (main, cache), (gpu,), rf.SharedBus("bus", 100))


@pytest.mark.parametrize("concurrent", [False, True], ids=["serial", "concurrent"])
def test_evaluate_timeline(fabric, concurrent):
    def prepare(n):
        # Staggered compute completions prevent a single simultaneous release.
        nodes = tuple(tl.TimelineNode(str(i), i, "gpu", str(i) if concurrent else "serial",
                                      "q", "cb", 0, solo_compute_us=i + 1)
                      for i in range(n))
        return partial(tl.evaluate_timeline, tl.TimelineGraph(nodes), fabric)

    def check(n, report):
        assert report.makespan_us == (n if concurrent else n * (n + 1) // 2)
        assert len(report.lane_finish_us) == (n if concurrent else 1)

    _gate("concurrent lanes" if concurrent else "serial nodes", 32, prepare, check)


def test_staggered_transfers_and_compute_release(fabric):
    # Each transfer takes 1 us per 100,000 bytes alone. Two split the
    # bandwidth until t=2, when a compute dependency releases a third.
    short = tl.TimelineNode("short", 0, "gpu", "a", "q", "cb", 0, dram_bytes=100_000)
    long = replace(short, op_id="long", lane_id="b", dram_bytes=400_000)
    clock = replace(short, op_id="clock", lane_id="c", dram_bytes=0, solo_compute_us=2)
    late = replace(short, op_id="late", lane_id="d")
    graph = tl.TimelineGraph((short, long, clock, late), (tl.SyncEdge("clock", "late", rf.Scope.CB),))
    report = tl.evaluate_timeline(graph, fabric)
    assert dict(report.lane_finish_us) == pytest.approx({"a": 2, "b": 6, "c": 2, "d": 4}, abs=1e-12)


def test_tiny_lane_demand_survives_large_transfer_completion(fabric):
    # Adding the slow lane's 1e-15 GB/s to 100 GB/s rounds back to 100.
    fast = tl.TimelineNode("fast", 0, "gpu", "a", "q", "cb", 0, dram_bytes=100_000)
    slow = replace(fast, op_id="slow", lane_id="b", dram_bytes=1, solo_compute_us=1e12)
    report = tl.evaluate_timeline(tl.TimelineGraph((fast, slow)), fabric)
    assert dict(report.lane_finish_us) == {"a": 1, "b": 1e12}


def test_weight_reuse(fabric):
    def prepare(n):
        slices = tuple(SlotSlice(1, "weight_ro", 2 * i, 1, "read_only") for i in range(n))
        cold = tl.TimelineNode("cold", 0, "gpu", "lane", "q", "cb", 0,
                               dram_bytes=n, weight_slices=slices)
        hot = replace(cold, op_id="hot", weight_slices=slices[::-1])
        cache = fabric.outer_cache_tier()

        def run():
            history = {}
            first = tl._weight_reuse(cold, cache, history, 0, 0, set())
            return first, tl._weight_reuse(hot, cache, history, n, n, {"cold"})

        return run

    def check(n, result):
        assert result == ((0, 0, n), (n, 0, n))

    _gate("disjoint weight intervals", 64, prepare, check)


def test_timeline_coherence(fabric):
    def prepare(n):
        nodes = []
        for i in range(n):
            write = SlotSlice(0, "episode_rw", 256 * i, 128)
            read = replace(write, offset=write.offset + 128)
            nodes.append(tl.TimelineNode(str(i), i, "gpu", str(i), "q", "cb", 0,
                                         slot_slices=(read, write), write_slices=(write,)))
        return partial(check_timeline_coherence, tl.TimelineGraph(tuple(nodes)), fabric)

    def check(n, errors):
        assert not errors

    _gate("coherence nodes", 16, prepare, check)


def _concurrent_writers(n, stride=128):
    slots = (ep.BufferSlot(0, "control", ep.StorageClass.CTRL_IO, 256),
             ep.BufferSlot(1, "scratch", ep.StorageClass.SCRATCH_TEMP, 128 * n))
    ops = tuple(ep.LaunchNode(str(i), "k", (1, 1, 1), (1, 1, 1), 0,
                              (ep.BufferBinding(0, 1, stride * i, ep.AccessMode.WRITE, 4),))
                for i in range(n))
    epoch = ep.EpochStep(0, True, ep.BarrierKind.NONE, (), ops)
    plan = ep.build_execution_plan(1, slots, (epoch,), (ep.KernelArtifactRef("k", "k", "k"),),
                                   rcb_slot=0, out_slot=0)
    epoch, = plan.epochs
    assert epoch.concurrent and len(epoch.ops) == n
    return plan


def test_execution_plan_false_sharing_control():
    plan = _concurrent_writers(2, stride=4)
    with pytest.raises(VerificationError, match="concurrent writes share a cache line on scratch"):
        ep._check_cache_lines(plan, plan.epochs[0], 128)
    error, = check_execution_plan_line_aliasing(plan, cache_line_bytes=128)
    assert error.code == "cache_line_false_sharing"


@pytest.mark.parametrize("checker", ["native", "algebra"])
def test_execution_plan_cache_lines(checker):
    def prepare(n):
        # Distinct lines force a pairwise checker to examine every prior
        # writer in the same slot without early exit.
        plan = _concurrent_writers(n)
        if checker == "native":
            return partial(ep._check_cache_lines, plan, plan.epochs[0], 128)
        return partial(check_execution_plan_line_aliasing, plan, cache_line_bytes=128)

    def check(n, errors):
        assert not errors

    _gate(f"{checker} concurrent writers", 32, prepare, check)


def test_coherence_nested_writes_and_line_neighbors(fabric):
    def visit(name, offset, size, *, read=False):
        span = SlotSlice(0, "episode_rw", offset, size)
        return tl.TimelineNode(name, 0, "gpu", name, "q", "cb", 0, slot_slices=(span,),
                               write_slices=() if read else (span,), is_concurrent_epoch=True)

    graph = tl.TimelineGraph((
        visit("inner", 512, 16), visit("reader", 516, 8, read=True),
        visit("outer", 0, 528), visit("neighbor", 528, 8), visit("next_line", 640, 8),
    ))
    errors = check_timeline_coherence(graph, fabric)
    assert [(e.code, e.node_or_scope, e.detail.split()[-1]) for e in errors] == [
        ("concurrent_write_race", "outer", "inner"),
        ("cache_line_false_sharing", "neighbor", "inner"),
        ("cache_line_false_sharing", "neighbor", "outer"),
        ("concurrent_read_write_race", "reader", "inner"),
        ("concurrent_read_write_race", "reader", "outer"),
    ]


@pytest.mark.parametrize("plan", [False, True], ids=["resident-bytes", "plan"])
def test_sku_layers(plan):
    profile = REFERENCE_TARGET_PROFILES[TARGET]

    def prepare(n):
        model = llama3_8b(layers=n)
        if plan:
            return partial(sku_planner.plan_model_on_sku, profile, model)
        return partial(sku_planner.estimate_model_resident_bytes, model)

    def check(n, result):
        model = llama3_8b(layers=n)
        weights = sum(2 * prod(w.shape) for pack in model.weight_packs for w in pack.weights
                      if w.tied_to is None)
        state = sum(slot.nbytes for slot in model.state_slots)
        assert len(model.state_slots) == n and weights > 0 and state > 0
        if plan:
            assert result.peak_ram_bytes == weights + state + result.scratch_bytes
        else:
            assert result == (weights, state)

    _gate("plan SKU" if plan else "resident bytes", 8, prepare, check)


@pytest.fixture(scope="module")
def surface():
    return CostSurface.from_models(TARGET, {"dense": llama3_8b(layers=1, codec="q4_g64")},
                                   runtime="m4_direct")


@pytest.mark.parametrize("dispatch", [False, True], ids=["arrival", "dispatch"])
def test_scheduler(surface, dispatch):
    def prepare(n):
        scheduler = DynamicHeterogeneousScheduler(surface)
        jobs = [Job(str(i), "dense", SLAConfig(), SpecCurve(.9), 0., 0, 0, 1024, 128)
                for i in range(n)]

        def arrive():
            for job in jobs:
                scheduler.on_job_arrival(job, 0.)
            return scheduler

        if dispatch:
            arrive()
            return lambda: (scheduler, scheduler.select_next_step(0.))
        return arrive

    def check(n, result):
        if dispatch:
            scheduler, decision = result
            assert decision.decode_job_ids
            assert {j.job_id for c in scheduler._candidates.values() for j in c.jobs} == set(scheduler.jobs)
        else:
            scheduler = result
        assert len(scheduler.jobs) == n

    _gate("dispatch ready jobs" if dispatch else "arrival burst", 32, prepare, check,
          stateful=True)


def test_scheduler_completion_burst(surface):
    class CountingScheduler(DynamicHeterogeneousScheduler):
        prices = 0

        def _prepare(self, *args, **kwargs):
            self.prices += 1
            return super()._prepare(*args, **kwargs)

    def prepare(n):
        # Every dispatch drains a full cohort. Repricing all unchanged peers
        # on each commit would prepare B(B+1)/2 plans for B cohorts.
        scheduler = CountingScheduler(surface)
        for i in range(n):
            scheduler.on_job_arrival(Job(str(i), "dense", SLAConfig(), SpecCurve(.9),
                                         0., 0, 0, 1024, 1), 0.)

        def drain():
            now = 0.
            for _ in range(n // 16):
                step = scheduler.select_next_step(now)
                receipt = StepReceipt(step.predicted_step_ms, dict.fromkeys(step.decode_job_ids, 1),
                                      {}, dispatch_id=step.dispatch_id)
                now += receipt.actual_ms
                scheduler.commit_step(step, receipt, now)
            return scheduler

        return drain

    def check(n, scheduler):
        assert not scheduler.jobs
        assert n // 16 <= scheduler.prices <= 2 * (n // 16)

    _gate("completion burst", 32, prepare, check, stateful=True)


def test_causal_slice_layers():
    from selkie.dsl import ObservableContract
    from selkie.lower.causal_slice import specialize_causal_slice

    contract = ObservableContract("prefill_for_decode", 2048, finite_scope="declared")

    def prepare(n):
        return partial(specialize_causal_slice, llama3_8b(layers=n), contract)

    def check(n, plan):
        assert len(plan.windows) >= n
        assert any(w.mask == contract.tail(1) for w in plan.windows)
        assert plan.barriers and plan.zero_verify

    _gate("causal slice", 4, prepare, check)


@pytest.mark.parametrize("shape", ("fan-in", "fan-out", "wide"))
def test_dominating_fence_scaling(fabric, shape):
    from selkie.lower import execution_plan as ep

    def prepare(n):
        writers = 1 if shape == "fan-out" else n
        readers = 1 if shape == "fan-in" else n
        slots = [ep.BufferSlot(0, "control", ep.StorageClass.CTRL_IO, 256)]
        slots.extend(ep.BufferSlot(i + 1, f"x{i}", ep.StorageClass.SCRATCH_TEMP, 128)
                     for i in range(writers))

        def wave(index, width, access):
            ops = tuple(ep.LaunchNode(
                f"wave{index}.{i}", "k", (1, 1, 1), (1, 1, 1), 0,
                (ep.BufferBinding(0, 1 + i % writers, 0, access, 128),), uses_rcb=False,
            ) for i in range(width))
            return ep.EpochStep(index, width > 1, ep.BarrierKind.NONE, (), ops)

        # Two independent consumer waves inherit one producer fence.
        waves = (wave(0, writers, ep.AccessMode.WRITE), wave(1, readers, ep.AccessMode.READ),
                 wave(2, readers, ep.AccessMode.READ))
        plan = ep.build_execution_plan(1, slots, waves, (ep.KernelArtifactRef("k", "k", "k"),),
                                       rcb_slot=0, out_slot=0)
        return partial(tl.lift_execution_plan, plan)

    def check(n, graph):
        assert not check_timeline_coherence(graph, fabric)
        writers = 1 if shape == "fan-out" else n
        readers = 1 if shape == "fan-in" else n
        assert len(graph.edges) == (writers if writers > 1 else 0) + 2 * readers
        assert sum(node.is_fence for node in graph.nodes) == int(writers > 1)
        assert not any(e.src_op.startswith("wave1.") for e in graph.edges)
        report = tl.evaluate_timeline(graph, fabric)
        assert report.dram_bytes_total == (writers + 2 * readers) * 128
        assert len(report.lane_finish_us) == n

    _gate("execution fence " + shape, 16, prepare, check)


def _pdl_plan(size, waves):
    from selkie.lower import execution_plan as ep

    slots = (ep.BufferSlot(0, "control", ep.StorageClass.CTRL_IO, 256),
             ep.BufferSlot(1, "shared", ep.StorageClass.SCRATCH_TEMP, size))
    epochs = []
    for i, (barrier, bindings) in enumerate(waves):
        op = ep.LaunchNode(
            f"op{i}", "k", (1, 1, 1), (1, 1, 1), 0,
            tuple(ep.BufferBinding(j, 1, lo, access, length)
                  for j, (access, lo, length) in enumerate(bindings)), pdl_overlap=True,
        )
        epochs.append(ep.EpochStep(i, False, barrier, (), (op,)))
    return ep.build_execution_plan(1, slots, epochs, (ep.KernelArtifactRef("k", "k", "k"),),
                                   rcb_slot=0, out_slot=0, auto_barriers=False)


@pytest.mark.parametrize("shared_read", [True, False], ids=["read-only", "disjoint"])
def test_pdl_history_scaling(shared_read):
    from selkie.lower.execution_plan import AccessMode, BarrierKind

    def prepare(n):
        def bindings(i):
            if shared_read:
                return ((AccessMode.READ, 0, 128),)
            return ((AccessMode.WRITE if i % 2 else AccessMode.READ, 128 * i, 128),)

        waves = ((BarrierKind.PDL_OVERLAP if i else BarrierKind.NONE, bindings(i))
                 for i in range(n))
        return partial(tl.lift_execution_plan, _pdl_plan(128 * n, waves))

    def check(n, graph):
        assert len(graph.nodes) == n
        assert all(node.uses_pdl for node in graph.nodes)
        assert not graph.edges

    _gate("PDL shared reads" if shared_read else "PDL disjoint ranges", 64, prepare, check)


def test_pdl_history_tracks_overlapping_producers():
    from selkie.lower.execution_plan import AccessMode, BarrierKind

    read, write = AccessMode.READ, AccessMode.WRITE
    pdl = BarrierKind.PDL_OVERLAP
    plan = _pdl_plan(512, (
        (BarrierKind.NONE, ((read, 128, 128),)),
        (pdl, ((read, 256, 128),)),
        (pdl, ((write, 64, 128), (write, 192, 64))),
        (pdl, ((read, 96, 128),)),
        (pdl, ((write, 192, 128),)),
        (BarrierKind.DEVICE_RAW, ((write, 64, 256),)),
        (pdl, ((read, 128, 128),)),
    ))
    graph = tl.lift_execution_plan(plan)
    assert sorted((e.src_op, e.dst_op) for e in graph.edges if e.kind == "pdl") == [
        ("op0", "op2"), ("op0", "op4"), ("op1", "op4"), ("op2", "op3"),
        ("op2", "op4"), ("op3", "op4"), ("op5", "op6"),
    ]


def test_fragmented_window_scaling():
    from selkie.backends.metal4.causal_slice_lower import lower_metal4_work_window
    from selkie.dsl import WorkWindow

    def prepare(n):
        alternating = ((1 << (2 * n)) - 1) // 3
        return partial(lower_metal4_work_window, WorkWindow("rows", 0, 2*n, alternating),
                       col_off=64, col_w=65)

    def check(n, dispatches):
        assert len(dispatches) == n
        assert all((d.window.lo, d.window.hi, d.grid) == (2*i, 2*i+1, (2, 1, 1))
                   for i, d in enumerate(dispatches))

    _gate("fragmented window", 32, prepare, check)


def test_execution_pruning_scaling():
    from selkie.lower.execution_plan import apply_causal_slice_to_plan
    from selkie.tests.test_causal_backends import _pruning_case

    def prepare(n):
        plan, sliced, emitter = _pruning_case(n=n)
        return partial(apply_causal_slice_to_plan, plan, sliced, _reconstruct=emitter)

    def check(n, plan):
        assert len(plan.epochs) == n + 2
        assert plan.wipe_slots

    _gate("prune execution tape", 16, prepare, check)


def test_deleted_intervals_scaling():
    from selkie.lower.execution_plan import BufferEffects, _check_deleted_writes

    def prepare(n):
        actions = []
        for deleted, reading, offset in ((True, False, 0), (False, True, 64),
                                         (False, False, 0), (False, True, 0)):
            for i in range(n):
                access = BufferEffects()
                lo = 128 * i + offset
                (access.reads if reading else access.writes)[2] = [(lo, lo + 64)]
                actions.append((deleted, access))
        return partial(_check_deleted_writes, actions)

    def check(n, result):
        assert result is None

    _gate("prune one fragmented slot", 64, prepare, check)


def test_partial_overwrite_pruning_scaling():
    from selkie.lower.execution_plan import BufferEffects, _check_deleted_writes

    def prepare(n):
        actions = []
        for deleted, reading, lo, hi in ((True, False, 0, 128), (False, False, 17, 100),
                                         (False, True, 24, 85)):
            for i in reversed(range(n)):
                access = BufferEffects()
                (access.reads if reading else access.writes)[2] = [(256 * i + lo, 256 * i + hi)]
                actions.append((deleted, access))
        return partial(_check_deleted_writes, actions)

    def check(n, result):
        assert result is None

    _gate("retire partial staging writes", 16, prepare, check)


def test_algebraic_exposure_scaling():
    from selkie.dsl import AlgebraicExposurePolicy, ObservableContract
    from selkie.lower.algebraic_exposure import expose_algebraic_dead_work
    from selkie.lower.causal_slice import specialize_causal_slice
    from selkie.models import qwen4_35b_a3b
    from selkie.verifier import verify_algebraic_exposure_soundness

    contract = ObservableContract("prefill_for_decode", 2048, finite_scope="declared")
    policy = AlgebraicExposurePolicy(stage=2, chain_only=True, indexed_loads=True)

    def prepare(n):
        spec = qwen4_35b_a3b(layers=n, max_len=2049)

        def run():
            sliced = specialize_causal_slice(spec, contract)
            exposure = expose_algebraic_dead_work(spec, sliced, policy)
            return verify_algebraic_exposure_soundness(spec, sliced, contract, exposure)

        return run

    def check(n, credits):
        assert {w.rule_id.value for w, _ in credits} == {
            "B.broadcast", "C.final_state", "C.pending_view", "G.index_budget", "G.index_view",
        }

    _gate("algebraic exposure", 5, prepare, check)


def test_relative_lag_scaling():
    from selkie.dsl import AlgebraicExposurePolicy, ObservableContract
    from selkie.lower.algebraic_exposure import expose_algebraic_dead_work
    from selkie.lower.causal_slice import specialize_causal_slice
    from selkie.models import sparse_decoder
    from selkie.verifier import verify_algebraic_exposure_soundness

    policy = AlgebraicExposurePolicy(stage=2, chain_only=True, tile=1)

    def prepare(n):
        spec = stencil_block(max_len=n + 1, layers=4)
        weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
        # Scale relative-lag width alongside sequence length to verify O(n) word scan.
        rel_heads = {}
        rel_weights = set()
        for op in spec.ops:
            if op.op.value == "PositionalEncode" and dict(op.attrs)["mode"] == "rel_proj":
                old_w = weights[op.weights[0]].shape[0]
                rel_heads[op.op_id] = op.outputs[0].shape[-1] // old_w
                rel_weights.add(op.weights[0])
        new_packs = tuple(
            replace(pack, weights=tuple(
                replace(w, shape=(n, w.shape[1])) if w.name in rel_weights else w
                for w in pack.weights
            ))
            for pack in spec.weight_packs
        )
        new_visits = tuple(
            replace(v, ops=tuple(
                replace(op, outputs=(replace(op.outputs[0], shape=(1, spec.max_verify_m, rel_heads[op.op_id] * n), strides=()),))
                if op.op_id in rel_heads else op
                for op in v.ops
            ))
            for v in spec.visits
        )
        scaled = replace(spec, weight_packs=new_packs, visits=new_visits)
        contract = ObservableContract("prefill_for_decode", n, finite_scope="declared")
        sliced = specialize_causal_slice(scaled, contract)

        def run():
            exposure = expose_algebraic_dead_work(scaled, sliced, policy)
            return verify_algebraic_exposure_soundness(scaled, sliced, contract, exposure)

        return run

    def check(n, credits):
        assert sum(w.rule_id.value == "D.relative_lags" for w, _ in credits) >= 4

    _gate("relative lag growing window", 512, prepare, check)
