"""Portable M5 Ultra timeline, admission, dispatch and Stage-1 replay checks."""
from dataclasses import replace
from itertools import permutations
import json
import os
from pathlib import Path
from statistics import fmean, median
import subprocess
import sys
from typing import NamedTuple

import pytest

from selkie.algebra.resource_fabric import (
    ArbitrationProfile, EngineNode, MemoryTier, ResourceFabricGraph, Scope, SharedBus,
    ane_fp16_memory_expansion, iosurface_us, m5u_wave47_calibration,
)
from selkie.algebra.timeline import SyncEdge, TimelineGraph, TimelineNode, evaluate_timeline
from selkie.lower.unison_schedule import (
    DispatchPolicy, EngineRole, PlacementKind, UnisonBranch, UnisonHandoff, UnisonSchedule,
    UnisonVerificationError, admit_unison, evaluate_unison_plan, select_metal4_dispatch_kind,
    select_unison_schedule, verify_unison_schedule,
)


CAL = m5u_wave47_calibration()
COST = {p.protocol: p for p in CAL.protocol_costs}
GPU, CPU, ANE = (r.value for r in EngineRole)
BASE = ResourceFabricGraph(
    "test", (MemoryTier("dram", 0, "main", "device_main", 2**38, 2**38, 800., 800., 800.),),
    tuple(EngineNode(name, kind, lanes, cores, False, Scope.DEVICE, Scope.NONE)
          for name, kind, lanes, cores in ((GPU, "gpu", 1, 80), (CPU, "pool", 1, 36),
                                            (ANE, "chain", 2, 16))),
    SharedBus("legacy", 465., marginal_conc_kappa=.5, bw_concurrency_cap=.8),
)
FAB = BASE.with_calibration(CAL)


def visit(engine, us, name="", **kw):
    label = name or engine
    return TimelineNode(label, 0, engine, label, label, label, 0, us, **kw)


def run(*nodes, edges=(), fabric=FAB):
    return evaluate_timeline(TimelineGraph(nodes, edges), fabric)


def branch(engine, name="", **kw):
    name = name or engine
    return replace(UnisonBranch(name, (name,), FAB.engine(engine), EngineRole(engine),
                                name, name, 0, 1000.), **kw)


def plan(*branches, **kw):
    return UnisonSchedule("wave47", "M5 Ultra", branches, **{
        "handoffs": (), "baseline_us": 2000., "zero_handoff_makespan_us": 1000.,
        "replay_us": 1000., "placement": PlacementKind.COARSE_INDEPENDENT,
    } | kw)


def hop(src, dst, protocol, **kw):
    return replace(UnisonHandoff(
        src.branch_id + dst.branch_id, src.branch_id, dst.branch_id,
        src.engine.engine_id, dst.engine.engine_id, src.queue_id, dst.queue_id,
        src.cmdbuf_id, dst.cmdbuf_id, src.branch_id, 1, 0, 1, gpu_to_cpu_atomic_word=True,
        uses_wait_for_event_acquire=True, protocol=protocol,
    ), **kw)


def test_overlay_and_continuous_contenders():
    assert BASE.bus.cap_gbs == 465. and FAB.bus.effective_cap_gbs == 836.9
    assert [e.peak_read_gbs for e in FAB.engines] == [800., 427.7, 305.]
    assert FAB.engine(CPU).max_homogeneous_cores == 12
    for rate in (7.3, 427.7):
        cpu = visit(CPU, 200., workers=12, dram_bytes=round(rate * 200000))
        gpu = visit(GPU, 100., exec_regime="bf16_dense")
        stretch = dict(run(gpu, cpu).lane_finish_us)[GPU] / 100.
        assert stretch == pytest.approx(1.03)
    gpu = visit(GPU, 100., exec_regime="q4_affine", dram_bytes=20_000_000)
    lanes = [visit(ANE, 200., name, program_id=name, dram_bytes=9_780_000)
             for name in ("a", "b")]
    stretch = dict(run(gpu, cpu, *lanes).lane_finish_us)[GPU] / 100.
    assert 0.98 <= stretch <= 1.03
    assert stretch == pytest.approx(1.005 * 1.02)


@pytest.mark.parametrize("traffic", [0, 10_000_000])
def test_arbitration_changes_only_overlapping_progress(traffic):
    gpu = visit(GPU, 100., exec_regime="bf16_dense", shape_bucket=16, dram_bytes=traffic)
    cpu = visit(CPU, 31., workers=12)
    # A separate timer releases the CPU after 20 us of unaffected GPU work.
    clock = visit(GPU, 20., "delay")
    edge = SyncEdge("delay", CPU, Scope.DEVICE)
    report = run(gpu, clock, cpu, edges=(edge,))
    finish = 100. + 31. - 31. / 1.03
    assert dict(report.lane_finish_us) == pytest.approx({"delay": 20., CPU: 51., GPU: finish})
    profile = ArbitrationProfile("bf16_dense", "cpu_super", 16, 12, 2., "test")
    calibrated = BASE.with_calibration(replace(CAL, arbitration_profiles=(profile,)))
    assert run(gpu, cpu, fabric=calibrated).makespan_us == pytest.approx(115.5)
    assert run(replace(gpu, shape_bucket=17), cpu, fabric=calibrated).makespan_us == pytest.approx(finish)
    tied = run(gpu, replace(cpu, solo_compute_us=103.))
    assert dict(tied.lane_finish_us) == {CPU: 103., GPU: 103.}


def test_water_fill_uses_effective_demands_and_one_port_per_engine():
    # 412 / 1.03 = 400 GB/s, so both engines fit. Applying a bandwidth
    # penalty to the raw 412 + 427.7 before arbitration would double charge.
    g = visit(GPU, 100., exec_regime="bf16_dense", dram_bytes=41_200_000)
    c = visit(CPU, 200., dram_bytes=85_540_000)
    assert dict(run(g, c).lane_finish_us)[GPU] == pytest.approx(103.)
    q = visit(GPU, 100., "q", exec_regime="q4_affine", dram_bytes=80_000_000)
    assert run(g, q).makespan_us == pytest.approx(151.5)


def test_unit_arbitration_exact_replay():
    neutral = replace(CAL, alpha_cpu=(), alpha_ane=0.)
    graph = BASE.with_calibration(neutral)
    nodes = (visit(CPU, 19., workers=12, dram_bytes=5_000_000),
             visit(GPU, 45., exec_regime="bf16_dense", dram_bytes=36_000_000),
             visit(ANE, 70.), visit(GPU, 13., "clock", exec_regime="q4_affine"))
    assert run(*nodes, fabric=graph) == run(*nodes, fabric=replace(graph, calibration=None))


def test_exact_profile_does_not_leak_to_other_contenders_or_shapes():
    override = ArbitrationProfile("bf16_dense", "stream", 0, 12, 1., "unit profile")
    graph = BASE.with_calibration(replace(CAL, arbitration_profiles=(override,)))
    g = visit(GPU, 100., exec_regime="bf16_dense")
    c = visit(CPU, 200., workers=12, workload_class="stream")
    assert run(g, c, fabric=graph) == run(g, c, fabric=replace(graph, calibration=None))
    for a, b in ((g, replace(c, workload_class="other")), (replace(g, shape_bucket=1), c)):
        assert dict(run(a, b, fabric=graph).lane_finish_us)[GPU] == pytest.approx(103.)


@pytest.mark.parametrize("workers,gbs", [(12, 427.67), (24, 384.12), (36, 155.03)])
def test_super_core_cap_and_counterfactual_spin_pool(workers, gbs):
    v = visit(CPU, 0., is_spin_pool=True, workers=workers, dram_bytes=10**9)
    assert 1e6 / run(v).makespan_us == pytest.approx(gbs)
    b = branch(CPU, workers=workers)
    if workers == 12:
        assert verify_unison_schedule(plan(b)).passed
    else:
        with pytest.raises(UnisonVerificationError, match="H_SUPER_CORE_CAP"):
            verify_unison_schedule(plan(b))
        assert 1e6 / run(v, fabric=replace(FAB, calibration=None)).makespan_us == pytest.approx(427.7/4)


def test_cap_checks_instances_and_legacy_specs():
    b = replace(branch(CPU), engine=replace(BASE.engine(CPU), instances=2, cores_each=7))
    with pytest.raises(UnisonVerificationError, match="H_SUPER_CORE_CAP"):
        verify_unison_schedule(plan(b))
    assert verify_unison_schedule(replace(plan(b), target_arch="other", calibration=None,
                                          schedule_digest="")).passed
    assert verify_unison_schedule(plan(replace(b, engine=replace(b.engine, cores_each=0)))).passed


def test_ane_mutex_two_lanes_and_copy_units():
    a = visit(ANE, 612., "a", program_id="P", payload_bytes=180000)
    b = visit(ANE, 612., "b", program_id="P", payload_bytes=180000)
    assert run(a).makespan_us == 612.
    assert run(a, b).makespan_us == 1224.
    b = replace(b, program_id="P2")
    assert run(a, b).makespan_us == pytest.approx(612 * 2 / 1.847 + 3.1)
    short = replace(b, solo_compute_us=100.)
    assert run(a, short).makespan_us == pytest.approx(100 * 2 / 1.847 + 512 + 3.1)
    assert iosurface_us(0) == 2.1 and iosurface_us(10**8) == 28.6
    assert ane_fp16_memory_expansion() == pytest.approx(3.56, abs=.005)
    assert ane_fp16_memory_expansion(2) == pytest.approx(7.11, abs=.005)


def test_ane_capacity_and_mutex_preserve_lane_drain():
    # When the first wave drains, the second C waits on firmware. D should
    # still take the free lane. No wave runs three programs at once.
    nodes = [visit(ANE, 100., str(i), program_id=p, payload_bytes=0)
             for i, p in enumerate("ABCCD")]
    wave = 200 / 1.847
    done = dict(run(*nodes).lane_finish_us)
    assert done == pytest.approx({"0": wave, "1": wave, "2": 2*wave,
                                  "3": 2*wave + 100, "4": 2*wave})


@pytest.mark.parametrize("change", [
    dict(program_id=""), dict(program_id="p"), dict(spatial_width=31), dict(spatial_width=0),
    dict(weight_dtype="bf16"), dict(weight_dtype=""),
])
def test_dual_lane_verifier(change):
    a = branch(ANE, "a", program_id="p", spatial_width=32, weight_dtype="fp16")
    b = branch(ANE, "b", program_id="q", spatial_width=32, weight_dtype="fp16")
    assert verify_unison_schedule(plan(a, b)).passed
    with pytest.raises(UnisonVerificationError, match="dual ANE"):
        verify_unison_schedule(plan(a, replace(b, **change)))


def test_protocol_overlay_once_per_transaction_and_digest():
    assert [p.median_us for p in CAL.protocol_costs] == [1.23, 162.5, 147.4, 342.4, 388.]
    assert COST["listener_rt"].max_us == pytest.approx(6157.958)
    g, c, tail = branch(GPU), branch(CPU), branch(GPU, "tail")
    for p in CAL.protocol_costs[1:]:
        a, b = (g, c) if p.src == GPU else (c, g)
        h = hop(a, b, p.protocol, cadence="epoch")
        s = plan(a, b, handoffs=(h,), n_amort=4)
        real, report = evaluate_unison_plan(s, FAB, link_latencies_us={h.handoff_id: 7.})
        _, cached = select_unison_schedule([s], baseline_us=2000.)
        assert real.handoff_us == report.handoff_overhead_us == cached.handoff_us == p.median_us / 4
    edges = (hop(g, c, "shared_event_rt", transaction_id="bridge", handoff_bytes=10**7,
                 cast_or_copy=True), hop(c, tail, "shared_event_rt", transaction_id="bridge",
                                         signal_order=2))
    s = plan(g, c, tail, handoffs=edges)
    result, report = evaluate_unison_plan(s, FAB)
    assert result.h_crit == 1 and report.handoff_overhead_us == 342.4
    for changes in (dict(calibration=replace(CAL, alpha_ane=.5)), dict(n_amort=2),
                    dict(branches=(replace(g, exec_regime="q4_affine"), c, tail)),
                    dict(handoffs=(replace(edges[0], cadence="epoch"), edges[1]))):
        assert not verify_unison_schedule(replace(s, **changes), strict=False).passed


def test_no_implicit_crossing():
    g = branch(GPU)
    c = branch(CPU, predecessors=(GPU,))
    for edges in ((), (hop(c, g, "shared_event_1way"),)):
        with pytest.raises(UnisonVerificationError, match="explicit handoff"):
            verify_unison_schedule(plan(g, c, handoffs=edges))
    h = hop(g, c, "host_cb_sync")
    assert verify_unison_schedule(plan(g, c, handoffs=(h,))).passed
    with pytest.raises(UnisonVerificationError, match="atomic_uint"):
        verify_unison_schedule(plan(g, c, handoffs=(replace(h, gpu_to_cpu_atomic_word=False),)))
    with pytest.raises(UnisonVerificationError, match="barrier"):
        verify_unison_schedule(plan(g, c, handoffs=(replace(h, protocol="direct_m4_barrier"),)))
    missing = plan(g, c, handoffs=(replace(h, protocol="unknown"),))
    with pytest.raises(ValueError, match="missing directed"):
        evaluate_unison_plan(missing, FAB)
    assert select_unison_schedule((missing,), baseline_us=2000.)[0] is None


def test_branch_workers_and_epoch_hops_reach_the_simulator():
    g = branch(GPU, exec_regime="bf16_dense", solo_us=100.)
    c = replace(branch(CPU), engine=replace(FAB.engine(CPU), cores_each=6))
    tail = branch(GPU, "tail", solo_us=0.)
    h = hop(c, tail, "shared_event_1way", cadence="epoch", hops=2)
    s = plan(g, c, tail, handoffs=(h,), n_amort=8)
    result, report = evaluate_unison_plan(s, FAB)
    assert report.max_stretch == pytest.approx(1.015)
    assert (result.h_crit, result.h_epoch) == (0, 2)
    assert result.handoff_us == report.handoff_overhead_us == 2 * 147.4 / 8
    assert result.required_overlap_us == 2 * result.handoff_us
    assert result.admitted


@pytest.mark.parametrize("third", [95., 96.])
@pytest.mark.parametrize("partner", [GPU, CPU])
def test_select_against_fastest_valid_pair(third, partner):
    g, c = branch(GPU), branch(CPU)
    a = branch(ANE, program_id="p", spatial_width=64, weight_dtype="fp16")
    fast = plan(branch(partner), a, replay_us=100.)
    slow = plan(g, c, replay_us=110.)
    triple = plan(g, c, a, replay_us=third)
    for candidates in permutations((triple, slow, fast)):
        winner, result = select_unison_schedule(candidates, baseline_us=200.)
        assert winner is (triple if third == 95 else fast)
        assert result.admitted


def test_tail_guard_and_inclusive_margin():
    def check(baseline, count, overlap=5000.):
        return admit_unison([overlap + 100.], 100., [147.4] * count, 500., baseline,
                            h_crit=count, n_amort=10)
    assert not check(684.79, 1).admitted
    assert not check(9000., 3).admitted
    assert check(684.8, 2).admitted
    assert not check(9000., 1, 899.79).admitted
    assert check(9000., 1, 899.8).admitted
    assert not admit_unison([500., 500., 500.], 500., (), 500., 1500., num_engines=3,
                            two_engine_replay_us=1000., placement=PlacementKind.INTRA_LAYER_N).admitted


def test_dispatch_policy():
    choose = select_metal4_dispatch_kind
    siblings = dict(static=True, ops=16, disjoint_writes=True)
    for dependency in ("RAW", "WAR", "unknown", ""):
        assert choose(dependency=dependency, **siblings) == DispatchPolicy.DIRECT_M4_BARRIER
    assert choose(dependency="independent", **siblings) == DispatchPolicy.CPU_ICB_SIBLINGS
    for change in (dict(intra_barriers=1), dict(ops=15), dict(aliasing_known=False)):
        assert choose(dependency="independent", **(siblings | change)) == DispatchPolicy.DIRECT_M4_BARRIER
    for k in (1, 4, 8, 16, 17):
        assert (choose(k=k, device_owned_state=True) == DispatchPolicy.DIRECT_UNROLLED_K) == (4 <= k <= 16)
    for batch, m in ((1, 16), (8, 1), (7, 15)):
        assert (choose(batch=batch, m=m, device_bounded_sparse=True)
                == DispatchPolicy.INDIRECT_DISPATCH) == (batch >= 8 or m >= 16)


def test_no_framework_imports():
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in ('torch', 'mlx'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from selkie.algebra import resource_fabric, timeline
from selkie.lower import unison_schedule, execution_ir, execution_plan, hw_solver
assert not any(k.split('.')[0] in ('torch', 'mlx') for k in sys.modules)
"""], check=True)


# Stage-1 vectors use µs, bytes and GB/s. The solo component measurements are
# inputs. Concurrent wall is used only for scoring and observed admission.
ROOT = Path(os.environ.get("SELKIE_WAVE47_RECEIPTS", Path.home() / ".gemini/antigravity/brain"
                           / "7e7c087c-aebc-4039-9ee9-a6f2468fc0ae/scratch/wave47_whole_m5_pareto"))
CATEGORIES = ("bus", "split", "moe", "pipeline")
# Replay the original clock ramp and pre-vectorization ANE scrub only here.
STAGE1_CAL = replace(CAL, alpha_cpu=(("bf16_dense", 0.55), ("q4_affine", 0.004)),
                     dual_ane_speedup=1.43)
STAGE1_FAB = BASE.with_calibration(STAGE1_CAL)


class Workload(NamedTuple):
    m: int
    bf16: int
    workers: int
    gpu_bytes: int
    cpu_bytes: int
    ane_bytes: int
    device: float
    gpu: float
    cpu: float
    ane: float
    wall: float
    baseline: float
    pair: float
    partner_m: int
    observed_device: float
    observed_host: float


def _workload_vectors(receipt):
    samples = receipt["timing_samples"]
    seen = set()
    for r in receipt["solo"]:
        engine, = r["solo_samples"]
        solo = samples[str(r["sample"])][engine + "_ms"] * 1000
        # The stream sweep and multi-request ANE rows have independent inputs.
        if r["engine"] == "cpu_stream_read":
            pred = run(visit(CPU, 0., workers=r["workers"], is_spin_pool=True,
                             dram_bytes=r["effective_bytes"])).makespan_us
        elif r.get("ane_lanes") == 2:
            single = next(p for p in receipt["solo"] if p.get("ane_program") == r["ane_program"]
                          and p["ane_lanes"] == 1)
            pred = run(*(visit(ANE, single["ms"] * 1000, lane, payload_bytes=0,
                               program_id="same" if r["shared_ane_program"] else lane)
                         for lane in ("a", "b")), fabric=STAGE1_FAB).makespan_us
        else:
            pred = run(visit({"cpu": CPU, "gpu": GPU, "ane": ANE}[engine], solo,
                             dram_bytes=r["effective_bytes"])).makespan_us
        assert pred == pytest.approx(r["wall_ms"] * 1000, rel=.05)
        seen.add(r["sample"])
    for category in CATEGORIES:
        for r in receipt[category]:
            seen.add(r["sample"])
            seen.update(r["solo_samples"].values())
            parts = {e: samples[str(idx)] for e, idx in r["solo_samples"].items()}
            gpu = parts["gpu"]
            m = r.get("M", r.get("B"))
            bf = int(r.get("dtype") == "bf16")
            k = 2048 if category == "moe" else 4096
            ng = r.get("N_gpu", r.get("gpu_experts", 8) * 1536)
            nc = r.get("N_cpu", r.get("cpu_experts", 0) * 1536)
            qbytes = k * (2 if bf else 4.5 / 8)
            workers = r.get("workers", 10) if "cpu" in parts else 0
            cpu = parts.get("cpu", {}).get("cpu_ms", 0) * 1000
            ane = parts.get("ane", {}).get("ane_ms", 0) * 1000
            cpu_bytes = nc * qbytes
            ane_bytes = r.get("ane_fp16_bytes", 0)
            if category == "pipeline" and cpu:
                cpu_bytes = (2048 * 1536 if m == 16 else 4096 * 12288) * 4.5 / 8
            if category == "bus" and cpu:
                workers = 36 if "36t" in r["contender"] else 12
                cpu_bytes = (r["contender_solo_gbs"] - (ane_bytes / ane / 1000 if ane else 0)) * cpu * 1000
            t = samples[str(r["sample"])]
            yield category, Workload(
                m, bf, workers, int(ng*qbytes), round(cpu_bytes), ane_bytes,
                round(1000*gpu["gpu_device_ms"], 3), round(1000*gpu["gpu_ms"], 3),
                round(cpu, 3), round(ane, 3), round(1000*r["wall_ms"], 3),
                round(1000*r.get("gpu_only_ms", 0), 3), round(1000*r.get("2e_best_ms", 0), 3),
                r.get("partner_M", 0), round(1000*t["gpu_device_ms"], 3),
                round(1000*(t["gpu_ms"] - t["gpu_device_ms"]), 3))
    assert len(seen) == receipt["measured_jobs"] == len(samples) == 549
    assert set(map(str, seen)) == samples.keys()


def _icb_vectors(receipt):
    for probe in ("probe1", "probe2", "probe3", "probe4"):
        for r in receipt[probe]:
            assert r["ok"] and r["exact_match"] and r["max_abs_err"] == r["ulps"] == 0
            if probe == "probe4":
                rt = r["mode"] == "icb_cpu_amx_icb"
                protocol = ("listener_rt" if r["listener"] else "shared_event_rt") if rt else "shared_event_1way"
                if protocol == "listener_rt":
                    assert r["handoff_us"]["max"] == pytest.approx(COST[protocol].max_us)
                yield protocol, 1, 0, 0, round(r["handoff_us"]["median"], 3)
            else:
                yield ("host_cb_sync", r["submissions"], round(r["gpu_us"]["median"], 3),
                       round(r["cpu_encode_us"]["median"], 3), round(r["host_wall_us"]["median"], 3))


def _operating_point(category, row, training):
    """Estimate the operating point from other jobs only.

    Stage 1 ran the ANE phase last. Pool device-time ratios by dtype,
    continuous vs finite work and small vs prefill shapes within one S=256
    window. Do not extrapolate to long prompts or fit tiny groups. These
    nuisance factors are replay diagnostics, never production speedup credit.
    """
    device, host, fabric = row.device, row.gpu - row.device, STAGE1_FAB
    if row.bf16 and row.workers == 10:
        # The finite 10-worker splits have a different profile from saturated
        # continuous 12-worker traffic. Pool across all other CPU-only splits.
        ratios = [r.observed_device / r.device for c, r in training
                  if c == "split" and r.bf16 and r.workers == 10 and not r.ane]
        profile = ArbitrationProfile("bf16_dense", "cpu_super", row.m, 10,
                                     max(1., median(ratios)), "other 10-worker splits")
        fabric = BASE.with_calibration(replace(STAGE1_CAL, arbitration_profiles=(profile,)))
    if row.ane and row.m <= 256:
        peers = [r for c, r in training if r.ane and r.bf16 == row.bf16
                 and (c == "bus") == (category == "bus")
                 and r.m <= 256 and (r.m <= 64) == (row.m <= 64)]
        if len(peers) >= 3:
            # Remove modeled overlap before estimating clock drift. Otherwise
            # the timeline would apply the same arbitration factor twice.
            device *= median(r.observed_device / _services(category, r, r.device, fabric)[GPU]
                             for r in peers)
            host = median(r.observed_host for r in peers)
    return device, host, fabric


def _services(category, row, device, fabric):
    regime = "bf16_dense" if row.bf16 else "q4_affine"
    nodes = [visit(GPU, device, dram_bytes=row.gpu_bytes, exec_regime=regime, shape_bucket=row.m)]
    for engine, us, size in ((CPU, row.cpu, row.cpu_bytes), (ANE, row.ane, row.ane_bytes)):
        if not us:
            continue
        if category == "bus":
            # Continuous contenders are resident through GPU completion.
            size = round(size * 100000 / us)
            us = 100000
        # Multi-request resident ANE solo already includes firmware scheduling.
        nodes.append(visit(engine, us, dram_bytes=size, workers=row.workers if engine == CPU else 0,
                           is_spin_pool=engine == CPU and category == "bus"))
    return dict(run(*nodes, fabric=fabric).lane_finish_us)


def _predict(category, row, training=None):
    # Separate GPU device progress from commit/wait. The latter is already
    # measured in the matched solo and must not incur arbitration stretch.
    device, host, fabric = row.device, row.gpu - row.device, STAGE1_FAB
    if training is not None:
        device, host, fabric = _operating_point(category, row, training)
    done = _services(category, row, device, fabric)
    done[GPU] += host
    if training is not None and row.workers > CAL.max_homogeneous_cores:
        # Counterfactual saturated pools: model host starvation as one excess
        # stream pass overlapping GPU work. These are inadmissible placements.
        extra = row.cpu_bytes / 1000 * (1 / CAL.spin_gbs(row.workers)
                                        - 1 / CAL.spin_gbs(CAL.max_homogeneous_cores))
        done[GPU] = max(done[GPU], extra)
    return done[GPU] if category == "bus" else max(done.values())


def _observed_admission(category, row):
    m, _, _, _, _, _, _, gpu, cpu, ane, wall, baseline, pair, *_ = row
    services = [x for x in (gpu, cpu, ane) if x]
    if category == "split" and len(services) == 3:
        return admit_unison(services, wall, (), wall, baseline, num_engines=3,
                            two_engine_replay_us=pair, placement=PlacementKind.INTRA_LAYER_N)
    if category == "pipeline":
        placement = PlacementKind.VERIFY_DRAFT if m == 16 else PlacementKind.COARSE_INDEPENDENT
        return admit_unison(services, wall, (), wall, gpu + cpu + ane, placement=placement)
    if category == "moe" and cpu == 0 and ane:
        return admit_unison(services, wall, (), wall, baseline, placement=PlacementKind.EXPERT_PARTITION)


def replay(workloads, icb, *, calibrate):
    errors = {category: [] for category in (*CATEGORIES, "icb")}
    triples = []
    winners = set()
    for i, (category, row) in enumerate(workloads):
        training = workloads[:i] + workloads[i+1:] if calibrate else None
        predicted = _predict(category, row, training)
        errors[category].append(abs(predicted / row.wall - 1))
        admission = _observed_admission(category, row)
        if admission is None:
            continue
        if category == "split":
            triples.append(admission.admitted)
        elif admission.admitted:
            winners.add((category, row.m, row.partner_m))
    assert len(triples) == 20 and not any(triples)
    assert {("pipeline", 256, 4), ("pipeline", 256, 32), ("pipeline", 1024, 4),
            ("pipeline", 16, 1), ("pipeline", 16, 32), ("moe", 256, 0)} <= winners
    for protocol, count, device, encode, wall in icb:
        # Device and encode are measured services. Predict the remaining
        # submission boundaries without using the measured CPU sync interval.
        predicted = device + encode + count * COST[protocol].median_us
        errors["icb"].append(abs(predicted / wall - 1))
    assert [len(v) for v in errors.values()] == [55, 138, 21, 8, 83]
    metrics = {k: 100 * fmean(v) for k, v in errors.items()}
    metrics["overall"] = 100 * fmean(e for group in errors.values() for e in group)
    print("Stage-1 wall MAPE (%)", "leave-one-out" if calibrate else "default", metrics,
          "observed coarse admissions", sorted(winners))
    return metrics

def test_stage1_replay():
    # The same vectors are scored online and offline. Check either available
    # receipt independently, including all 549 referenced timing samples.
    workloads = []
    for line in WORKLOADS.splitlines():
        if not line:
            continue
        category, *values = line.split()
        workloads.append((category, Workload(*(float(x) if "." in x else int(x) for x in values))))
    icb = []
    for line in ICB.splitlines():
        if line:
            protocol, count, *times = line.split()
            icb.append((protocol, int(count), *map(float, times)))
    for name, vectors, extract in (("s1_falsifiers", workloads, _workload_vectors),
                                   ("icb_probe", icb, _icb_vectors)):
        path = ROOT / name / "summary.json"
        if path.is_file():
            live = list(extract(json.loads(path.read_text())))
            assert live == vectors
            vectors[:] = live
    raw = replay(workloads, icb, calibrate=False)
    calibrated = replay(workloads, icb, calibrate=True)
    assert calibrated["overall"] < raw["overall"]
    assert calibrated["overall"] <= 8.


# Compact receipt projection in Workload field order. No predicted values.
WORKLOADS = """
bus 1 0 0 28311552 0 0 48.625 198.333 0 0 198.333 0 0 0 48.625 149.708
bus 1 0 12 28311552 536870912 0 48.625 198.333 1255.334 0 215.959 0 0 0 48.25 167.709
bus 1 0 12 28311552 28311552 0 48.625 198.333 475.333 0 246.458 0 0 0 48.125 198.333
bus 1 0 12 28311552 100663296 0 48.625 198.333 1013.958 0 244.167 0 0 0 48.0 196.167
bus 1 0 36 28311552 536870912 0 48.625 198.333 3463.083 0 2709.375 0 0 0 51.75 2657.625
bus 1 0 36 28311552 28311552 0 48.625 198.333 2385.167 0 294.875 0 0 0 48.875 246.0
bus 1 0 36 28311552 100663296 0 48.625 198.333 7641.292 0 215.958 0 0 0 48.292 167.666
bus 1 0 0 28311552 0 16777216 48.625 198.333 0 612.292 184.916 0 0 0 48.042 136.874
bus 1 0 0 28311552 0 83886080 48.625 198.333 0 857.917 188.334 0 0 0 48.417 139.917
bus 1 0 0 28311552 0 67108864 48.625 198.333 0 2262.208 179.542 0 0 0 48.417 131.125
bus 1 0 12 28311552 536870912 83886080 48.625 198.333 1255.334 857.917 223.125 0 0 0 48.083 175.042
bus 16 0 0 28311552 0 0 567.125 721.958 0 0 721.958 0 0 0 567.125 154.833
bus 16 0 12 28311552 536870912 0 567.125 721.958 1255.334 0 745.833 0 0 0 569.292 176.541
bus 16 0 12 28311552 28311552 0 567.125 721.958 3894.25 0 511.542 0 0 0 365.333 146.209
bus 16 0 12 28311552 100663296 0 567.125 721.958 1039.125 0 543.375 0 0 0 365.5 177.875
bus 16 0 36 28311552 536870912 0 567.125 721.958 3463.083 0 3532.333 0 0 0 431.917 3100.416
bus 16 0 36 28311552 28311552 0 567.125 721.958 6720.25 0 4825.334 0 0 0 568.667 4256.667
bus 16 0 36 28311552 100663296 0 567.125 721.958 3987.291 0 747.334 0 0 0 568.167 179.167
bus 16 0 0 28311552 0 16777216 567.125 721.958 0 612.292 699.083 0 0 0 567.5 131.583
bus 16 0 0 28311552 0 83886080 567.125 721.958 0 857.917 711.5 0 0 0 566.792 144.708
bus 16 0 0 28311552 0 67108864 567.125 721.958 0 2262.208 586.0 0 0 0 453.833 132.167
bus 16 0 12 28311552 536870912 83886080 567.125 721.958 1255.334 857.917 626.791 0 0 0 451.0 175.791
bus 256 0 0 28311552 0 0 1342.625 1501.0 0 0 1501.0 0 0 0 1342.625 158.375
bus 256 0 12 28311552 536870912 0 1342.625 1501.0 1255.334 0 1576.041 0 0 0 1335.792 240.249
bus 256 0 12 28311552 28311552 0 1342.625 1501.0 22067.0 0 1552.583 0 0 0 1339.292 213.291
bus 256 0 12 28311552 100663296 0 1342.625 1501.0 7023.0 0 1538.625 0 0 0 1339.625 199.0
bus 256 0 36 28311552 536870912 0 1342.625 1501.0 3463.083 0 5673.833 0 0 0 1350.375 4323.458
bus 256 0 36 28311552 28311552 0 1342.625 1501.0 13551.917 0 4162.875 0 0 0 1330.917 2831.958
bus 256 0 36 28311552 100663296 0 1342.625 1501.0 9451.333 0 3922.25 0 0 0 1327.875 2594.375
bus 256 0 0 28311552 0 16777216 1342.625 1501.0 0 612.292 1316.875 0 0 0 1128.167 188.708
bus 256 0 0 28311552 0 83886080 1342.625 1501.0 0 857.917 698.542 0 0 0 567.75 130.792
bus 256 0 0 28311552 0 67108864 1342.625 1501.0 0 2262.208 731.958 0 0 0 562.5 169.458
bus 256 0 12 28311552 536870912 83886080 1342.625 1501.0 1255.334 857.917 726.25 0 0 0 565.042 161.208
bus 16 1 0 100663296 0 0 425.5 598.416 0 0 598.416 0 0 0 425.5 172.916
bus 16 1 12 100663296 536870912 0 425.5 598.416 1255.334 0 903.709 0 0 0 662.625 241.084
bus 16 1 12 100663296 28311552 0 425.5 598.416 3894.25 0 829.417 0 0 0 655.333 174.084
bus 16 1 12 100663296 100663296 0 425.5 598.416 1039.125 0 825.958 0 0 0 655.833 170.125
bus 16 1 36 100663296 536870912 0 425.5 598.416 3463.083 0 2692.791 0 0 0 443.25 2249.541
bus 16 1 36 100663296 28311552 0 425.5 598.416 6720.25 0 3375.417 0 0 0 506.583 2868.834
bus 16 1 36 100663296 100663296 0 425.5 598.416 3987.291 0 3978.083 0 0 0 661.542 3316.541
bus 16 1 0 100663296 0 16777216 425.5 598.416 0 612.292 403.875 0 0 0 266.542 137.333
bus 16 1 0 100663296 0 83886080 425.5 598.416 0 857.917 400.5 0 0 0 266.875 133.625
bus 16 1 0 100663296 0 67108864 425.5 598.416 0 2262.208 400.417 0 0 0 266.0 134.417
bus 16 1 12 100663296 536870912 83886080 425.5 598.416 1255.334 857.917 428.0 0 0 0 266.292 161.708
bus 256 1 0 100663296 0 0 1063.5 1226.834 0 0 1226.834 0 0 0 1063.5 163.334
bus 256 1 12 100663296 536870912 0 1063.5 1226.834 1255.334 0 2301.875 0 0 0 2052.375 249.5
bus 256 1 12 100663296 28311552 0 1063.5 1226.834 22067.0 0 2118.167 0 0 0 1944.125 174.042
bus 256 1 12 100663296 100663296 0 1063.5 1226.834 7023.0 0 1806.417 0 0 0 1599.833 206.584
bus 256 1 36 100663296 536870912 0 1063.5 1226.834 3463.083 0 1660.958 0 0 0 1416.167 244.791
bus 256 1 36 100663296 28311552 0 1063.5 1226.834 13551.917 0 1440.0 0 0 0 1292.875 147.125
bus 256 1 36 100663296 100663296 0 1063.5 1226.834 9451.333 0 3705.833 0 0 0 2055.75 1650.083
bus 256 1 0 100663296 0 16777216 1063.5 1226.834 0 612.292 1088.042 0 0 0 936.125 151.917
bus 256 1 0 100663296 0 83886080 1063.5 1226.834 0 857.917 1087.459 0 0 0 939.292 148.167
bus 256 1 0 100663296 0 67108864 1063.5 1226.834 0 2262.208 1073.625 0 0 0 935.875 137.75
bus 256 1 12 100663296 536870912 83886080 1063.5 1226.834 1255.334 857.917 1144.583 0 0 0 974.625 169.958
split 1 0 0 28311552 0 0 48.625 198.333 0 0 198.333 198.333 0 0 48.625 149.708
split 1 0 10 25509888 2801664 0 44.625 251.875 57.25 0 247.416 198.333 0 0 44.625 202.625
split 1 0 10 24035328 4276224 0 42.792 262.25 92.708 0 241.791 198.333 0 0 42.833 198.792
split 1 0 10 22708224 5603328 0 41.125 254.875 113.458 0 251.291 198.333 0 0 41.25 210.0
split 1 0 10 21233664 7077888 0 39.542 242.208 151.666 0 218.292 198.333 0 0 39.5 178.625
split 1 0 10 19759104 8552448 0 37.917 218.416 184.833 0 197.416 198.333 0 0 37.625 155.958
split 4 0 0 28311552 0 0 171.708 977.334 0 0 977.334 977.334 0 0 171.708 805.626
split 4 0 10 25509888 2801664 0 142.625 281.625 106.917 0 291.917 977.334 0 0 141.958 149.792
split 4 0 10 24035328 4276224 0 135.167 296.334 164.5 0 195.958 977.334 0 0 59.042 136.833
split 4 0 10 22708224 5603328 0 52.667 185.166 211.208 0 212.25 977.334 0 0 52.958 123.959
split 4 0 10 21233664 7077888 0 52.75 190.833 266.583 0 269.458 977.334 0 0 49.75 130.708
split 4 0 10 19759104 8552448 0 47.083 177.709 317.167 0 317.625 977.334 0 0 50.542 125.542
split 16 0 0 28311552 0 0 567.125 721.958 0 0 721.958 721.958 0 0 567.125 154.833
split 16 0 10 25509888 2801664 0 227.375 358.458 429.833 0 433.25 721.958 0 0 236.958 122.625
split 16 0 10 24035328 4276224 0 225.75 353.542 636.167 0 640.625 721.958 0 0 225.125 134.958
split 16 0 10 22708224 5603328 0 233.292 380.167 885.833 0 876.625 721.958 0 0 297.167 153.208
split 16 0 10 21233664 7077888 0 255.0 400.667 1100.666 0 1126.459 721.958 0 0 431.375 161.75
split 16 0 10 19759104 8552448 0 412.25 552.75 1311.125 0 1333.958 721.958 0 0 190.5 136.833
split 16 0 0 23592960 0 16777216 477.75 626.458 0 204.208 326.541 721.958 0 0 197.75 128.708
split 16 0 10 18874368 4718592 16777216 405.0 549.375 737.875 204.208 719.375 721.958 326.541 0 166.542 124.624
split 16 0 10 21233664 2359296 16777216 255.0 400.667 361.75 204.208 376.125 721.958 326.541 0 181.25 117.125
split 32 0 0 28311552 0 0 320.583 478.167 0 0 478.167 478.167 0 0 320.583 157.584
split 32 0 10 25509888 2801664 0 143.0 273.833 454.959 0 459.542 478.167 0 0 142.958 133.709
split 32 0 10 24035328 4276224 0 144.125 271.958 686.125 0 675.375 478.167 0 0 142.75 147.292
split 32 0 10 22708224 5603328 0 138.708 294.625 940.167 0 897.709 478.167 0 0 230.375 142.958
split 32 0 10 21233664 7077888 0 304.5 507.125 1133.125 0 1200.417 478.167 0 0 180.5 141.625
split 32 0 10 19759104 8552448 0 303.417 483.042 1383.833 0 1404.709 478.167 0 0 225.083 138.125
split 32 0 0 23592960 0 16777216 317.958 513.875 0 204.208 281.375 478.167 0 0 143.5 137.833
split 32 0 10 18874368 4718592 16777216 303.875 447.708 791.25 204.208 748.792 478.167 281.375 0 137.292 117.874
split 32 0 10 21233664 2359296 16777216 304.5 507.125 389.125 204.208 379.667 478.167 281.375 0 137.25 118.916
split 64 0 0 28311552 0 0 348.25 510.041 0 0 510.041 510.041 0 0 348.25 161.791
split 64 0 10 25509888 2801664 0 162.5 301.541 824.417 0 814.083 510.041 0 0 184.958 145.125
split 64 0 10 24035328 4276224 0 186.75 328.084 1268.25 0 1270.292 510.041 0 0 325.875 140.75
split 64 0 10 22708224 5603328 0 327.542 526.583 1672.25 0 1629.791 510.041 0 0 326.042 146.708
split 64 0 10 21233664 7077888 0 324.0 504.333 2093.083 0 2080.833 510.041 0 0 324.042 153.083
split 64 0 10 19759104 8552448 0 322.208 512.959 2577.167 0 2527.0 510.041 0 0 326.958 152.626
split 64 0 0 23592960 0 16777216 338.167 504.0 0 203.917 281.667 510.041 0 0 150.833 130.834
split 64 0 10 18874368 4718592 16777216 323.208 515.791 1426.833 203.917 1378.375 510.041 281.667 0 144.75 109.458
split 64 0 10 21233664 2359296 16777216 324.0 504.333 712.625 203.917 694.542 510.041 281.667 0 143.208 126.042
split 256 0 0 28311552 0 0 1342.625 1501.0 0 0 1501.0 1501.0 0 0 1342.625 158.375
split 256 0 10 25509888 2801664 0 811.292 935.875 3229.416 0 3213.583 1501.0 0 0 923.792 158.25
split 256 0 10 24035328 4276224 0 933.417 1073.709 4674.5 0 4610.584 1501.0 0 0 1117.875 627.292
split 256 0 10 22708224 5603328 0 1080.458 1332.542 6228.416 0 6257.708 1501.0 0 0 1060.625 652.959
split 256 0 10 21233664 7077888 0 1002.625 1151.333 7949.875 0 8012.583 1501.0 0 0 994.75 620.083
split 256 0 10 19759104 8552448 0 945.333 1110.292 9500.583 0 9606.75 1501.0 0 0 950.375 650.875
split 256 0 0 28311552 0 0 1342.625 1501.0 0 0 1501.0 1501.0 0 0 1342.625 158.375
split 256 0 12 25509888 2801664 0 811.292 935.875 2654.75 0 2664.083 1501.0 0 0 1264.5 589.875
split 256 0 12 24035328 4276224 0 933.417 1073.709 3864.375 0 3871.125 1501.0 0 0 1117.25 610.208
split 256 0 12 22708224 5603328 0 1080.458 1332.542 5060.333 0 5227.0 1501.0 0 0 1082.292 517.25
split 256 0 12 21233664 7077888 0 1002.625 1151.333 6594.75 0 6560.083 1501.0 0 0 995.333 601.126
split 256 0 12 19759104 8552448 0 945.333 1110.292 7899.333 0 7904.209 1501.0 0 0 949.75 638.583
split 256 0 0 23592960 0 16777216 1045.875 1273.625 0 612.292 599.375 1501.0 0 0 423.083 112.542
split 256 0 10 18874368 4718592 16777216 601.083 741.0 5029.625 612.292 5225.583 1501.0 599.375 0 383.0 616.5
split 256 0 10 21233664 2359296 16777216 1002.625 1151.333 2441.916 612.292 2602.75 1501.0 599.375 0 444.625 136.333
split 1024 0 0 28311552 0 0 1871.375 2081.0 0 0 2081.0 2081.0 0 0 1871.375 209.625
split 1024 0 10 25509888 2801664 0 1723.0 1862.541 19983.167 0 18226.334 2081.0 0 0 4278.583 721.0
split 1024 0 10 24035328 4276224 0 2360.333 2492.708 26512.042 0 26760.208 2081.0 0 0 4043.625 748.834
split 1024 0 10 22708224 5603328 0 1651.5 2478.708 35313.458 0 35969.041 2081.0 0 0 3817.5 743.792
split 1024 0 10 21233664 7077888 0 1455.25 1590.958 43763.791 0 44484.625 2081.0 0 0 3578.125 697.625
split 1024 0 10 19759104 8552448 0 1550.292 1694.5 53387.917 0 53307.917 2081.0 0 0 3341.25 838.875
split 1024 0 0 28311552 0 0 1871.375 2081.0 0 0 2081.0 2081.0 0 0 1871.375 209.625
split 1024 0 12 25509888 2801664 0 1723.0 1862.541 15156.917 0 14955.75 2081.0 0 0 4272.875 726.833
split 1024 0 12 24035328 4276224 0 2360.333 2492.708 22342.75 0 21738.75 2081.0 0 0 4043.5 768.0
split 1024 0 12 22708224 5603328 0 1651.5 2478.708 29641.708 0 29954.667 2081.0 0 0 3818.875 769.791
split 1024 0 12 21233664 7077888 0 1455.25 1590.958 36273.042 0 36466.042 2081.0 0 0 3569.625 809.5
split 1024 0 12 19759104 8552448 0 1550.292 1694.5 43757.042 0 45036.791 2081.0 0 0 3357.25 753.416
split 1024 0 0 23592960 0 67108864 1570.833 1712.459 0 2461.75 2457.125 2081.0 0 0 1969.125 139.833
split 1024 0 10 18874368 4718592 67108864 1260.625 1415.959 30772.458 2461.75 31263.666 2081.0 2457.125 0 3176.875 683.625
split 1024 0 10 21233664 2359296 67108864 1455.25 1590.958 14216.583 2461.75 15507.875 2081.0 2457.125 0 3567.75 717.083
split 1 1 0 100663296 0 0 108.625 275.791 0 0 275.791 275.791 0 0 108.625 167.166
split 1 1 10 90701824 9961472 0 98.25 287.042 62.959 0 283.542 275.791 0 0 97.792 185.708
split 1 1 10 85458944 15204352 0 92.667 252.709 183.75 0 259.542 275.791 0 0 92.625 166.875
split 1 1 10 80740352 19922944 0 87.458 250.542 125.291 0 241.959 275.791 0 0 87.583 154.209
split 1 1 10 75497472 25165824 0 82.625 236.292 290.75 0 290.5 275.791 0 0 50.167 164.791
split 1 1 10 70254592 30408704 0 43.0 244.792 369.458 0 363.833 275.791 0 0 43.5 161.292
split 4 1 0 100663296 0 0 191.917 366.916 0 0 366.916 366.916 0 0 191.917 174.999
split 4 1 10 90701824 9961472 0 95.042 253.792 126.791 0 258.209 366.916 0 0 112.5 145.625
split 4 1 10 85458944 15204352 0 107.875 282.958 183.5 0 276.084 366.916 0 0 98.25 177.542
split 4 1 10 80740352 19922944 0 102.708 260.125 254.5 0 254.625 366.916 0 0 93.625 145.417
split 4 1 10 75497472 25165824 0 70.375 224.333 290.625 0 300.417 366.916 0 0 65.125 135.958
split 4 1 10 70254592 30408704 0 66.083 250.25 379.667 0 366.458 366.916 0 0 62.833 140.958
split 16 1 0 100663296 0 0 425.5 598.416 0 0 598.416 598.416 0 0 425.5 172.916
split 16 1 10 90701824 9961472 0 329.458 519.708 122.708 0 484.75 598.416 0 0 329.0 155.583
split 16 1 10 85458944 15204352 0 316.208 508.792 183.708 0 372.75 598.416 0 0 232.792 139.916
split 16 1 10 80740352 19922944 0 223.5 367.417 244.541 0 373.459 598.416 0 0 223.0 150.292
split 16 1 10 75497472 25165824 0 211.333 353.958 290.75 0 355.125 598.416 0 0 208.375 146.584
split 16 1 10 70254592 30408704 0 198.5 346.542 380.375 0 351.542 598.416 0 0 198.75 131.333
split 16 1 0 83886080 0 16777216 230.542 378.792 0 204.208 796.417 598.416 0 0 572.5 223.875
split 16 1 10 67108864 16777216 16777216 191.667 336.625 199.0 204.208 657.166 598.416 351.542 0 482.292 174.708
split 16 1 10 75497472 8388608 16777216 211.333 353.958 107.459 204.208 691.25 598.416 351.542 0 527.292 163.917
split 32 1 0 100663296 0 0 500.875 667.583 0 0 667.583 667.583 0 0 500.875 166.708
split 32 1 10 90701824 9961472 0 305.125 461.167 122.667 0 448.125 667.583 0 0 301.625 146.416
split 32 1 10 85458944 15204352 0 301.375 461.041 183.667 0 447.916 667.583 0 0 298.958 148.875
split 32 1 10 80740352 19922944 0 294.333 448.792 229.917 0 437.708 667.583 0 0 292.875 144.791
split 32 1 10 75497472 25165824 0 285.958 445.625 290.833 0 435.334 667.583 0 0 285.917 149.25
split 32 1 10 70254592 30408704 0 278.917 420.625 366.916 0 418.583 667.583 0 0 278.667 139.75
split 32 1 0 83886080 0 16777216 297.208 456.208 0 204.208 793.75 667.583 0 0 648.667 145.041
split 32 1 10 67108864 16777216 16777216 275.875 427.375 200.084 204.208 753.042 667.583 418.583 0 601.0 151.917
split 32 1 10 75497472 8388608 16777216 285.958 445.625 108.041 204.208 770.333 667.583 418.583 0 620.0 150.25
split 64 1 0 100663296 0 0 700.125 875.542 0 0 875.542 875.542 0 0 700.125 175.417
split 64 1 10 90701824 9961472 0 310.625 471.292 238.0 0 462.0 875.542 0 0 312.875 149.041
split 64 1 10 85458944 15204352 0 307.208 462.417 379.958 0 464.917 875.542 0 0 309.75 155.083
split 64 1 10 80740352 19922944 0 301.5 452.0 477.625 0 474.75 875.542 0 0 303.625 139.25
split 64 1 10 75497472 25165824 0 296.0 439.666 582.083 0 585.084 875.542 0 0 298.625 156.917
split 64 1 10 70254592 30408704 0 286.542 437.834 722.709 0 720.209 875.542 0 0 287.917 160.416
split 64 1 0 83886080 0 16777216 306.208 476.125 0 203.917 839.916 875.542 0 0 680.125 159.791
split 64 1 10 67108864 16777216 16777216 281.875 433.25 398.542 203.917 769.833 875.542 462.0 0 620.75 148.917
split 64 1 10 75497472 8388608 16777216 296.0 439.666 199.917 203.917 803.709 875.542 462.0 0 652.0 151.542
split 256 1 0 100663296 0 0 1063.5 1226.834 0 0 1226.834 1226.834 0 0 1063.5 163.334
split 256 1 10 90701824 9961472 0 873.75 1032.25 952.75 0 1029.958 1226.834 0 0 873.792 156.0
split 256 1 10 85458944 15204352 0 757.292 970.0 1426.042 0 1414.667 1226.834 0 0 719.083 171.042
split 256 1 10 80740352 19922944 0 635.917 789.375 1863.834 0 1862.541 1226.834 0 0 646.125 160.75
split 256 1 10 75497472 25165824 0 609.083 770.75 2348.791 0 2367.334 1226.834 0 0 641.917 154.624
split 256 1 10 70254592 30408704 0 623.875 781.25 2844.792 0 2946.25 1226.834 0 0 763.542 161.208
split 256 1 0 100663296 0 0 1063.5 1226.834 0 0 1226.834 1226.834 0 0 1063.5 163.334
split 256 1 12 90701824 9961472 0 873.75 1032.25 823.208 0 1413.833 1226.834 0 0 1231.542 182.124
split 256 1 12 85458944 15204352 0 757.292 970.0 1195.625 0 1232.125 1226.834 0 0 961.708 161.292
split 256 1 12 80740352 19922944 0 635.917 789.375 1599.25 0 1612.917 1226.834 0 0 948.042 166.624
split 256 1 12 75497472 25165824 0 609.083 770.75 2026.5 0 1971.459 1226.834 0 0 1013.458 171.959
split 256 1 12 70254592 30408704 0 623.875 781.25 2427.875 0 2419.583 1226.834 0 0 1334.375 248.833
split 256 1 0 83886080 0 16777216 1473.75 1717.959 0 612.292 1605.875 1226.834 0 0 1441.917 163.958
split 256 1 10 67108864 16777216 16777216 610.0 806.459 1622.583 612.292 1243.834 1226.834 1029.958 0 1037.25 158.25
split 256 1 10 75497472 8388608 16777216 609.083 770.75 786.292 612.292 1155.709 1226.834 1029.958 0 994.167 161.5
split 1024 1 0 100663296 0 0 2678.042 2850.292 0 0 2850.292 2850.292 0 0 2678.042 172.25
split 1024 1 10 90701824 9961472 0 2388.875 2634.917 3767.666 0 3738.958 2850.292 0 0 2928.25 245.5
split 1024 1 10 85458944 15204352 0 2267.625 2505.125 5692.834 0 5689.25 2850.292 0 0 2292.958 690.751
split 1024 1 10 80740352 19922944 0 2147.0 2310.708 7490.292 0 7496.709 2850.292 0 0 4907.208 200.375
split 1024 1 10 75497472 25165824 0 2002.125 2174.625 9422.875 0 9444.959 2850.292 0 0 4604.667 713.416
split 1024 1 10 70254592 30408704 0 2694.625 2872.458 11323.833 0 11346.209 2850.292 0 0 4352.458 745.084
split 1024 1 0 100663296 0 0 2678.042 2850.292 0 0 2850.292 2850.292 0 0 2678.042 172.25
split 1024 1 12 90701824 9961472 0 2388.875 2634.917 3193.541 0 3205.958 2850.292 0 0 2397.0 200.333
split 1024 1 12 85458944 15204352 0 2267.625 2505.125 4886.458 0 4724.167 2850.292 0 0 2291.25 746.958
split 1024 1 12 80740352 19922944 0 2147.0 2310.708 6367.167 0 6400.083 2850.292 0 0 2161.75 737.292
split 1024 1 12 75497472 25165824 0 2002.125 2174.625 8079.541 0 8089.333 2850.292 0 0 4609.75 203.792
split 1024 1 12 70254592 30408704 0 2694.625 2872.458 9437.791 0 9703.042 2850.292 0 0 4307.542 675.041
split 1024 1 0 83886080 0 67108864 2221.333 2380.875 0 2461.75 2596.959 2850.292 0 0 2394.0 202.917
split 1024 1 10 67108864 16777216 67108864 1795.25 1942.708 6246.209 2461.75 6326.167 2850.292 2596.959 0 1806.5 689.459
split 1024 1 10 75497472 8388608 67108864 2002.125 2174.625 3124.125 2461.75 3143.167 2850.292 2596.959 0 2000.417 183.666
moe 1 0 0 14155776 0 0 28.625 219.958 0 0 219.958 219.958 0 0 28.625 191.333
moe 1 0 10 10616832 3538944 0 24.208 199.291 72.083 0 186.833 219.958 0 0 24.25 162.5
moe 1 0 10 7077888 7077888 0 19.375 178.917 149.959 0 189.583 219.958 0 0 19.625 169.792
moe 4 0 0 14155776 0 0 83.792 268.041 0 0 268.041 268.041 0 0 83.792 184.249
moe 4 0 10 10616832 3538944 0 66.083 253.083 133.375 0 249.541 268.041 0 0 65.875 183.5
moe 4 0 10 7077888 7077888 0 48.583 260.584 258.917 0 259.208 268.041 0 0 48.375 142.875
moe 16 0 0 14155776 0 0 114.375 253.875 0 0 253.875 253.875 0 0 114.375 139.5
moe 16 0 10 10616832 3538944 0 87.583 263.208 515.25 0 529.792 253.875 0 0 87.75 137.416
moe 16 0 10 7077888 7077888 0 62.625 225.875 1071.667 0 1058.375 253.875 0 0 114.083 142.458
moe 16 0 0 10616832 0 12582912 87.583 263.208 0 251.875 309.958 253.875 0 0 87.75 151.625
moe 16 0 10 8847360 3538944 6291456 135.125 287.875 536.333 129.25 546.583 253.875 309.958 0 75.375 141.083
moe 64 0 0 14155776 0 0 154.25 330.166 0 0 330.166 330.166 0 0 154.25 175.916
moe 64 0 10 10616832 3538944 0 169.625 339.75 984.291 0 1049.416 330.166 0 0 80.875 130.584
moe 64 0 10 7077888 7077888 0 76.417 254.417 2082.5 0 1974.083 330.166 0 0 169.333 164.042
moe 64 0 0 10616832 0 25165824 169.625 339.75 0 605.5 605.917 330.166 0 0 81.125 149.917
moe 64 0 10 8847360 3538944 12582912 176.083 333.5 985.041 280.875 1057.917 330.166 605.917 0 80.25 138.666
moe 256 0 0 14155776 0 0 690.625 864.5 0 0 864.5 864.5 0 0 690.625 173.875
moe 256 0 10 10616832 3538944 0 336.125 497.917 3748.209 0 3643.875 864.5 0 0 261.625 190.75
moe 256 0 10 7077888 7077888 0 205.667 360.958 7369.666 0 7593.0 864.5 0 0 376.958 718.875
moe 256 0 0 10616832 0 12582912 336.125 497.917 0 377.167 407.791 864.5 0 0 210.0 138.458
moe 256 0 10 8847360 3538944 6291456 437.917 607.542 3195.625 185.375 3879.958 864.5 407.791 0 183.375 158.667
pipeline 256 0 10 28311552 28311552 0 1342.625 1501.0 499.833 0 1542.542 0 0 1 1364.125 178.375
pipeline 256 0 10 28311552 28311552 0 1342.625 1501.0 1048.208 0 1555.208 0 0 4 1384.458 170.583
pipeline 256 0 0 28311552 0 16777216 1342.625 1501.0 0 204.208 707.875 0 0 32 568.625 139.25
pipeline 1024 0 10 28311552 28311552 0 1871.375 2081.0 499.833 0 2812.833 0 0 1 2574.667 237.958
pipeline 1024 0 10 28311552 28311552 0 1871.375 2081.0 1048.208 0 2057.416 0 0 4 1904.0 153.333
pipeline 1024 0 0 28311552 0 16777216 1871.375 2081.0 0 204.208 2038.833 0 0 32 1879.25 159.541
pipeline 16 0 10 28311552 1769472 0 567.125 721.958 35.917 0 378.375 0 0 1 227.917 150.375
pipeline 16 0 0 28311552 0 6291456 567.125 721.958 0 129.25 380.958 0 0 32 225.958 154.959
"""

# Protocol, submission count, device, encode, observed wall (µs).
ICB = """
host_cb_sync 1 102.625 14.792 322.75
host_cb_sync 1 24.458 10.75 182.625
host_cb_sync 1 127.375 6.5 299.167
host_cb_sync 1 128.583 6.458 331.75
host_cb_sync 1 36.0 6.208 249.625
host_cb_sync 1 143.667 7.084 335.167
host_cb_sync 1 162.333 7.042 302.167
host_cb_sync 1 89.417 7.292 265.125
host_cb_sync 1 85.667 6.875 245.333
host_cb_sync 1 18.833 7.5 146.875
host_cb_sync 1 22.042 7.25 162.375
host_cb_sync 1 73.375 15.708 260.083
host_cb_sync 1 186.25 25.458 346.542
host_cb_sync 1 32.0 23.042 183.875
host_cb_sync 1 221.542 6.417 363.333
host_cb_sync 1 222.292 6.5 400.125
host_cb_sync 1 35.625 7.417 173.709
host_cb_sync 1 278.125 6.458 393.917
host_cb_sync 1 250.417 6.792 422.625
host_cb_sync 1 283.0 6.417 445.417
host_cb_sync 1 250.625 5.584 445.334
host_cb_sync 1 37.208 5.041 234.708
host_cb_sync 1 39.5 6.625 239.375
host_cb_sync 1 275.375 47.416 457.041
host_cb_sync 1 374.792 44.75 555.125
host_cb_sync 1 56.625 39 253.334
host_cb_sync 1 445.708 6.125 589.584
host_cb_sync 1 444.5 8.583 598.125
host_cb_sync 1 59.5 6.25 214.125
host_cb_sync 1 573.125 7.208 700.167
host_cb_sync 1 505.0 8.042 707.042
host_cb_sync 1 577.0 6.709 724.791
host_cb_sync 1 506.375 7.75 736.917
host_cb_sync 1 61.125 6.458 254
host_cb_sync 1 62.208 6.458 262.333
host_cb_sync 1 577.833 103.75 830.875
host_cb_sync 1 616.875 76.166 888
host_cb_sync 1 89.042 62.667 282.541
host_cb_sync 1 942.125 12 1091.708
host_cb_sync 1 937.458 8.625 1079.709
host_cb_sync 1 90.25 6.25 253.542
host_cb_sync 1 1005.0 10.792 1185.917
host_cb_sync 1 1009.25 8.917 1184.833
host_cb_sync 1 1014.625 21.042 1208
host_cb_sync 1 1011.833 17.708 1187.625
host_cb_sync 1 88.792 7.25 250.792
host_cb_sync 1 90.833 7.416 236.041
host_cb_sync 1 966.667 167.583 1284.833
host_cb_sync 2 28.958 8.375 406.625
host_cb_sync 1 41.125 17.792 237.875
host_cb_sync 1 126.125 5.583 329.333
host_cb_sync 1 265.958 19.958 513.917
host_cb_sync 1 36.583 5.416 216.875
host_cb_sync 2 32.583 9.958 372.625
host_cb_sync 1 47.375 16.125 208.417
host_cb_sync 1 62.458 5.834 217.125
host_cb_sync 1 215.792 19.833 385.791
host_cb_sync 1 31.5 7.042 203.25
host_cb_sync 2 63.0 16.707 362.5
host_cb_sync 1 64.208 18.459 221.292
host_cb_sync 1 91.625 6.625 236.167
host_cb_sync 1 487.792 21.584 660
host_cb_sync 1 62.5 10.875 232.041
host_cb_sync 1 26.5 4 251.458
host_cb_sync 1 25.958 3.875 197.958
host_cb_sync 1 30.333 4 203.625
host_cb_sync 1 118.75 6.083 281.875
host_cb_sync 4 217.917 17.501 1027.292
host_cb_sync 1 109.5 7.166 249.084
host_cb_sync 1 114.5 5.75 285.958
host_cb_sync 1 131.167 5.459 299.167
host_cb_sync 8 204.458 27.083 1801.625
host_cb_sync 1 183.542 6.166 355.667
host_cb_sync 1 230.292 6.041 396.375
host_cb_sync 1 220.25 4.292 381.084
host_cb_sync 16 404.125 53.875 3641.709
host_cb_sync 1 348.458 10.5 484.167
host_cb_sync 1 458.75 14.875 619.833
host_cb_sync 1 393.375 7.5 536.625
shared_event_1way 1 0 0 147.354
shared_event_1way 1 0 0 152.083
shared_event_rt 1 0 0 342.395
listener_rt 1 0 0 388.0
"""
