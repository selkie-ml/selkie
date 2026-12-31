"""Offline platform counter regressions using compact XSpace and NCU receipts."""
from dataclasses import replace
import json
import math

import pytest

from selkie.backends.tpu_pallas.counter_capture import (
    extract_host_stall_summary, normalize_xprof_op, parse_xprof_trace,
)
from selkie.counters import (
    KernelCounterRecord, ResidualCalibrator, pathology_flags, resolve_counter_metric,
)
from selkie.lower.counter_guided import (
    RewriteRuleId as Rule, diagnose_rewrites, verify_and_accept_rewrite,
)
from selkie.target import SYNTHETIC_M5U_PROFILE as M5, TPU_HARDWARE_PROFILES, nvidia_profile_from_table


TPU = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
BASE = KernelCounterRecord("dot", "dot", "in_situ_whole_graph", 100)
COUNTS = ("bytes_accessed", "raw_bytes_accessed", "model_flops", "registers_per_thread",
          "cycles", "instructions")
RATES = ("ipc", "hw_exec_us", "host_enqueue_us", "vmem_spill_gbs")
PCTS = ("copy_overhead_pct", "smem_bank_conflict_pct", "stall_mio_throttle_pct",
        "stall_wait_pct", "stall_barrier_pct", "stall_short_scoreboard_pct",
        "sme_streaming_pct", "l1d_miss_rate_pct", "delivery_bottleneck_pct",
        "processing_bottleneck_pct", "discarded_pct", "perf_core_spill_pct")


def test_schema_round_trip_and_old_gpu_payload():
    values = {**dict.fromkeys(COUNTS, 127), **dict.fromkeys(RATES + PCTS, 12.5),
              "bound_by": "compute", "ane_sram_spill": False}
    gpu = replace(BASE, stack_spill_gbs=20, reg_spill_gbs=5, combined_spill_gbs=80)
    legacy = gpu.to_dict()
    for key in values:
        assert legacy.pop(key) is None
    assert KernelCounterRecord.from_dict(legacy) == gpu
    assert gpu.total_spill_gbs == 25
    rich = replace(gpu, **values)
    assert KernelCounterRecord.from_dict(json.loads(json.dumps(rich.to_dict()))) == rich
    assert rich.total_spill_gbs == 37.5
    assert replace(BASE, combined_spill_gbs=10, vmem_spill_gbs=0).total_spill_gbs == 0


@pytest.mark.parametrize("name", COUNTS + RATES + PCTS)
def test_numeric_bounds(name):
    replace(BASE, **{name: 0})
    replace(BASE, **{name: 100 if name in PCTS else 101})
    bad = [-1, math.inf, -math.inf, math.nan, True, "1"]
    if name in COUNTS:
        bad.append(1.)
    if name in PCTS:
        bad.append(100.001)
    for value in bad:
        with pytest.raises(ValueError, match=name):
            replace(BASE, **{name: value})


@pytest.mark.parametrize("metrics", [
    (("copy_pct", -1),), (("ane_sram_spill", 1),), (("ipc", 1), ("IPC", 2)),
    (("launch__registers_per_thread", 1.),), (("SMEM_BANK_CONFLICT_COUNT", -1),),
    (("sme_streaming_deficit_pct", 101),), (("host_enqueue_us", -1),),
])
def test_vendor_metric_validation(metrics):
    with pytest.raises(ValueError):
        replace(BASE, extra_vendor_metrics=metrics)


def test_categorical_bounds_and_precedence():
    for value in (0, 1, "true", 0., math.nan):
        with pytest.raises(ValueError, match="ane_sram_spill"):
            replace(BASE, ane_sram_spill=value)
    for value in (0, False, "DMA", "", "memory"):
        with pytest.raises(ValueError, match="bound_by"):
            replace(BASE, bound_by=value)
    row = replace(BASE, extra_vendor_metrics=(("COPY_PCT", 35), ("ipc", 2)), ipc=0)
    assert resolve_counter_metric(row, "copy_overhead_pct", "copy_pct") == 35
    assert resolve_counter_metric(row, "ipc") == 0
    assert resolve_counter_metric(row, "instructions") is None


@pytest.mark.parametrize("flag,rule,bad,good", [
    ("vmem_spill", Rule.TPU_VMEM_SPILL_REDUCE_TILE, dict(vmem_spill_gbs=100), dict(vmem_spill_gbs=4)),
    ("copy_overhead", Rule.TPU_LAYOUT_COPY_PREPACK, dict(copy_overhead_pct=15), dict(copy_overhead_pct=14)),
    ("dma_stall", Rule.TPU_DMA_DOUBLE_BUFFER, dict(bound_by="dma"), dict(bound_by="vmem")),
    ("smem_bank_conflict", Rule.CUDA_SMEM_SWIZZLE_BANK_CONFLICTS,
     dict(smem_bank_conflict_pct=10), dict(smem_bank_conflict_pct=9)),
    ("cuda_reg_pressure", Rule.CUDA_REG_SPILL_REDUCE_TILE,
     dict(registers_per_thread=128, occupancy_pct=34), dict(registers_per_thread=128, occupancy_pct=35)),
    ("cuda_stall", Rule.CUDA_STALL_PIPELINE_CP_ASYNC,
     dict(stall_mio_throttle_pct=15), dict(stall_mio_throttle_pct=14)),
    ("cuda_stall", Rule.CUDA_STALL_PIPELINE_CP_ASYNC, dict(stall_wait_pct=25), dict(stall_wait_pct=24)),
    ("cuda_stall", Rule.CUDA_STALL_PIPELINE_CP_ASYNC, dict(stall_barrier_pct=20), dict(stall_barrier_pct=19)),
    ("cuda_stall", Rule.CUDA_STALL_PIPELINE_CP_ASYNC,
     dict(stall_short_scoreboard_pct=25), dict(stall_short_scoreboard_pct=24)),
    ("cpu_sme_streaming", Rule.CPU_SME_STREAMING_HOIST, dict(sme_streaming_pct=49), dict(sme_streaming_pct=50)),
    ("cpu_sme_streaming", Rule.CPU_SME_STREAMING_HOIST,
     dict(delivery_bottleneck_pct=25), dict(delivery_bottleneck_pct=24)),
    ("cpu_sme_streaming", Rule.CPU_SME_STREAMING_HOIST, dict(discarded_pct=15), dict(discarded_pct=14)),
    ("cpu_l1d_miss", Rule.CPU_L1D_PREFETCH_TILE, dict(l1d_miss_rate_pct=10), dict(l1d_miss_rate_pct=9)),
    ("cpu_perf_core_spill", Rule.CPU_SUPER_CORE_PIN, dict(perf_core_spill_pct=10), dict(perf_core_spill_pct=9)),
    ("ane_dispatch_bound", Rule.ANE_BATCH_DISPATCH_AMORTIZE,
     dict(hw_exec_us=6, host_enqueue_us=2), dict(hw_exec_us=6, host_enqueue_us=1.99)),
    ("ane_sram_spill", Rule.ANE_SRAM_TILE_SPLIT, dict(ane_sram_spill=True), dict(ane_sram_spill=False)),
])
def test_rules_and_vendor_fallback(flag, rule, bad, good):
    for values, triggered in ((bad, True), (good, False)):
        extra = tuple((k.upper(), v) for k, v in values.items())
        for row in (replace(BASE, **values), replace(BASE, extra_vendor_metrics=extra)):
            assert pathology_flags(row, M5) == ((flag,) if triggered else ())
            proposals = diagnose_rewrites([row], M5)
            assert [p.rule_id for p in proposals] == ([rule] if triggered else [])
            if triggered:
                assert proposals[0].recommended_params["action"] and proposals[0].rationale


def test_missing_zero_and_vendor_guards():
    row = replace(BASE, vendor="nvidia", mem_stall_pct=25, sme_streaming_pct=0,
                  host_enqueue_us=0, hw_exec_us=0, vmem_spill_gbs=5, dram_bw_gbs=50)
    assert not pathology_flags(row, TPU)
    assert pathology_flags(replace(row, vendor="google", dram_bw_gbs=49), TPU) == ("vmem_spill", "dma_stall")
    assert pathology_flags(replace(BASE, registers_per_thread=128), M5) == ("cuda_reg_pressure",)
    assert not pathology_flags(replace(BASE, host_enqueue_us=20), M5)


def test_tpu_spill_and_roofline_capture():
    row, = parse_xprof_trace({"op_profile": {"ops": [
        dict(name="attn", occurrences=2, self_time_us=5000, memory_bandwidth_gbs=800,
             mxu_utilization_pct=70, vmem_bw_gbs=3000, vmem_spill_gbs=100, dma_stall_pct=3,
             modelFlops="1200", total_bytes_accessed="1,024", raw_bytes_accessed=2048,
             roofline_bound_by="HBM_BOUND")]}})
    assert row.vmem_spill_gbs == row.total_spill_gbs == 100
    assert row.stack_spill_gbs is row.reg_spill_gbs is row.copy_overhead_pct is None
    assert row.model_flops == row.expected_ops == 1200
    assert (row.bytes_accessed, row.raw_bytes_accessed, row.bound_by) == (1024, 2048, "hbm")
    assert pathology_flags(row, TPU) == ("vmem_spill",)
    proposal, = diagnose_rewrites([row], TPU)
    assert proposal.rule_id == Rule.TPU_VMEM_SPILL_REDUCE_TILE
    assert proposal.expected_counter_target == "vmem_spill_gbs"
    assert proposal.recommended_params["action"] == "reduce_vmem_tile_or_rematerialize"


@pytest.mark.parametrize("label,bound", [
    ("memory", "hbm"), ("memory_bound", "hbm"), ("compute_bound", "compute"),
    ("MXU", "compute"), ("vpu", "compute"), ("vmem_bound", "vmem"),
    ("DMA_BOUND", "dma"), ("dma_stall", "dma"), ("unknown", None),
])
def test_xprof_aliases(label, bound):
    row = normalize_xprof_op(dict(name="dot", duration_us=2, bottleneck=label,
                                  flops=8, model_flops=7, hlo_copy_overhead_pct="25%"))
    assert (row.bound_by, row.expected_ops, row.model_flops, row.copy_overhead_pct) == (bound, 8, 7, 25)


def test_empty_metadata_planes_and_large_flop_count():
    count = 2**53 + 3
    row, = parse_xprof_trace({"planes": [
        {"name": "/host:metadata"}, {"name": "/device:CPU:0"},
        {"name": "/device:TPU:0", "events": [dict(name="dot", duration_us=1, model_flops=count)]},
    ]})
    assert row.expected_ops == row.model_flops == count


def test_v5e_layout_copy_share_and_host_summary():
    timings = {
        "%w8a8_dense.1 = s32[512,4096]{1,0:T(8,128)} custom-call(...)": (73.0388, 73.0374, 73.0362),
        "%copy = s8[8,512,8,512]{1,3,2,0:T(32,128)(4,1)S(1)} copy(...)": (68.1548, 68.1538, 68.1538),
        "%copy.2 = s8[4096,4096]{1,0:T(8,128)(4,1)S(1)} copy(...)": (23.3474, 23.3062, 23.4900),
        "%copy.1 = s8[512,8,8,512]{3,2,1,0:T(8,128)(4,1)S(1)} copy(...)": (14.8162, 14.8150, 14.8150),
        "jit_w8a8_dense(5999458384750689152)": (179.5288, 179.4850, 179.6699),
        "%slice-start": (83.0562,), "%slice-start.1": (83.0501,),
        "%slice-start.2": (68.2248,), "%slice-start.3": (68.2200,),
    }
    events = [dict(name=name, durationPs=round(us * 1e6)) for name, times in timings.items() for us in times]
    planes = [{"name": "/host:CPU", "events": [dict(name="WaitForDevice", durationNs=3000),
                                              dict(name="launch", duration_us=1)]},
              {"name": "/device:TPU:0", "lines": [{"events": events}]}]
    assert extract_host_stall_summary(planes) == dict(host_total_us=4, host_event_count=2, host_stall_us=3,
                                                     host_dispatch_overhead_pct=75, planes=["/host:CPU"])
    rows = parse_xprof_trace({"xspace": {"planes": planes}})
    assert len(rows) == len(events)
    copy = sum(sum(times) for name, times in timings.items() if name.startswith("%copy"))
    dense = next(name for name in timings if name.startswith("%w8a8_dense"))
    share = 100 * copy / (copy + sum(timings[dense]))
    assert share >= 48
    for row in rows:
        if row.op_name.startswith(("jit_", "%slice-start")):
            assert row.copy_overhead_pct is None
        else:
            assert row.copy_overhead_pct == pytest.approx(share)
    profile = TPU_HARDWARE_PROFILES["tpu_v5e_1"]
    assert pathology_flags(next(r for r in rows if r.op_name == dense), profile) == ("copy_overhead",)
    assert diagnose_rewrites(rows, profile)[0].rule_id == Rule.TPU_LAYOUT_COPY_PREPACK


def test_copy_opcode_and_bare_names():
    names = ("copy.1", "%copy", "%copy.2", "%layout = f32[1]{0:T(8)} copy (...)",
             "%copy_fusion = f32[1] fusion(...)", "copy_fusion", "dot", "add")
    rows = parse_xprof_trace({"ops": [dict(name=name, duration_us=1) for name in names]})
    assert all(row.copy_overhead_pct == 50 for row in rows)


def test_copy_markers_and_explicit_override():
    dot = dict(name="dot", duration_us=3, copy_pct=0)
    copy = dict(name="%layout = f32[1] copy(%input)", duration_us=1)
    markers = [dict(name=name, duration_us=100) for name in
               ("%copy-start", "%copy-done", "%async-start", "selkie_profile")]
    rows = parse_xprof_trace({"ops": [dot, copy, *markers]})
    assert [r.copy_overhead_pct for r in rows] == [0, 25, None, None, None, None]
    assert parse_xprof_trace(copy)[0].copy_overhead_pct is None
    assert all(r.copy_overhead_pct is None for r in parse_xprof_trace({"ops": markers}))


@pytest.mark.parametrize("name,ns,ld,st,regs,occ,barrier,long,short", [
    ("dense_dw", 214073408, None, 268435456, 40, 98.37, 16.55, 7.74, 0.17),
    ("masked_dw", 107572320, None, 134217728, 36, 98.34, 11.82, 7.73, 0.87),
    ("selkie_cascade_prefix_pass1", 18642336, 16071, 66047, 225, 16.53, 0.12, 2.48, 47.32),
    ("selkie_cascade_suffix_merge_pass2", 1658656, None, 13802, 72, 16.29, 0.51, 18.43, 34.88),
])
def test_l4_preopt_ncu(name, ns, ld, st, regs, occ, barrier, long, short):
    prefix = "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_"
    data = {prefix + "st.sum": st, "launch__registers_per_thread": regs,
            "sm__warps_active.avg.pct_of_peak_sustained_active": occ}
    if ld is not None:
        data[prefix + "ld.sum"] = ld
    for kind, pct in (("barrier", barrier), ("long_scoreboard", long), ("short_scoreboard", short)):
        data[f"smsp__warp_issue_stalled_{kind}_per_warp_active.pct"] = pct
    row = replace(BASE, op_name=name, vendor="nvidia", gpu_us=ns / 1000, extra_vendor_metrics=tuple(data.items()))
    profile = nvidia_profile_from_table("l4_sm89")
    assert "smem_bank_conflict" in pathology_flags(row, profile)
    proposals = {p.rule_id: p for p in diagnose_rewrites([row], profile)}
    bank = proposals.pop(Rule.CUDA_SMEM_SWIZZLE_BANK_CONFLICTS)
    assert bank.normalized_metrics["smem_bank_conflicts"] == st + (ld or 0)
    if "prefix" in name:
        assert proposals.pop(Rule.CUDA_REG_SPILL_REDUCE_TILE).normalized_metrics["registers_per_thread"] == 225
    if "cascade" in name:
        assert proposals.pop(Rule.CUDA_STALL_PIPELINE_CP_ASYNC).expected_counter_target == "stall_short_scoreboard_pct"
    assert not proposals


def verify(before, after, **opts):
    cal = ResidualCalibrator(M5)
    baseline = cal.attribute([before], total_obs_us=before.gpu_us)
    candidate = cal.attribute([after], total_obs_us=after.gpu_us)
    proposal, = diagnose_rewrites(baseline, M5)
    return verify_and_accept_rewrite(baseline, candidate, proposal, M5, parity_ok=True, **opts)


@pytest.mark.parametrize("target,old,new", [
    ("vmem_spill_gbs", 100, 1), ("copy_overhead_pct", 40, 5), ("smem_bank_conflict_pct", 25, 2),
    ("ane_sram_spill", True, False), ("sme_streaming_pct", 20, 95),
])
def test_replay(target, old, new):
    before = replace(BASE, **{target: old})
    after = replace(BASE, gpu_us=90, **{target: new})
    assert verify(before, after).accepted
    assert "insufficient_counter_drop" in verify(before, replace(before, gpu_us=90)).rejection_reasons
    assert "whole_graph_speedup" in verify(before, replace(after, gpu_us=101)).rejection_reasons
    for change in (dict(bound_by="dma"), dict(registers_per_thread=225), dict(perf_core_spill_pct=40),
                   dict(hw_exec_us=10, host_enqueue_us=20)):
        assert "new_pathologies" in verify(before, replace(after, **change)).rejection_reasons
    neutral = verify(before, replace(after, gpu_us=100), allow_neutral_timing_for_spill_cleanup=True)
    assert neutral.accepted == (target == "vmem_spill_gbs")


def test_replay_vendor_counts_categorical_evidence_and_jitter():
    before = replace(BASE, extra_vendor_metrics=(("smem_bank_conflict_count", 10000),), stall_barrier_pct=19)
    after = replace(BASE, gpu_us=90, extra_vendor_metrics=(("smem_bank_conflicts", 100),), stall_barrier_pct=21)
    assert verify(before, after).accepted
    assert not verify(before, replace(after, stall_wait_pct=90)).accepted
    assert not verify(before, replace(after, stall_barrier_pct=26)).accepted
    dma = replace(BASE, bound_by="dma")
    assert "missing_counter" in verify(dma, replace(BASE, gpu_us=90, bound_by="hbm")).rejection_reasons


def test_stall_cause_switch():
    before = replace(BASE, stall_barrier_pct=40, stall_wait_pct=0)
    after = replace(BASE, gpu_us=90, stall_barrier_pct=1, stall_wait_pct=90)
    assert "new_pathologies" in verify(before, after).rejection_reasons
    assert verify(replace(before, stall_wait_pct=24), replace(after, stall_wait_pct=26)).accepted


def verify_repeats(before, after, rule):
    cal = ResidualCalibrator(M5)
    baseline = cal.attribute(before, total_obs_us=sum(r.gpu_us for r in before))
    candidate = cal.attribute(after, total_obs_us=sum(r.gpu_us for r in after))
    proposal = next(p for p in diagnose_rewrites(baseline, M5) if p.rule_id == rule)
    return verify_and_accept_rewrite(baseline, candidate, proposal, M5, parity_ok=True)


def test_reordered_dma_causes():
    rule = Rule.TPU_LAYOUT_COPY_PREPACK
    stall = replace(BASE, vendor="google", copy_overhead_pct=50, mem_stall_pct=50)
    dma = replace(stall, mem_stall_pct=0, bound_by="dma")
    fast = replace(stall, gpu_us=90, copy_overhead_pct=5)
    fast_dma = replace(dma, gpu_us=90, copy_overhead_pct=5)
    assert verify_repeats([stall, dma], [fast_dma, fast], rule).accepted
    for before in ([stall, stall], [stall, dma]):
        outcome = verify_repeats(before, [fast_dma, fast_dma], rule)
        assert "new_pathologies" in outcome.rejection_reasons


def test_bank_conflict_component_coverage():
    prefix = "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_"
    ld, st = prefix + "ld.sum", prefix + "st.sum"
    before = replace(BASE, extra_vendor_metrics=((ld, 20000), (st, 1000)))
    partial = replace(BASE, gpu_us=90, extra_vendor_metrics=((st, 1000),))
    full = replace(partial, extra_vendor_metrics=((ld, 0), (st, 1000)))
    assert "missing_counter" in verify(before, partial).rejection_reasons
    assert verify(before, full).accepted
    store = replace(BASE, extra_vendor_metrics=((st, 20000),))
    assert verify(store, partial).accepted
    rule = Rule.CUDA_SMEM_SWIZZLE_BANK_CONFLICTS
    for old, new in (([before, before], [full, partial]), ([store, before], [full, full])):
        assert "missing_counter" in verify_repeats(old, new, rule).rejection_reasons


def test_repeated_dispatch_secondary_stall_regression():
    cal = ResidualCalibrator(M5)
    row = replace(BASE, copy_overhead_pct=50, stall_barrier_pct=21, stall_wait_pct=26)
    clean = replace(row, gpu_us=90, copy_overhead_pct=5)
    before = cal.attribute([row, row], total_obs_us=200)
    after = cal.attribute([clean, replace(clean, stall_wait_pct=80)], total_obs_us=180)
    proposal = next(p for p in diagnose_rewrites(before, M5) if p.rule_id == Rule.TPU_LAYOUT_COPY_PREPACK)
    outcome = verify_and_accept_rewrite(before, after, proposal, M5, parity_ok=True)
    assert "dot:cuda_stall" in outcome.new_pathologies
    assert not outcome.accepted
