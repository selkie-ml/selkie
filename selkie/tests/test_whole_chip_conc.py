"""Offline & DAG/contract tests for Rank #2 Whole-Chip Complementary Concurrency."""
from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.apple_ane.gpu_bridge import (
    AneGpuBridge,
    BridgeMode,
    DraftPlan,
    PhaseGatedDraftHelper,
    compile_and_arm_mil,
)
from selkie.backends.apple_ane.mil_emit import emit_linear_chain
from selkie.backends.metal4.multi_cb_runner import (
    MultiCbRunner,
    bounded_prefill_tgs,
    execute_stagger_pair_plan,
    stagger_pair_specs,
)
from selkie.hw_knowledge import reference_hw_knowledge
from selkie.lower.stagger import StaggerMode, lower_stagger_plan, select_stagger_mode
from selkie.model_sim import REFERENCE_TARGET_PROFILES, resolve_profile
from selkie.models import qwen4_35b_a3b
from selkie.runtime.whole_chip_conc import (
    EngineClass,
    EngineProfile,
    WholeChipFabric,
    WorkloadDemand,
    admit_bg_engines,
    attach_aux_engines,
    decide_whole_chip_schedule,
    evaluate_joint_f_mape,
    fabric_from_hardware_knowledge,
    predict_joint_rates,
    predict_n_engine_rates,
)

# Live solo M5 Ultra Stage-1b calibration points (out_s1b_wcc_v1/summary.json).
_S1B_CPU_BW = 462.94
_S1B_ANE_512_BW = 63.97
_S1B_ANE_32_BW = 300.48


def _m5u_fabric():
    hw = reference_hw_knowledge("m5_ultra_80c")
    # Pass live measured M5 Ultra chip DRAM ceiling (1,228.8 GB/s) and GPU port ceiling (1,111.55 GB/s).
    base = replace(fabric_from_hardware_knowledge(hw, gpu_port_bw_gbs=1111.5520422825996, gpu_units=80), chip_bw_gbs=1228.8)
    return attach_aux_engines(base, cpu_bw_gbs=465.0, cpu_units=12, accel_bw_gbs=305.0, accel_units=2, accel_is_dma=True)


def test_whole_chip_joint_f_mape_and_all_13_s1b_points():
    f = _m5u_fabric()
    g1 = WorkloadDemand("m1_40tg", "gpu", 9.0245, 435.01, threads_or_tgs=40, is_primary_sla=True, max_stretch=1.15)
    g8 = WorkloadDemand("m8_160tg", "gpu", 3.5421, 1108.31, threads_or_tgs=160, is_primary_sla=True, max_stretch=1.15)
    ane512_1 = WorkloadDemand("ane512", "accel", 7.7537, _S1B_ANE_512_BW, threads_or_tgs=2)
    ane32_1 = WorkloadDemand("ane32", "accel", 6.4200, _S1B_ANE_32_BW, threads_or_tgs=2)
    cpu_1 = WorkloadDemand("cpu12", "cpu", 3.4791, _S1B_CPU_BW, threads_or_tgs=12)
    ane512_3 = WorkloadDemand("ane512_3", "accel", 8.8184, 62.50, threads_or_tgs=2)
    ane512_8 = WorkloadDemand("ane512_8", "accel", 3.9284, 56.12, threads_or_tgs=2)
    ane32_8 = WorkloadDemand("ane32_8", "accel", 2.5909, 276.54, threads_or_tgs=2)
    cpu_8 = WorkloadDemand("cpu12_8", "cpu", 3.5883, 448.85, threads_or_tgs=12)
    ane32_8_3 = WorkloadDemand("ane32_8_3", "accel", 3.6795, 134.81, threads_or_tgs=2)
    q4 = WorkloadDemand("qwen4_40tg", "gpu", 9.0165, 435.44, threads_or_tgs=40)
    pref = WorkloadDemand("prefill_m256", "gpu", 8.5012, 2.5, threads_or_tgs=576)
    g8_a = WorkloadDemand("m8_a", "gpu", 4.1821, 938.71, threads_or_tgs=160)
    g8_b = WorkloadDemand("m8_b", "gpu", 3.5392, 1111.55, threads_or_tgs=160)

    cases = [
        ((g1, ane512_1), 1.006825),
        ((g1, ane32_1), 1.022079),
        ((g1, cpu_1), 1.018335),
        ((g1, cpu_1, ane512_3), 1.028193),
        ((g8, ane512_8), 1.053722),
        ((g8, ane32_8), 1.165514),
        ((g8, cpu_8), 1.262346),
        ((g8, cpu_8, ane32_8_3), 1.366936),
        ((g1, q4), 1.046448),
        ((g1, q4), 1.047826),
        ((g1, pref), 1.783573),
        ((g1, pref), 1.815628),
        ((g8_a, g8_b), 1.676503),
    ]
    report = evaluate_joint_f_mape(f, cases)
    assert len(report["rows"]) == 13
    assert report["mape_pct"] <= 4.0, report


def test_opaque_renaming_invariance_and_three_vendor_behavior():
    f = _m5u_fabric()
    alias = {e.engine_id: f"eng_{idx}" for idx, e in enumerate(f.engines)}
    renamed = replace(f, engines=tuple(replace(e, engine_id=alias[e.engine_id]) for e in f.engines))
    a = WorkloadDemand("a", "gpu", 9.0, 435.0, threads_or_tgs=40)
    b = WorkloadDemand("b", "accel", 7.8, 64.0, threads_or_tgs=2)
    c = WorkloadDemand("c", "cpu", 3.5, 450.0, threads_or_tgs=12)
    assert predict_joint_rates(f, a, b) == predict_joint_rates(
        renamed, replace(a, name="x", engine_id=alias["gpu"]), replace(b, name="y", engine_id=alias["accel"]))
    assert predict_n_engine_rates(f, (a, b, c)) == predict_n_engine_rates(
        renamed,
        (replace(a, engine_id=alias["gpu"]), replace(b, engine_id=alias["accel"]), replace(c, engine_id=alias["cpu"])))

    # Partitioned SM-style hardware isolates reserved core counts cleanly.
    sm = fabric_from_hardware_knowledge(reference_hw_knowledge("h100_sm90"), has_core_partitioning=True)
    da = WorkloadDemand("dec", "gpu", 9.0, 0.0, threads_or_tgs=40, reserved_units=40)
    pb = WorkloadDemand("pref", "gpu", 8.5, 0.0, threads_or_tgs=576, reserved_units=92)
    rs = predict_joint_rates(sm, da, pb)
    assert math.isclose(rs.x_core, 1.0)
    assert rs.spatial_wins

    # Single-MXU hardware degrades concurrent same-engine requests cleanly and rejects staging spill.
    mxu = fabric_from_hardware_knowledge(reference_hw_knowledge("tpu_v6e_1"))
    m1 = WorkloadDemand("m1", "gpu", 5.0, 100.0, threads_or_tgs=1, staging_bytes=8 << 20)
    m2 = WorkloadDemand("m2", "gpu", 5.0, 100.0, threads_or_tgs=1, staging_bytes=8 << 20)
    rm = predict_joint_rates(mxu, m1, m2)
    assert (rm.x_core, rm.y_core, rm.spatial_wins) == (0.5, 0.5, False)
    spill = replace(m1, staging_bytes=1 << 40)
    assert decide_whole_chip_schedule(mxu, spill, m2).mode == "time_slice"


def test_mergeable_cohort_and_admission_gate():
    f = _m5u_fabric()
    b8_a = WorkloadDemand("b8a", "gpu", 1.586, 900.0, threads_or_tgs=50, shares_cold_weights=True, cohort_key="k")
    b8_b = WorkloadDemand("b8b", "gpu", 1.587, 900.0, threads_or_tgs=50, shares_cold_weights=True, cohort_key="k")
    assert decide_whole_chip_schedule(f, b8_a, b8_b, mergeable=True, merged_solo_ms=1.654).mode == "merge"
    assert decide_whole_chip_schedule(f, b8_a, b8_b, mergeable=True, merged_solo_ms=10.0).mode != "merge"

    # M=1 admits both CPU12 and ANE sp=512; M=8 admits ANE sp=512 only (gates off CPU12 and sp=32).
    g1 = WorkloadDemand("m1", "gpu", 9.02, 435.0, threads_or_tgs=40, is_primary_sla=True, max_stretch=1.08)
    g8 = WorkloadDemand("m8", "gpu", 3.54, 1108.0, threads_or_tgs=160, is_primary_sla=True, max_stretch=1.08)
    cpu = WorkloadDemand("cpu12", "cpu", 3.5, 450.0, threads_or_tgs=12)
    ane512 = WorkloadDemand("ane512", "accel", 7.75, 64.0, threads_or_tgs=2)
    ane32 = WorkloadDemand("ane32", "accel", 2.59, 276.5, threads_or_tgs=2)
    assert set(admit_bg_engines(f, g1, [cpu, ane512]).bg_admitted) == {"cpu", "accel"}
    assert admit_bg_engines(f, g8, [cpu, ane32]).bg_admitted == ()
    assert admit_bg_engines(f, g8, [cpu, ane32, ane512]).bg_admitted == ("accel",)


def test_bounded_prefill_tgs_and_stagger_pair_execution_mock():
    assert bounded_prefill_tgs(80, 40, 576) == 40
    assert bounded_prefill_tgs(80, 40, 12) == 12
    assert bounded_prefill_tgs(80, 100, 16) == 1

    calls = []

    class FakePairExt:
        def device_info(self):
            return {"supports_metal4": True, "is_quarantined": False, "live_episodes": 0}

        def is_quarantined(self):
            return False

        def compile_custom_pair_program(self, kernels, arm_a, arm_b, slots):
            self._mutable_bytes = sum(s["nbytes"] for s in slots if s.get("storage") != "weight_ro")
            calls.append(("compile", len(arm_a), len(arm_b), len(slots)))
            return ("prog", arm_a, arm_b)

        def open_episode(self, prog, bindings, queues):
            calls.append(("open", queues, len(bindings)))
            return {"closed": False}

        def submit_pair(self, ep, arm, dep_event):
            calls.append(("submit", arm, dep_event))
            return 1

        def wait(self, ep, seq, timeout_ms):
            return {"sequence": seq, "hw_a_ms": 1.0, "hw_b_ms": 1.0, "union_hw_ms": 1.05, "overlap_hw_ms": 0.95, "wall_ms": 1.1}

        def close_episode(self, ep):
            ep["closed"] = True
            return {"verified_zero": True, "verify_zero_status": 0, "wiped_bytes": self._mutable_bytes,
                    "allocation_count": 0, "residency_detached": True, "quarantine_triggered": False, "live_episodes": 0}

    profile = REFERENCE_TARGET_PROFILES["m5_ultra_80c"]
    model = qwen4_35b_a3b(layers=4, max_len=256)
    report = lower_stagger_plan(model, profile, B=4, M=4, ctx=256, runtime="direct_m4",
                                shares_cold_weights=False, force_mode=StaggerMode.MULTI_CB_ISOLATED,
                                build_tape=True)
    arm_a, arm_b, slots = stagger_pair_specs(report, profile)
    assert arm_a and arm_b and slots
    kernels = {
        "attn": {"source": "kernel void a(){}", "name": "a", "threads": (1, 1, 1)},
        "ffn": {"source": "kernel void f(){}", "name": "f", "threads": (1, 1, 1)},
    }
    res = execute_stagger_pair_plan(report, profile, kernels, ext=FakePairExt(), mode="2q")
    assert res["wipe"]["verified_zero"] and res["wipe"]["verify_zero_status"] == 0
    assert ("open", "2q", 0) in calls


def test_ane_gpu_bridge_single_wait_guard_and_phase_gated_helper():
    state = {"live_models": 0, "live_iosurfaces": 0, "live_events": 0, "quarantined": False, "armed": 0}

    class FakeBridgeExt:
        def device_info(self):
            return {"has_ane": True, "num_anes": 2, "num_ane_cores": 32, "arch_type": "h17g", **state}

        def compile_program(self, mil, blob, in_shape, out_shape):
            state["live_models"] += 1
            return (in_shape, out_shape)

        def unload_program(self, prog):
            state["live_models"] -= 1

        def open_bridge(self, programs, depth=4, scrub=True):
            state["live_iosurfaces"] += len(programs) * depth * 2
            state["live_events"] += len(programs) * depth
            return {"programs": programs, "depth": depth, "armed": False}

        def arm_single_shot(self, br, lane, input_bytes):
            assert not br["armed"]
            br["armed"] = True
            state["armed"] += 1
            return 7

        def trigger_gpu_roundtrip(self, br, ticket, use_m4_queue=False):
            assert br["armed"] and ticket == 7
            br["armed"] = False
            state["armed"] -= 1
            return {"gpu_rt_us": 103.3, "wall_us": 103.3, "output_bytes": bytearray(b"\x01\x02\x03\x04")}

        def run_autonomous_burst(self, br, inputs_list, depth=4):
            return {"outputs": [bytearray(b"\x05\x06") for _ in inputs_list],
                    "wall_us": 94.4 * len(inputs_list), "us_per_item": 94.4,
                    "lanes": len(br["programs"]), "depth": depth, "gpu_signaled_value": 1}

        def close_bridge(self, br):
            state["live_iosurfaces"] -= len(br["programs"]) * br["depth"] * 2
            state["live_events"] -= len(br["programs"]) * br["depth"]
            return {"wiped_slots": (0, 1), "verified_zero": True, "verify_zero_status": 0,
                    "wiped_bytes": 1024, "allocation_count": 4, "residency_detached": True,
                    "quarantine_triggered": False}

    fake = FakeBridgeExt()
    # Hard guard against max_unsatisfied_gpu_waits != 1
    with pytest.raises(ValueError):
        AneGpuBridge([object()], max_unsatisfied_gpu_waits=2, ext=fake)
    # Hard guard against > 12 CPU cores or per-visit ping-pong
    with pytest.raises(ValueError):
        PhaseGatedDraftHelper(cpu_cores=16)
    with pytest.raises(ValueError):
        PhaseGatedDraftHelper(per_visit_ping_pong=True)
    with pytest.raises(ValueError):
        PhaseGatedDraftHelper(fw_events_per_round=4)

    # Single-shot pre-arm + zero-wipe teardown + second concurrent arm rejected
    b1 = AneGpuBridge([("in", "out")], mode=BridgeMode.SINGLE_SHOT_PREARMED, depth=1, ext=fake)
    b2 = AneGpuBridge([("in", "out")], mode=BridgeMode.SINGLE_SHOT_PREARMED, depth=1, ext=fake)
    t1 = b1.arm_single_shot(0, b"\x00" * 8)
    with pytest.raises(RuntimeError):
        b2.arm_single_shot(0, b"\x00" * 8)
    res = b1.trigger_gpu_roundtrip(t1)
    assert res["gpu_rt_us"] == 103.3
    out_view = res["output_bytes"]
    rcpt = b1.close()
    assert rcpt.verified_zero and rcpt.verify_zero_status == 0
    assert all(x == 0 for x in out_view)
    b2.close()
    assert state["live_iosurfaces"] == 0 and state["live_events"] == 0 and state["armed"] == 0

    # Phase-gated autonomous burst with WholeChipFabric
    fab = _m5u_fabric()
    helper = PhaseGatedDraftHelper(fabric=fab, cpu_cores=12, fw_events_per_round=2)
    g1 = WorkloadDemand("m1", "gpu", 9.02, 435.0, threads_or_tgs=40, is_primary_sla=True, max_stretch=1.08)
    g8 = WorkloadDemand("m8", "gpu", 3.54, 1108.0, threads_or_tgs=160, is_primary_sla=True, max_stretch=1.08)
    cpu = WorkloadDemand("cpu12", "cpu", 3.5, 450.0, threads_or_tgs=12)
    ane512 = WorkloadDemand("ane512", "accel", 7.75, 64.0, threads_or_tgs=2)
    ane32 = WorkloadDemand("ane32", "accel", 2.59, 276.5, threads_or_tgs=2)
    assert helper.plan(phase="draft", sp=512, gpu_bw_saturated=False, primary=g1, cpu=cpu, ane=ane512) == DraftPlan(12, 2, 1)
    assert helper.plan(phase="decode_m8", sp=512, gpu_bw_saturated=True, primary=g8, cpu=cpu, ane=ane512) == DraftPlan(0, 2, 1)
    assert helper.plan(phase="decode_m8", sp=32, gpu_bw_saturated=True, primary=g8, cpu=cpu, ane=ane32) == DraftPlan(0, 0, 0)

    art = emit_linear_chain((np.zeros((64, 64), dtype=np.float16),), spatial=32)
    with compile_and_arm_mil(art, mode=BridgeMode.BURST_D4_AUTONOMOUS, lanes=2, depth=4, ext=fake) as br:
        out = helper.run_round(br, [b"\x00" * (64 * 32 * 2)] * 4, phase="draft", sp=32, gpu_bw_saturated=False,
                               cpu_work=lambda c: c * 2, primary=g1, cpu=cpu, ane=ane512)
        assert out["cpu_result"] == 24 and out["plan"].fw_events_per_round == 1
        assert len(out["burst"]["outputs"]) == 4
    assert state["live_models"] == 0 and state["live_iosurfaces"] == 0 and state["live_events"] == 0
