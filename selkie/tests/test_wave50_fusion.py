"""CPU verification for the Wave 50 functor ABI, guards and joint tile search."""
import ast
from copy import deepcopy
from dataclasses import asdict, fields, replace
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest

from selkie.contracts import OrderPolicy
from selkie.lower import contraction_functor as f, contraction_schedule as cs, physical_pricing
from selkie.lower.contraction_ir import (
    CodecPackLayout, CoissueMode, ContractionFamily, ContractionSchedule, ContractionSpec, EpilogueSpec,
)


L4, B300, MI, M5, TPU = map(cs.get_target_descriptor, (
    "l4_sm89", "b300_full_sm103", "gfx942", "m5_ultra_apple10", "tpu_v6e_1"))
MMA = ContractionFamily.MMA_MFMA
NAX = ContractionFamily.NAX_TCGEN05
BASE = ContractionSchedule(MMA, 64, 128, 32, 1, 4)
SMALL = replace(BASE, bm=16, bn=64)
BF = CodecPackLayout("bf16")
SPEC = ContractionSpec(16, 128, 128, BF)
Node = f.FunctorNode
X = Node("INPUT", (), "MK", "bf16", role="x")
R = Node("INPUT", (), "M", "f32", role="rstd")
GAMMA = Node("INPUT", (), "K", "bf16", role="gamma")
FULL = Node("FULL_K_REDUCE", (0,), "M", "f32")
AFFINE = Node("SCALE_AFFINE", (2, 1, 0), "MK", "f32", role="lhs", fence="bf16_fence_np")
PRO = f.PrologueDAG((X, R, GAMMA, AFFINE))
ACC = Node("INPUT", (), "MN", "f32", role="acc")
UP = replace(ACC, role="up")
DUAL = f.EpilogueDAG((ACC, UP, Node("DUAL_SWIGLU", (1, 0), "MN", "f32", fence="expf")))
LINEAR = Node("LINEAR_COMB", (0,), "MN", "f32")
BF162 = f.ScatterMode.ATOMIC_BF162
TWO = f.ScatterMode.ATOMIC_F32_TWOPASS
GATHER = f.ScatterMode.EXCLUSIVE_GATHER
SINGLE = f.MainloopSkeleton.SingleAcc_Unsplit
WARP = f.EpilogueSlot.WarpQuant


def quant(group=128, dtype="i8", **kwargs):
    return f.EpilogueDAG((ACC, Node("QUANT_INT8_TILE", (0,), "MN", dtype, group_size=group, **kwargs)))


def scatter(mode, top_k=4, idx_dtype="i32"):
    return f.EpilogueDAG((ACC, replace(R, role="weight"), replace(R, role="idx", dtype=idx_dtype),
                          Node("SCATTER_ADD", (2, 1, 0), "TN", "f32", scatter_mode=mode, top_k=top_k)))


def canonical_hash(payload):
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def test_alpha_invariant_dag_identity():
    for phase, dag in (("P", PRO), ("E", DUAL), ("E", quant()), ("E", scatter("atomic_bf162"))):
        # Rebuild using local bindings with different names and serialized enum values.
        renamed = type(dag)(tuple(Node(**asdict(node)) for node in dag.nodes))
        assert renamed == dag and renamed.digest() == dag.digest()
        assert f.functor_digest(dag) == canonical_hash([1, phase, asdict(dag)])
        assert set(asdict(dag)) == {"nodes"}
    assert f.functor_digest(None) == ""
    assert f.PrologueDAG((X,)).digest() != f.EpilogueDAG((X,)).digest()
    assert f.FunctorParams(ptr_aux0=1, alpha=2) != f.FunctorParams()
    assert "alpha" not in json.dumps(asdict(PRO)) and "ptr_" not in json.dumps(asdict(PRO))
    assert len({dag.digest() for dag in (quant(), quant(64), quant(dtype="fp8"),
                scatter(BF162), scatter(TWO), scatter(GATHER), DUAL, f.EpilogueDAG((ACC, LINEAR)))}) == 8
    assert PRO.nodes[-1].op is f.FunctorOpKind.SCALE_AFFINE
    assert X.coord is f.TileCoord.MK and scatter("atomic_bf162").nodes[-1].scatter_mode is BF162


@pytest.mark.parametrize("kwargs", [
    dict(ptr_aux0=-1), dict(ptr_idx=True), dict(ptr_aux1=1.), dict(alpha=False), dict(eps="0"),
    dict(alpha=float("inf")), dict(alpha=float("nan")), dict(eps=float("-inf")),
])
def test_bad_params(kwargs):
    with pytest.raises(ValueError, match="^bad_functor$"):
        f.FunctorParams(**kwargs)


@pytest.mark.parametrize("kwargs", [
    dict(op="other"), dict(coord="Q"), dict(args=[]), dict(args=(True,)), dict(args=(-1,)),
    dict(group_size=True), dict(top_k=False), dict(pre_quant_fence=1), dict(role=None),
    dict(dtype=0), dict(act=[]), dict(fence=3), dict(scatter_mode="other"),
])
def test_bad_node_fields(kwargs):
    with pytest.raises(ValueError, match="^bad_functor$"):
        replace(ACC, **kwargs)


@pytest.mark.parametrize("build", [
    lambda: f.PrologueDAG(()), lambda: f.EpilogueDAG([ACC]), lambda: f.PrologueDAG((None,)),
    lambda: f.EpilogueDAG((ACC, replace(LINEAR, args=(1,)))),
    lambda: f.EpilogueDAG((ACC, UP, LINEAR)), lambda: f.EpilogueDAG(PRO.nodes),
    lambda: f.PrologueDAG(DUAL.nodes), lambda: f.PrologueDAG((X, replace(FULL, coord="K"))),
    lambda: f.PrologueDAG((R, FULL)), lambda: f.PrologueDAG((R, X, GAMMA, AFFINE)),
    lambda: f.PrologueDAG((X, R, GAMMA, replace(AFFINE, role=""))),
    lambda: f.EpilogueDAG((ACC, R, DUAL.nodes[-1])), lambda: f.EpilogueDAG((ACC, DUAL.nodes[-1])),
    lambda: f.EpilogueDAG((ACC, replace(LINEAR, dtype="bf16"))),
    lambda: f.EpilogueDAG((ACC, UP, UP, replace(LINEAR, args=(2, 1, 0)))),
    lambda: f.EpilogueDAG((replace(ACC, role=""),)), lambda: f.EpilogueDAG((ACC, replace(UP, args=(0,)))),
    lambda: quant(7), lambda: quant(dtype="f32"), lambda: scatter(TWO, idx_dtype="i64"),
    lambda: scatter(TWO, 0), lambda: scatter(None),
])
def test_bad_dags(build):
    with pytest.raises(ValueError, match="^bad_functor$"):
        build()


@pytest.mark.parametrize("bad", [
    replace(ACC, dtype="nonsense"), replace(ACC, role="a-b"), replace(ACC, role="1x"),
    replace(ACC, role="two words"), replace(ACC, role="λ"),
])
def test_input_types_and_identifiers(bad):
    with pytest.raises(ValueError, match="^bad_functor$"):
        f.EpilogueDAG((bad,))


@pytest.mark.parametrize("dag,index", [
    (f.PrologueDAG((X, FULL)), 0), (PRO, 1), (DUAL, 1), (f.EpilogueDAG((ACC, LINEAR)), 0),
    (quant(), 0), (scatter(TWO), 0), (scatter(GATHER), 1),
])
def test_float_operand_required(dag, index):
    nodes = list(dag.nodes)
    nodes[index] = replace(nodes[index], dtype="i8")
    with pytest.raises(ValueError, match="^bad_functor$"):
        type(dag)(tuple(nodes))


@pytest.mark.parametrize("kwargs", [
    dict(group_size=32), dict(pre_quant_fence=False), dict(scatter_mode=GATHER),
    dict(top_k=4), dict(act="relu"), dict(fence="rne"),
])
def test_unrelated_attrs(kwargs):
    with pytest.raises(ValueError, match="^bad_functor$"):
        f.EpilogueDAG((replace(ACC, **kwargs),))
    with pytest.raises(ValueError, match="^bad_functor$"):
        f.EpilogueDAG((ACC, replace(LINEAR, role="acc")))


def test_spec_and_schedule_identity():
    spec = ContractionSpec(1, 2, 3, CodecPackLayout("fp8"))
    assert len(fields(ContractionSpec)) == 13 and len(fields(spec)) == 11
    # Captured at 4d89944 before the new fields were added.
    assert spec.digest() == "3aebc11efb2ec59a59817b90582e3cafe47924052ff6c9e7ff845612998a21b6"
    assert cs.ScheduleCandidate(BASE).schedule_id == "d5438aa2c893b593eed2c6e3f6449236e2ab7b4e16c6adc3177645f7110c573c"
    for field, dag in (("prologue_digest", PRO), ("epilogue_digest", quant())):
        fused = replace(spec, **{field: dag.digest()})
        assert fused.digest() == canonical_hash({**asdict(spec), field: dag.digest()})
        assert fused.digest() != spec.digest() and replace(fused) == deepcopy(fused) == fused
        assert cs.build_cache_key(fused, L4)[0] != cs.build_cache_key(spec, L4)[0]
        for bad in ("x" * 64, "a" * 63, None, False):
            with pytest.raises(ValueError):
                replace(spec, **{field: bad})
    p = f.encode_fused_slot(SINGLE, "ScaleAffineReg", 3, PRO.digest())
    e = f.encode_fused_slot(SINGLE, WARP, 1, quant().digest())
    assert e == json.dumps([1, SINGLE.value, WARP.value, 1, quant().digest()], separators=(",", ":"))
    assert f.decode_fused_slot(e) == (SINGLE.value, WARP.value, 1, quant().digest())
    fused = replace(BASE, prologue_ops=(p,), epilogue_ops=(e,))
    assert ContractionSchedule.from_dict(json.loads(json.dumps(asdict(fused)))) == fused
    assert cs.ScheduleCandidate(fused).schedule_id != cs.ScheduleCandidate(BASE).schedule_id


@pytest.mark.parametrize("entry", [
    "bad", None, "[]", "{}", '[true,"SingleAcc_Unsplit","WarpQuant",0,"' + "f"*64 + '"]',
    json.dumps([2, SINGLE, WARP, 1, "a"*64]), json.dumps([1, SINGLE, WARP, False, "a"*64]),
    json.dumps([1, SINGLE, "bad", 0, "a"*64]), json.dumps([1, "bad", WARP, 0, "a"*64]),
    json.dumps([1, SINGLE, WARP, 1, "z"*64]),
])
def test_bad_slots(entry):
    with pytest.raises(ValueError, match="^bad_functor$"):
        f.decode_fused_slot(entry)
    with pytest.raises(ValueError, match="^bad_functor$"):
        f.encode_fused_slot(SINGLE, WARP, -1, "a"*64)


@pytest.mark.parametrize("g", [8, 16, 32, 64, 128])
def test_warp_quant_groups(g):
    assert f.check_quant_legality(g, bn=128, n=4096, codec_group_size=g) is None
    assert f.check_quant_legality(g, bn=128, n=4096, codec_group_size=2*g) == "quant_group"
    assert f.check_quant_legality(g, bn=127, n=4096) == "quant_group"
    assert f.check_quant_legality(g, bn=128, n=4095) == "quant_group"
    assert f.check_quant_legality(g, bn=128, n=4096, pre_quant_fence=False) == "numeric_fence"
    assert f.check_quant_legality(g, bn=128, n=4096, pre_quant_fence=False, loose=True) is None
    score = cs.score_functor_gain(SPEC, BASE, L4, epi=quant(g))
    assert score.n_bar == score.epi_bytes == 0
    assert score.fused_io_bytes == SPEC.m * (SPEC.n + 4 * (SPEC.n // g))


def test_quant_and_dual_numeric_firewalls():
    assert f.check_quant_legality(128, bn=128, n=4096, warps_m=2, warps_n=2) == "warp_split"
    assert cs.check_functor_admissibility(SPEC, BASE, L4, epi=quant(), warps_m=2, warps_n=2) == "warp_split"
    assert cs.check_functor_admissibility(replace(SPEC, rhs_layout=CodecPackLayout("q4_g64")),
                                          BASE, L4, epi=quant()) == "quant_group"
    for epi in (quant(pre_quant_fence=False), quant(fence="rcp_mul"), quant(fence="unfenced"),
                quant(fence="no_rne"), quant(fence="fp16_rne"), quant(fence="RNE"),
                *(f.EpilogueDAG((ACC, UP, replace(DUAL.nodes[-1], fence=tag)))
                  for tag in ("__expf", "fast_exp", "approx_exp"))):
        for order in OrderPolicy:
            assert cs.check_functor_admissibility(SPEC, BASE, L4, epi=epi, order=order) == "numeric_fence"
        assert cs.check_functor_admissibility(replace(SPEC, approx_firewall=False), BASE, L4, epi=epi,
                                              order=OrderPolicy.BOUNDED) is None
    for tag in ("", "rne", "fdiv.rn.f32", "pre_quant_rne_fdiv_rn", "fdiv_rn"):
        assert cs.check_functor_admissibility(SPEC, BASE, L4, epi=quant(fence=tag)) is None
    for tag in ("", "expf", "strict_expf", "fp32_expf"):
        epi = f.EpilogueDAG((ACC, UP, replace(DUAL.nodes[-1], fence=tag)))
        assert cs.check_functor_admissibility(SPEC, BASE, L4, epi=epi) is None


def test_topology_and_schedule_validation():
    check = cs.check_functor_admissibility
    for kwargs in (dict(warps_m=2), dict(warps_n=2), dict(warps_m=1, warps_n=2)):
        assert check(SPEC, BASE, L4, epi=quant(32), **kwargs) == "warp_split"
        score = cs.score_functor_gain(SPEC, BASE, L4, epi=quant(), fused_alu_us=100, **kwargs)
        assert score.reject_reason == "warp_split"
    vector = replace(SMALL, family=ContractionFamily.REG_VEC)
    assert check(SPEC, vector, L4) == vector.dispatch_rejection != ""
    assert cs.score_functor_gain(SPEC, vector, L4).reject_reason == vector.dispatch_rejection
    assert check(SPEC, replace(BASE, family=NAX), L4) == "ineligible_family"
    asymmetric = replace(SPEC, lhs_dtype="f16")
    assert check(asymmetric, replace(BASE, transpose_mn=True), L4) == "transpose_mn requires symmetric unpacked operands"
    limited = replace(L4, wave_bw_table={1: .5})
    assert cs.score_functor_gain(SPEC, BASE, limited, epi=quant()).waves_per_simd > 1


def test_prologue_strategies():
    opts = dict(m=16, n=128, k=128, bm=16, bn=128, sram_free_bytes=4096, issue_us=1.,
                b_tier_bytes_us=1e6, r_valu_ops_us=1e6)

    def strategy(pro=PRO, **changes):
        return f.classify_prologue_strategy(pro, **(opts | changes))

    assert strategy(None) == ("identity", None)
    assert strategy(f.PrologueDAG((X, FULL))) == ("full_k_in_sram", None)
    full = f.PrologueDAG((X, FULL, GAMMA, AFFINE))
    assert strategy(full) == ("rf_pass", None)
    for change in (dict(split_k=2), dict(n=129), dict(sram_free_bytes=4095)):
        assert strategy(full, **change) == ("reject", "full_k")
    assert cs.check_functor_admissibility(SPEC, SMALL, L4, pro=full) == "full_k"
    assert strategy(store_materialized=True) == ("reuse_store", None)
    for change in (dict(m=128), dict(m=96), dict(fanout=2)):
        assert strategy(**change) == ("hoist_r1", None)
    assert strategy(m=64) == ("rf_pass", None)
    assert strategy(rf_pass=False, specialized_sts=True, has_fence_proxy_async=True) == ("rf_pass", None)
    for change in (dict(rf_pass=False), dict(rf_pass=False, specialized_sts=True), dict(stages_fit_cap=False),
                   dict(has_residency_cliff=True), dict(async_loss_us=2.), dict(r_valu_ops_us=1.)):
        assert strategy(**change) == ("reject", "affine")
    assert cs.check_functor_admissibility(SPEC, SMALL, L4, pro=PRO, stages=100) == "affine"


def test_affine_fences_and_hoist():
    check = cs.check_functor_admissibility
    for fence in ("bf16_fence_np", "bf16_fence", "fp16_rne"):
        dag = f.PrologueDAG((X, R, GAMMA, replace(AFFINE, fence=fence)))
        assert check(SPEC, SMALL, L4, pro=dag) is None
    unfenced = f.PrologueDAG((X, R, GAMMA, replace(AFFINE, fence="")))
    for kwargs in (dict(pro=unfenced), dict(gamma_folded=True), dict(standalone_fence_removed=True)):
        assert check(SPEC, SMALL, L4, **kwargs) == "numeric_fence"
        assert check(replace(SPEC, approx_firewall=False), SMALL, L4, order=OrderPolicy.BOUNDED,
                     **kwargs) is None
    hoist = replace(SMALL, hoist_zero_point=True, hoist_bias=128)
    spec = replace(SPEC, approx_firewall=False, rhs_layout=CodecPackLayout("awq_u4"),
                   numeric=replace(SPEC.numeric, rtol=.01))
    assert check(spec, hoist, L4, pro=PRO) == "numeric_fence"
    assert check(spec, hoist, L4, pro=PRO, order=OrderPolicy.BOUNDED) is None
    assert check(spec, hoist, L4, pro=unfenced, order=OrderPolicy.BOUNDED) == "numeric_fence"
    assert check(spec, replace(hoist, hoist_bias=1), L4, order=OrderPolicy.BOUNDED) == "numeric_fence"
    dual = replace(spec, rhs_up_layout=BF, epilogue=EpilogueSpec("dual_swiglu"))
    assert check(dual, hoist, L4, order=OrderPolicy.BOUNDED) == "hoisting requires whole AWQ groups"


def test_g4c_mpp_execution_scope():
    for arch in ("apple10", "Metal4", "mpp"):
        assert f.check_mpp_execution_scope(arch, "execution_simdgroups<4>", 16, 16) == "mpp_execution_scope"
        for scope in ("uniform", "execution_simdgroup"):
            assert f.check_mpp_execution_scope(arch, scope, 16, 8) is None
            assert f.check_mpp_execution_scope(arch, scope, 8, 16) is None
            assert f.check_mpp_execution_scope(arch, scope, 8, 8) == "mpp_execution_scope"
            assert f.check_mpp_execution_scope(arch, scope, 8, 8, is_matrix=False) is None
    assert f.check_mpp_execution_scope("sm89", "divergent", 8, 8) is None
    assert cs.check_functor_admissibility(SPEC, SMALL, M5,
        execution_scope="if(sg<4) execution_simdgroups<4>") == "mpp_execution_scope"


@pytest.mark.parametrize("target", [L4, B300, MI, M5, TPU])
def test_scatter_by_target(target):
    check = cs.check_functor_admissibility
    assert check(SPEC, SMALL, target, epi=scatter(GATHER)) is None
    assert check(SPEC, SMALL, target, epi=scatter(GATHER), fixed_rank=False) == "scatter"
    loose = replace(SPEC, approx_firewall=False)
    for mode in (BF162, TWO):
        assert check(SPEC, SMALL, target, epi=scatter(mode), order=OrderPolicy.BOUNDED) == "scatter"
        for order in (OrderPolicy.EXACT, OrderPolicy.ORDERED):
            assert check(loose, SMALL, target, epi=scatter(mode), order=order) == "scatter"
        allowed = target in (MI, B300) or (target == L4 and mode == TWO)
        reason = check(loose, SMALL, target, epi=scatter(mode), order=OrderPolicy.BOUNDED)
        assert reason == (None if allowed else "scatter")
        assert check(loose, SMALL, target, epi=scatter(mode), order=OrderPolicy.BOUNDED,
                     t_tokens=1 << 30) == "scatter"
    assert check(loose, SMALL, target, epi=scatter(TWO, 3), order=OrderPolicy.BOUNDED) == "scatter"


def test_scatter_capacity_and_traffic():
    opts = dict(t=13, n=10, b_atomic=2, top_k=4, l2_bytes=400, loose=True)
    for arch in ("sm_90", "sm90a", "sm_103", "sm103a", "gfx942"):
        assert f.check_scatter_legality(BF162, target_arch=arch, **opts) is None
        assert f.check_scatter_legality(BF162, target_arch=arch, **(opts | dict(l2_bytes=399))) == "scatter"
    for arch in ("sm89", "sm80", "apple10", "metal4", "tpu_v6e"):
        assert f.check_scatter_legality(BF162, target_arch=arch, **opts) == "scatter"
    assert f.check_scatter_legality(TWO, target_arch="sm90", is_tpu=True, **opts) == "scatter"
    counts = dict(t=4, n=128, top_k=4)
    assert f.scatter_traffic_bytes(GATHER, **counts) == (8192, 1)
    assert f.scatter_traffic_bytes(TWO, **counts) == (5120, 1)
    assert f.scatter_traffic_bytes(BF162, **counts) == (0, 0)
    assert f.scatter_traffic_bytes(BF162, charge_zero_init=True, **counts) == (1024, 0)
    for mode, extra, launches, rmw in ((BF162, 0, 1, 8192), (TWO, 5120, 0, 16384), (GATHER, 8192, 0, 0)):
        score = cs.score_functor_gain(replace(SPEC, approx_firewall=False), SMALL, B300,
                                      epi=scatter(mode), t_tokens=4, order=OrderPolicy.BOUNDED)
        assert (score.extra_bytes, score.saved_launches, score.atomic_rmw_bytes) == (extra, launches, rmw)


def test_rebalanced_dual_prefill():
    spec = ContractionSpec(1024, 12288, 4096, BF, rhs_up_layout=BF, epilogue=EpilogueSpec("dual_swiglu"))
    overlay = cs.functor_target_overlay(L4)
    assert (L4.l2_bytes, L4.sram_pool_bytes, L4.sram_cap_bytes) == (0, None, 49152)
    assert (overlay.l2_bytes, overlay.sram_pool_bytes, overlay.reserved_sram_bytes,
            overlay.sram_cap_bytes) == (48 << 20, 102400, 1024, 101376)
    reports = {(64, 128, 4): cs.CompilerResourceReport(244, 0, 51200),
               (128, 64, 8): cs.CompilerResourceReport(125, 0, 40960)}
    winner, (wide, tall) = cs.select_rebalanced_schedule(spec, BASE, L4, epi=DUAL, reports=reports)
    assert (wide.waves_per_simd, wide.eta_math, wide.reject_reason) == (1, .52, "occupancy")
    assert (tall.waves_per_simd, tall.eta_math, tall.reject_reason) == (4, 1., None)
    assert winner == tall and winner.gain_us > 0
    assert winner.saved_bytes == 4 * 1024 * 12288 * 2 and winner.fused_io_bytes == 1024 * 12288 * 2
    assert winner.saved_launches == 1
    for score, groups in ((wide, 1), (tall, 2)):
        s = score.candidate_schedule
        report = reports[s.bm, s.bn, s.waves_tg]
        res, reason = cs.compute_functor_residency(s, L4, regs_per_thread=report.regs, lds_bytes=report.lds_bytes)
        assert res.resident_tgs_core == groups and reason is None
    assert cs.select_rebalanced_schedule(spec, BASE, L4, epi=DUAL)[0] == winner


def test_quant_barrier_crossover_and_preserved_group():
    spec = ContractionSpec(512, 4096, 4096, BF)
    opts = dict(epi=quant(), standalone_alu_us=12.2, fused_alu_us=4., serial_drain_us=1.4)
    winner, (local, narrow) = cs.select_rebalanced_schedule(spec, BASE, L4, **opts)
    assert winner == local and local.gain_us == pytest.approx(10.)
    assert local.h_l2 == 1. and local.b_tier_bytes_us == 1_900_000
    assert (local.n_bar, local.epi_bytes, local.saved_bytes) == (0, 0, 8 << 20)
    assert local.fused_io_bytes == 512 * (4096 + 4 * 32)
    assert narrow.reject_reason == "quant_group"
    winner, (split, _) = cs.select_rebalanced_schedule(spec, BASE, L4, warps_m=2, warps_n=2, **opts)
    assert winner is None and split.gain_us < 0 and split.reject_reason == "no_gain"
    assert split.n_bar == 2 and split.epi_bytes == 1024
    assert split.stall_us == pytest.approx(5 * (2 * 2.4 + 1024 / (7500e3 / 58)) + 4.)
    assert cs.check_functor_admissibility(spec, BASE, L4, cost=split) == "no_gain"
    assert cs.check_functor_admissibility(spec, BASE, L4, cost=0) == "no_gain"


def test_residual_and_tile_search():
    res = replace(ACC, role="residual", dtype="bf16")
    epi = f.EpilogueDAG((ACC, res, replace(LINEAR, args=(1, 0))))
    score = cs.score_functor_gain(SPEC, SMALL, L4, epi=epi)
    size = SPEC.m * SPEC.n * 2
    assert score.saved_bytes == 3 * size and score.saved_launches == 1
    assert score.fused_io_bytes == 2 * size
    bias = replace(R, role="bias", coord="N")
    both = f.EpilogueDAG((ACC, bias, res, replace(LINEAR, args=(2, 1, 0))))
    assert cs.score_functor_gain(SPEC, SMALL, L4, epi=both).fused_io_bytes == 2 * size + 2 * SPEC.n
    winner, scores = cs.select_rebalanced_schedule(SPEC, SMALL, L4, epi=epi, standalone_alu_us=1000)
    assert winner.gain_us == max(b.gain_us for b in scores)
    for s in (replace(BASE, bn=8), replace(BASE, waves_tg=32)):
        assert len(cs.select_rebalanced_schedule(SPEC, s, L4, epi=epi)[1]) == 1


def test_tmem_and_compiler_limits():
    target = replace(B300, arch="sm_103")
    s = replace(BASE, family=NAX)
    report = cs.CompilerResourceReport(32, 0, 0, tmem_cols=512)
    assert cs.check_compiler_report(report, target) == (True, "")
    assert cs.compute_functor_residency(s, target, regs_per_thread=32,
                                        compiler_report=report)[0].resident_tgs_core == 1
    too_many = replace(report, tmem_cols=513)
    assert cs.check_compiler_report(too_many, target) == (False, "tmem_cols_exceeds_512")
    assert cs.check_functor_admissibility(SPEC, s, target, report=too_many) == "tmem"
    for bad in (-1, True, 1.5):
        with pytest.raises(ValueError):
            replace(report, tmem_cols=bad)
    res, reason = cs.compute_functor_residency(s, target, regs_per_thread=32, dual_acc=2)
    assert (res.reg_quantum_rounded, res.resident_tgs_core, res.waves_per_simd, reason) == (48, 2, 2, None)
    assert cs.compute_functor_residency(replace(s, bn=264), target,
                                         regs_per_thread=32, dual_acc=2)[1] == "tmem"
    under = replace(report, tmem_cols=32)
    assert cs.compute_functor_residency(replace(s, bn=264), target, regs_per_thread=32,
                                        dual_acc=2, compiler_report=under)[1] == "tmem"
    for family in (MMA, ContractionFamily.REG_VEC):
        other = replace(BASE, family=family, bm=8, bn=264)
        for evidence in (None, too_many):
            res, reason = cs.compute_functor_residency(other, target, regs_per_thread=32,
                                                        dual_acc=2, compiler_report=evidence)
            assert reason is None and res.reg_quantum_rounded == 32 and res.resident_tgs_core > 2
    for change in (dict(spill_bytes=1), dict(lds_bytes=300000), dict(regs=256), dict(active_waves=0)):
        assert cs.check_functor_admissibility(SPEC, s, target, report=replace(report, **change)) == "resources"
    assert cs.eta_math(1, target, NAX) == cs.eta_math(1, TPU, MMA) == 1.
    assert cs.eta_math(2, L4, MMA) == .76


def test_legacy_report_pickle_state():
    report = cs.CompilerResourceReport(32, 0, 512, 4, 12)
    for state in ([32, 0, 512, 4, 12], (32, 0, 512, 4, 12)):
        restored = object.__new__(cs.CompilerResourceReport)
        restored.__setstate__(state)
        assert restored == report and restored.tmem_cols == 0
    current = replace(report, tmem_cols=256)
    assert pickle.loads(pickle.dumps(current)) == current


def test_cdna_unified_pool():
    assert MI.l2_bytes == 0 and cs.functor_target_overlay(MI).l2_bytes == 256 << 20
    for evidence in (None, cs.CompilerResourceReport(160, 0, 0)):
        opts = dict(regs_per_thread=160, compiler_report=evidence)
        implicit = cs.compute_functor_residency(BASE, MI, **opts)
        assert implicit == cs.compute_functor_residency(BASE, MI, acc_regs=0, **opts)
        assert implicit[0].waves_per_simd == 3
    regs, lds, acc = cs._functor_allocations(SPEC, BASE, MI, 2)
    assert acc == 64 and regs == cs.estimate_registers(BASE, SPEC, MI) - 32
    assert cs._functor_resources(SPEC, BASE, MI, 2, None) == cs.compute_functor_residency(
        BASE, MI, regs_per_thread=regs, lds_bytes=lds, acc_regs=acc, dual_acc=2)
    for vgpr, agpr, waves in ((160, 8, 3), (160, 9, 2), (256, 256, 1), (257, 1, 0), (1, 257, 0)):
        res, reason = cs.compute_functor_residency(BASE, MI, regs_per_thread=vgpr, acc_regs=agpr)
        assert res.waves_per_simd == waves and reason == (None if waves else "resources")
        report = cs.CompilerResourceReport(vgpr, 0, 0, acc_regs=agpr)
        res, reason = cs.compute_functor_residency(BASE, MI, regs_per_thread=1, compiler_report=report)
        assert res.waves_per_simd == waves and reason == (None if waves else "resources")


def test_apple_coissue_and_drain():
    assert cs.functor_target_overlay(M5) == M5
    assert cs.default_serial_drain_us(M5) == 7. and M5.bar_us == .05
    assert cs.default_serial_drain_us(L4) == 0.
    hw = SimpleNamespace(sync=SimpleNamespace(serial_drain_us=1.25))
    assert cs.default_serial_drain_us(M5, hw) == 1.25
    for regs, lds in ((129, 0), (128, 16385)):
        assert cs.compute_functor_residency(SMALL, M5, regs_per_thread=regs, lds_bytes=lds)[1] == "resources"
    assert cs.eta_math(1, M5, MMA) == .52 and cs.eta_math(1, M5, NAX) == 1.
    for dtype, phi in (("fp32", .870), ("f32", .870), ("f16", .697), ("fp16", .697), ("bf16", .697)):
        assert cs.coissue_overlap_phi(M5, dtype) == phi and cs.coissue_overlap_phi(L4, dtype) == 0.
    s = replace(SMALL, family=NAX, coissue_mode=CoissueMode.SAME_TG_SIMT_EPILOGUE)
    score = cs.score_functor_gain(SPEC, s, M5, epi=quant(64), fused_alu_us=10., standalone_alu_us=1.)
    assert score.stall_us == pytest.approx(3.03) and score.saved_us == pytest.approx(8.43)
    assert score.h_l2 == 0 and score.b_tier_bytes_us == M5.dram_gbs * 1000


def test_pricing_calls_physical_model(monkeypatch):
    calls = []
    original = physical_pricing.read_bandwidth_gbs

    def spy(size, profile, *, pressure_bytes, rw):
        calls.append((size, profile.l2_bytes, pressure_bytes, rw))
        return original(size, profile, pressure_bytes=pressure_bytes, rw=rw)

    monkeypatch.setattr(physical_pricing, "read_bandwidth_gbs", spy)
    target = cs.functor_target_overlay(L4)
    full = target.l2_bytes
    for live, hit in ((0, 0.), (1, 1.), (full, .65), (4 * full, .1625)):
        gbs, h = cs._read_tier_bandwidth_gbs(live, target)
        assert h == hit and gbs == pytest.approx(1 / (h / L4.l2_gbs + (1 - h) / L4.dram_gbs))
        assert calls[-2:] == [(full, full, 0, True), (2 * full, full, 0, True)]
    assert cs.tier_bandwidth_bytes_per_us(1, M5, rw=False) == (M5.dram_gbs * 1000, 0.)
    assert calls[-1] == (0, 0, 0, False)


def test_one_byte_cache_exact_mixing():
    target = replace(L4, l2_bytes=1)
    bw, hit = cs._read_tier_bandwidth_gbs(1, target)
    assert hit == .65 and bw == 1 / (.65 / target.l2_gbs + .35 / target.dram_gbs)
    assert cs._read_tier_bandwidth_gbs(1, target, alpha_pin=1) == (target.l2_gbs, 1.)
    slow = replace(target, l2_gbs=100.)
    assert cs._read_tier_bandwidth_gbs(0, slow) == (100., 0.)
    assert cs._read_tier_bandwidth_gbs(1, slow) == pytest.approx((100., .65))


@pytest.mark.parametrize("phase,dag", [("prologue", PRO), ("epilogue", quant())])
def test_digest_requires_slots_and_registration(phase, dag):
    spec = replace(SPEC, **{phase + "_digest": dag.digest()})
    assert cs.check_functor_admissibility(spec, BASE, L4, **{phase[:3]: dag}) == "digest_mismatch"
    candidate = cs.ScheduleCandidate(BASE, implementation_id="plain")
    reg = cs.RegisteredImplementation(L4.name, spec.digest(), candidate, "m16n8")
    assert cs.verify_registered_functor_digests(spec, reg) == "digest_mismatch"
    assert cs._estimate(spec, candidate, L4, True, registered=reg).reject_reason == "digest_mismatch"
    assert cs.native_rejection(spec, BASE, L4.arch) == "unregistered_functor"
    for s in (BASE, replace(BASE, family=ContractionFamily.REG_VEC, bm=8)):
        estimate = cs.estimate_schedule_cost(spec, s, L4)
        assert not estimate.feasible and estimate.reject_reason == "unregistered_functor"
    with pytest.raises(ValueError, match="unregistered_functor"):
        cs._envelope_point(spec, L4, cs.RooflineParams(270., 108., 1e6), [candidate], (), None, None, True)


def test_slot_compatibility():
    def check(dag, slot, index, skeleton=SINGLE, split_k=1):
        entry = f.encode_fused_slot(skeleton, slot, index, dag.digest())
        pro = isinstance(dag, f.PrologueDAG)
        s = replace(BASE, split_k=split_k, **{"prologue_ops" if pro else "epilogue_ops": (entry,)})
        return cs.check_functor_admissibility(SPEC, s, L4, **{"pro" if pro else "epi": dag})

    assert check(PRO, "Identity", 0) is None
    assert check(PRO, "ScaleAffineReg", 3) is None
    assert check(PRO, "ScaleAffineReg", 0) == check(PRO, "Identity", 3) == "digest_mismatch"
    assert check(quant(), "LinearComb", 0) == check(quant(), WARP, 0) == "digest_mismatch"
    assert check(quant(), "WeightedScatter", 1) == "digest_mismatch"
    assert check(scatter(GATHER), "WeightedScatter", 3) is None
    assert check(f.EpilogueDAG((ACC, LINEAR)), "LinearComb", 1) is None
    assert check(DUAL, "LinearComb", 2) == "digest_mismatch"
    for skeleton in ("DualAcc_PairedRHS", "AsyncCoissue"):
        assert check(DUAL, "LinearComb", 2, skeleton) is None
    assert check(quant(), WARP, 1, "SplitK_Stage1") == "digest_mismatch"
    assert check(quant(), "PartialF32Store", 1) == "digest_mismatch"
    assert check(quant(), "PartialF32Store", 1, SINGLE, 2) == "digest_mismatch"
    assert check(quant(), "PartialF32Store", 2, "SplitK_Stage1", 2) == "digest_mismatch"


@pytest.mark.parametrize("epi", [quant(), scatter(GATHER), f.EpilogueDAG((ACC, LINEAR)), DUAL])
def test_split_gain_defers_terminal_work(epi):
    spec = replace(SPEC, epilogue_digest=epi.digest())
    if epi == DUAL:
        spec = replace(spec, rhs_up_layout=BF, epilogue=EpilogueSpec("dual_swiglu"))
    slot = f.encode_fused_slot("SplitK_Stage1", "PartialF32Store", len(epi.nodes) - 1, epi.digest())
    s = replace(BASE, split_k=2, epilogue_ops=(slot,))
    report = cs.CompilerResourceReport(32, 0, 0)
    score = cs.score_functor_gain(spec, s, L4, epi=epi, report=report, base_report=report,
                                  serial_drain_us=3., standalone_alu_us=100., fused_alu_us=10.)
    cost = 2 * spec.workspace_bytes(s) / (1000 * L4.dram_gbs) + L4.issue_us + 3.
    assert score.saved_bytes == score.saved_launches == score.saved_us == score.stall_us == 0
    assert score.atomic_rmw_bytes == score.extra_bytes == score.n_bar == 0
    assert score.gain_us == pytest.approx(-cost) and score.reject_reason == "no_gain"


def test_split_k_and_registered_digests():
    epi = quant()
    split = f.MainloopSkeleton.SplitK_Stage1
    partial = f.EpilogueSlot.PartialF32Store
    assert f.resolve_slot_skeleton(SINGLE, dual=True) == (f.MainloopSkeleton.DualAcc_PairedRHS, None)
    assert f.resolve_slot_skeleton(SINGLE, dual=True, split_k=2) == (split, partial)
    assert f.resolve_slot_skeleton(split) == (split, partial)
    spec = replace(SPEC, epilogue_digest=epi.digest())
    bad = replace(BASE, split_k=2, epilogue_ops=(f.encode_fused_slot(split, WARP, 1, epi.digest()),))
    good = replace(bad, epilogue_ops=(f.encode_fused_slot(split, partial, 1, epi.digest()),))
    check = cs.check_functor_admissibility
    empty = replace(BASE, split_k=2)
    assert check(SPEC, empty, L4, epi=epi) == check(spec, empty, L4) == "split_k_epilogue"
    assert check(spec, bad, L4, epi=epi) == "split_k_epilogue"
    assert check(spec, good, L4, epi=epi) is None
    assert check(spec, good, L4, epi=quant(64)) == check(spec, good, L4) == "digest_mismatch"
    assert check(replace(spec, prologue_digest=PRO.digest()), good, L4, epi=epi) == "digest_mismatch"
    wrong = replace(BASE, epilogue_ops=(f.encode_fused_slot(SINGLE, WARP, 1, quant(64).digest()),))
    assert check(spec, wrong, L4, epi=epi) == "digest_mismatch"
    for s, reason in ((wrong, "digest_mismatch"), (good, None)):
        candidate = cs.ScheduleCandidate(s, implementation_id="kernel")
        reg = cs.RegisteredImplementation(L4.name, spec.digest(), candidate, "m16n8", epi=epi)
        assert cs.verify_registered_functor_digests(spec, reg) == reason
        assert cs.verify_registered_functor_digests(spec, reg, epi=quant(64)) == "digest_mismatch"
        assert cs.verify_registered_functor_digests(SPEC, reg) == "digest_mismatch"


def test_registered_cache_identity_and_envelope():
    report = cs.CompilerResourceReport(64, 0, 51200)
    candidate = cs.ScheduleCandidate(BASE, implementation_id="legacy", compiler_report=report)
    legacy = cs.RegisteredImplementation(L4.name, SPEC.digest(), candidate, "m16n8")
    old = asdict(legacy)
    del old["pro"], old["epi"]
    del old["candidate"]["compiler_report"]["tmem_cols"]
    target = replace(L4, registered_implementations=(legacy,))
    key, payload = cs.build_cache_key(SPEC, target)
    assert payload["implementations"] == [canonical_hash(old)]
    changed = replace(legacy, candidate=replace(candidate, compiler_report=replace(report, tmem_cols=64)))
    assert cs.build_cache_key(SPEC, replace(L4, registered_implementations=(changed,)))[0] != key

    spec = replace(SPEC, epilogue_digest=quant().digest())
    choices = []
    for group in (128, 64):
        ops = (f.encode_fused_slot(SINGLE, WARP, 1, quant(group).digest()),)
        choices.append(replace(candidate, schedule=replace(BASE, epilogue_ops=ops),
                               implementation_id=f"quant{group}"))
    regs = tuple(cs.RegisteredImplementation(L4.name, spec.digest(), c, "m16n8", epi=quant()) for c in choices)
    target = replace(L4, registered_implementations=regs)
    plain = cs.ScheduleCandidate(BASE)
    point = cs._envelope_point(spec, target, cs.RooflineParams(270., 108., 1e6), [*choices, plain], (),
                               None, None, False)
    assert point.winner.candidate == choices[0] and point.winner.resident_tgs_core == 1
    assert dict(point.rejected)[choices[1].schedule_id] == "digest_mismatch"
    assert dict(point.rejected)[plain.schedule_id] == "unregistered_functor"


def test_import_boundaries():
    for module in (f, cs, sys.modules[ContractionSpec.__module__], sys.modules[__name__]):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                roots = {(node.module or "").split(".")[0]}
                if module is f:
                    assert not node.level
            else:
                continue
            assert roots.isdisjoint({"torch", "mlx"})
            if module is f:
                assert roots <= sys.stdlib_module_names
