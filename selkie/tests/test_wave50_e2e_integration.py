"""Cross-package Wave 50 contracts, using live DAGs and device-free launch checks."""
from contextlib import ExitStack, closing
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import pure_serve_engine, pure_wave48, pure_wave50 as cuda, serve_adapter
from selkie.backends.cuda_cute.contraction_dispatch import dispatch_contraction
from selkie.backends.metal4 import wave50_coissue as metal
from selkie.backends.metal4.hf_q4_engine import HFQ4Metal4Engine
from selkie.codegen import contraction_emitter as emitter
from selkie.contracts import OrderPolicy
from selkie.lower import contraction_functor as f, contraction_ir as ir, contraction_schedule as cs
from selkie.tests.test_cuda_serve_pass2 import BatchDriver
from selkie.tests.test_wave48_cuda_decode import _config
from selkie.tests.test_wave50_cuda import _report

L4, B300, M5 = map(cs.get_target_descriptor, ("l4_sm89", "b300_full_sm103", "m5_ultra_apple10"))
BASE = ir.ContractionSchedule("MMA_MFMA", 64, 128, 32, 1, 4)
COISSUE = ir.ContractionSchedule("NAX_TCGEN05", 16, 128, 32, 1, 4,
                                 coissue_mode=ir.CoissueMode.SAME_TG_SIMT_EPILOGUE)
Node = f.FunctorNode
X = Node("INPUT", (), "MK", "fp16", role="x")
IDENTITY = f.PrologueDAG((X,))
ACC = Node("INPUT", (), "MN", "f32", role="acc")
BIAS = Node("INPUT", (), "N", "f32", role="bias")
RES = Node("INPUT", (), "MN", "fp16", role="residual")
DUAL = f.EpilogueDAG((ACC, replace(ACC, role="up"), Node("DUAL_SWIGLU", (1, 0), "MN", "f32")))
LINEAR = f.EpilogueDAG((ACC, BIAS, RES, Node("LINEAR_COMB", (2, 1, 0), "MN", "f32")))


def quant(g, dtype="int8"):
    return f.EpilogueDAG((ACC, Node("QUANT_INT8_TILE", (0,), "MN", dtype, group_size=g,
                                    pre_quant_fence=True)))


def scatter(mode):
    return f.EpilogueDAG((ACC, Node("INPUT", (), "M", "f32", role="weight"),
                          Node("INPUT", (), "M", "i32", role="idx"),
                          Node("SCATTER_ADD", (2, 1, 0), "TN", "f32", scatter_mode=mode, top_k=4)))


def contract(epi, target=L4, pro=None, *, loose=False):
    dtype = "fp16" if target == L4 else "bf16"
    layout = ir.CodecPackLayout(dtype)
    dual = any(node.op == "DUAL_SWIGLU" for node in epi.nodes)
    kind = "dual_swiglu" if dual else "residual" if epi.nodes[-1].op == "LINEAR_COMB" else "none"
    out = "f32" if target == M5 and epi.nodes[-1].dtype == "f32" else dtype
    spec = ir.ContractionSpec(128 if dual and target == L4 else 16, 384, 256, layout, lhs_dtype=dtype,
                              rhs_up_layout=layout if dual else None, epilogue=ir.EpilogueSpec(kind, out),
                              prologue_digest=f.functor_digest(pro), epilogue_digest=f.functor_digest(epi),
                              approx_firewall=not loose)
    skeleton = "AsyncCoissue" if target == M5 else "DualAcc_PairedRHS" if dual else "SingleAcc_Unsplit"
    slot = {"QUANT_INT8_TILE": "WarpQuant", "SCATTER_ADD": "WeightedScatter"}.get(epi.nodes[-1].op, "LinearComb")
    entry = f.encode_fused_slot(skeleton, slot, len(epi.nodes)-1, spec.epilogue_digest)
    pro_ops = () if not pro else (f.encode_fused_slot(skeleton, "Identity", 0, spec.prologue_digest),)
    return spec, replace(COISSUE if target == M5 else BASE, prologue_ops=pro_ops, epilogue_ops=(entry,))


def select(spec, base, target, epi, **guards):
    winner, scores = cs.select_rebalanced_schedule(spec, base, target, epi=epi, **guards)
    assert winner is not None, [score.reject_reason for score in scores]
    schedule = winner.candidate_schedule
    assert cs.check_functor_admissibility(spec, schedule, target, epi=epi, **guards) is None
    return schedule


def test_live_functor_bindings():
    assert cuda.try_load_contraction_functor() is metal.load_contraction_functor() is f
    assert f.VALID_QUANT_GROUPS == cuda.QUANT_GROUP_SIZES == metal.SUPPORTED_QUANT_GROUPS == (8, 16, 32, 64, 128)
    pro = f.PrologueDAG((replace(X, dtype="bf16"),))
    spec = metal.spec_from_functor(pro, DUAL)
    for phase, dag, digest in (("P", pro, spec.prologue_digest), ("E", DUAL, spec.epilogue_digest)):
        data = json.dumps([1, phase, asdict(dag)], sort_keys=True, separators=(",", ":"), allow_nan=False)
        assert f.functor_digest(dag) == digest == sha256(data.encode()).hexdigest()


def test_pair_registration_and_verified_dispatch():
    spec, base = contract(DUAL, pro=IDENTITY)
    schedule = select(spec, base, L4, DUAL, pro=IDENTITY)
    report = _report()
    reg, = cuda.build_wave50_registrations(spec, arch="sm_89", resources=[report], pro_dag=IDENTITY,
                                             dag=DUAL, dag_digest=DUAL.digest())
    assert cs.verify_registered_functor_digests(spec, reg, pro=IDENTITY, epi=DUAL) is None
    assert reg.candidate.schedule == schedule
    assert (schedule.bm, schedule.bn, schedule.waves_tg) == (128, 64, 8)
    symbol = reg.candidate.implementation_id
    cfg = SimpleNamespace(width=spec.k, ffn=spec.n, group_size=0, moe_experts=0)
    driver = SimpleNamespace(compute_major=8, compute_minor=9, functions={symbol: 1}, launch_grid=Mock())
    config = cuda.build_episode_plan(driver, cfg, spec.m).config
    driver.wave50_verified = {config: {symbol: report}}
    plan = cuda.build_episode_plan(driver, cfg, spec.m)
    weights = {"gate_proj.weight": 1, "up_proj.weight": 2}
    assert plan.try_project(driver, weights, "gate_up_swiglu", "", ("gate", "up"), 3, 4, spec.m, spec.n, spec.k)
    driver.launch_grid.assert_called_once_with(symbol, (6, 1), (256,), (3, 1, 2, 4), (128, 384, 256), 40960)


@pytest.mark.parametrize("group", f.VALID_QUANT_GROUPS)
def test_cuda_warp_quant_4x1(group):
    epi = quant(group)
    spec, base = contract(epi)
    schedule = select(spec, base, L4, epi, warps_m=4, warps_n=1)
    assert schedule == base
    for n, reason, result in ((384, None, (True, "")), (383, "quant_group", (False, "partial_group"))):
        assert f.check_quant_legality(group, bn=schedule.bn, n=n, warps_m=4, warps_n=1) == reason
        assert cuda.check_warp_quant_admissible(schedule.bn, n, group) == result
    _, meta = cuda.build_cuda_source()
    assert meta[f"tc_wq_int8_g{group}_64x128"].threads == 32 * schedule.waves_tg


@pytest.mark.parametrize("bias", [False, True])
def test_down_projection_residual(bias):
    epi = LINEAR if bias else f.EpilogueDAG((ACC, RES, replace(LINEAR.nodes[-1], args=(1, 0))))
    spec, base = contract(epi)
    schedule = select(spec, base, L4, epi)
    suffix = f"{schedule.bm}x{schedule.bn}"
    names = [f"tc_res_acc_{suffix}", f"tc_res_acc_bias_{suffix}"]
    source, meta = cuda.build_cuda_source()
    resources = [_report(symbol=name, threads=meta[name].threads, dynamic_shared_bytes=0,
                         shared_size_bytes=30720) for name in names]
    reg, = cuda.build_wave50_registrations(spec, arch="sm_89", resources=resources, dag=epi, dag_digest=epi.digest())
    assert reg.candidate.implementation_id == names[bias]
    assert reg.candidate.schedule == schedule
    assert cs.verify_registered_functor_digests(spec, reg, epi=epi) is None
    signature, body = re.search(rf"void {names[bias]}\(([^)]+)\) \{{(.*?)\n\}}", source, re.S).groups()
    aux = "const float *bias, " if bias else ""
    assert signature == f"const H *x, const H *w, const H *res, {aux}H *out, int M, int N, int K"
    assert f"tile.store<1,0>(out,res,M,N{',bias' if bias else ''});" in body


@pytest.mark.parametrize("target,mode", [(L4, f.ScatterMode.EXCLUSIVE_GATHER),
                                         (B300, f.ScatterMode.ATOMIC_BF162),
                                         (L4, f.ScatterMode.ATOMIC_F32_TWOPASS)])
def test_moe_scatter(target, mode):
    epi = scatter(mode)
    loose = mode != f.ScatterMode.EXCLUSIVE_GATHER
    order = OrderPolicy.BOUNDED if loose else OrderPolicy.EXACT
    spec, base = contract(epi, target, loose=loose)
    select(spec, base, target, epi, order=order)
    l2 = cs.functor_target_overlay(target).l2_bytes
    assert f.check_scatter_legality(mode, target_arch=target.arch, loose=loose, t=spec.m, n=spec.n,
                                    b_atomic=2 if target == B300 else 4, l2_bytes=l2, top_k=4) is None
    assert cuda.select_moe_scatter_mode(spec.m, spec.n, 4, arch=target.arch, l2_bytes=l2, order=order,
                                        approx_firewall=spec.approx_firewall, out_dtype=spec.epilogue.out_dtype) == mode


def metal_program(epi):
    spec, base = contract(epi, M5)
    # Model the same four-SIMD-group kernel and synthetic reflection in both layers.
    shared = 8192 if epi.nodes[-1].op == "QUANT_INT8_TILE" else 256
    report = metal.Metal4ResourceReport(max_regs=96, static_tg_bytes=shared)
    schedule = select(spec, replace(base, bk=64), M5, epi, warps_m=4, warps_n=1,
                      report=cs.CompilerResourceReport(report.max_regs, report.spills, report.static_tg_bytes))
    tile = metal.Wave50TileConfig(schedule.bm, schedule.bn, schedule.bk, schedule.bn,
                                 threads=schedule.waves_tg * M5.wave_size)
    config = metal.spec_from_functor(None, epi, m=spec.m, n=spec.n, k=spec.k, out_dtype=spec.epilogue.out_dtype)
    assert config.epilogue_digest == spec.epilogue_digest
    assert metal.check_wave50_metal4_legality(config, tile, report=report) is None
    kernels, plans, ids = metal.build_wave50_program_spec(config, tile, report=report)
    kernel, = kernels.values()
    metal.validate_msl_legality(kernel["source"])
    slots = plans["wave50", 1]["slots"]
    return config, kernel, {key: slots[i]["nbytes"] for key, i in ids.items()}


@pytest.mark.parametrize("op", [metal.EPILOGUE_DUAL_SWIGLU, metal.EPILOGUE_LINEAR_COMB,
                                metal.EPILOGUE_SWIGLU_RESIDUAL_RMSNORM])
def test_metal_coissue_roles_and_rmsnorm(op):
    res = replace(RES, dtype="bf16")
    if op == metal.EPILOGUE_SWIGLU_RESIDUAL_RMSNORM:
        epi = f.EpilogueDAG((*DUAL.nodes, res, Node("LINEAR_COMB", (1, 0), "MN", "f32", act="rmsnorm")))
    elif op == metal.EPILOGUE_LINEAR_COMB:
        epi = f.EpilogueDAG((ACC, BIAS, res, LINEAR.nodes[-1]))
    else:
        epi = DUAL
    config, kernel, sizes = metal_program(epi)
    assert kernel["name"] == "w50_same_tg_simt_epilogue" and config.epilogue_op == op
    assert config.has_bias == (sizes["bias"] == 4*config.n) == (op == metal.EPILOGUE_LINEAR_COMB)
    assert config.has_residual == (sizes["residual"] == 2*config.m*config.n) == (op != metal.EPILOGUE_DUAL_SWIGLU)
    assert (sizes["gamma"] == 2*config.n) == (op == metal.EPILOGUE_SWIGLU_RESIDUAL_RMSNORM)


@pytest.mark.parametrize("dtype", ["int8", "fp8", "e4m3fn"])
@pytest.mark.parametrize("group", [32, 64, 128])
def test_metal_simd_xor_quant(group, dtype):
    config, kernel, sizes = metal_program(quant(group, dtype))
    assert (config.group_size, config.pre_quant_fence) == (group, True)
    assert config.quant_format == ("int8" if dtype == "int8" else "fp8_e4m3fn")
    assert kernel["name"] == "w50_nax_simd_xor_quant" and "simd_xor(amax" in kernel["source"]
    assert sizes["scales"] == 4*config.m*config.n//group


@pytest.mark.parametrize("reduce", [False, True])
def test_prologue_registration_and_multi_cta_full_k(reduce):
    rstd = Node("FULL_K_REDUCE", (0,), "M", "f32") if reduce else Node("INPUT", (), "M", "f32", role="rstd")
    pro = f.PrologueDAG((X, rstd, Node("INPUT", (), "K", "fp16", role="gamma"),
                         Node("SCALE_AFFINE", (2, 1, 0), "MK", "f32", role="lhs", fence="fp16_rne")))
    spec = ir.ContractionSpec(16, 256, 64, ir.CodecPackLayout("fp16"), lhs_dtype="fp16",
                              epilogue=ir.EpilogueSpec("none", "fp16"), prologue_digest=pro.digest())
    entry = f.encode_fused_slot("SingleAcc_Unsplit", "ScaleAffineReg", 3, pro.digest())
    schedule = replace(BASE, prologue_ops=(entry,))
    resources = [_report(symbol=name, threads=128, dynamic_shared_bytes=0, shared_size_bytes=30720)
                 for name in ("tc_plain_64x128", "tc_rf_affine_64x128")]
    regs = cuda.build_wave50_registrations(spec, arch="sm_89", resources=resources, dag=pro, dag_digest=pro.digest())
    if not reduce:
        reg, = regs
        assert reg.candidate.implementation_id == "tc_rf_affine_64x128"
        assert reg.candidate.schedule == schedule
        assert cs.check_functor_admissibility(spec, schedule, L4, pro=pro) is None
        assert cs.verify_registered_functor_digests(spec, reg, pro=pro) is None
        return
    assert not regs
    assert cs.check_functor_admissibility(spec, schedule, L4, pro=pro) == "full_k"
    assert f.classify_prologue_strategy(pro, m=16, n=256, k=64, bm=64, bn=128,
                                        sram_free_bytes=32768) == ("reject", "full_k")
    assert cuda.check_full_k_reduce_admissible(256, 128, 1, 64, 64, 2, 32768) == (False, "multiple_ctas")
    with pytest.raises(ValueError, match="full_k"):
        metal.spec_from_functor(pro, DUAL, n=256)


@pytest.mark.parametrize("scope", ["execution_simdgroups<4>", "divergent"])
def test_divergent_scope(scope):
    spec, base = contract(DUAL, M5)
    assert cs.check_functor_admissibility(spec, base, M5, epi=DUAL, execution_scope=scope) == "mpp_execution_scope"
    config = metal.spec_from_functor(None, DUAL, execution_scope=scope)
    with pytest.raises(ValueError, match="G4c_MPP_EXECUTION_SCOPE"):
        metal.build_wave50_program_spec(config)


@pytest.mark.parametrize("mode", [f.ScatterMode.ATOMIC_BF162, f.ScatterMode.ATOMIC_F32_TWOPASS])
def test_apple_atomic_scatter(mode):
    epi = scatter(mode)
    spec, base = contract(epi, M5, loose=True)
    opts = dict(order=OrderPolicy.BOUNDED)
    assert cs.check_functor_admissibility(spec, base, M5, epi=epi, **opts) == "scatter"
    with pytest.raises(ValueError, match="atomic_scatter_forbidden"):
        metal.spec_from_functor(None, epi)
    with pytest.raises(ValueError, match="atomic_scatter_forbidden"):
        metal.build_wave50_program_spec(metal.Wave50CoissueSpec(scatter_mode=mode), approx_firewall=False, **opts)


def test_dual_warp_quant_composition():
    epi = f.EpilogueDAG((*DUAL.nodes, quant(32).nodes[-1]))
    spec, base = contract(epi)
    winner, scores = cs.select_rebalanced_schedule(spec, base, L4, epi=epi)
    assert winner is None and all(s.reject_reason == "unsupported_composed_epilogue" for s in scores)
    assert not cuda.build_wave50_registrations(spec, arch="sm_89", resources=[_report()], dag=epi,
                                              dag_digest=epi.digest())
    with pytest.raises(ValueError, match="unsupported_composed_epilogue"):
        metal.spec_from_functor(None, epi)


def test_unregistered_or_mismatched_functor():
    spec, _ = contract(DUAL)
    args = dict(arch="sm_89", resources=[_report()], dag=DUAL, dag_digest=DUAL.digest())
    reg, = cuda.build_wave50_registrations(spec, **args)
    other = replace(spec, epilogue_digest=LINEAR.digest())
    assert cs.verify_registered_functor_digests(other, reg, epi=LINEAR) == "digest_mismatch"
    assert cs.verify_registered_functor_digests(spec, reg, epi=LINEAR) == "digest_mismatch"
    assert cs._estimate(spec, reg.candidate, L4, False).reject_reason == "unregistered_functor"
    assert cs._estimate(other, reg.candidate, L4, False, registered=reg).reject_reason == "digest_mismatch"
    with pytest.raises(ValueError, match="unregistered_functor"):
        cs.evaluate_pareto_envelope([spec, replace(spec, m=256)], L4, roofline=cs.RooflineParams(270., 108., 1e6),
                                    candidates_by_batch={spec.m: [reg.candidate]})
    with pytest.raises(ValueError, match="digest"):
        cuda.build_wave50_registrations(other, **args)
    with pytest.raises(ValueError, match="digest"):
        cuda.build_wave50_registrations(replace(spec, prologue_digest=IDENTITY.digest()), **args)
    with pytest.raises(ValueError, match="digest"):
        metal.spec_from_functor(None, DUAL, epilogue_digest=other.epilogue_digest)


@pytest.mark.parametrize("phase", ["prologue", "epilogue"])
def test_unregistered_vector_and_reference(phase):
    spec, _ = contract(LINEAR)
    if phase == "prologue":
        spec = replace(spec, prologue_digest=IDENTITY.digest(), epilogue_digest="")
    vector = ir.ContractionSchedule("REG_VEC", 4, 64, 32, 1, 1)
    for call in (lambda: spec.validate_schedule(vector), lambda: emitter.use_reg_vec(spec, vector, "sm_89"),
                 lambda: dispatch_contraction(spec, vector), lambda: emitter.make_bindings(spec, vector),
                 lambda: emitter.emit_contraction(spec, vector), lambda: emitter.emit_pallas_contraction(spec, vector)):
        with pytest.raises(ValueError, match="^unregistered_functor$"):
            call()
    with pytest.raises(ValueError, match="unsupported_functor_reference"):
        ir.reference_contract(spec, np.zeros((spec.m, spec.k)), np.zeros((spec.n, spec.k)), schedule=vector,
                              residual=np.zeros((spec.m, spec.n)), bias=np.ones(spec.n))


@pytest.mark.parametrize("slot,index", [("WeightedScatter", 999), ("WeightedScatter", 1),
                                        ("WarpQuant", 999), ("WarpQuant", 0), ("WarpQuant", 1)])
def test_registration_requires_dag_and_matching_slot(slot, index):
    epi = quant(32)
    spec, base = contract(epi)
    entry = f.encode_fused_slot("SingleAcc_Unsplit", slot, index, spec.epilogue_digest)
    candidate = cs.ScheduleCandidate(replace(base, epilogue_ops=(entry,)), implementation_id="quant32")
    reg = cs.RegisteredImplementation(L4.name, spec.digest(), candidate, "m16n8")
    assert cs.verify_registered_functor_digests(spec, reg) == "digest_mismatch"
    assert cs._estimate(spec, candidate, L4, True, registered=reg).reject_reason == "digest_mismatch"
    reg = replace(reg, epi=epi)
    valid = (slot, index) == ("WarpQuant", 1)
    assert cs.verify_registered_functor_digests(spec, reg) == (None if valid else "digest_mismatch")
    estimate = cs._estimate(spec, candidate, L4, True, registered=reg)
    assert estimate.feasible == valid
    if not valid:
        assert estimate.reject_reason == "digest_mismatch"


@pytest.mark.parametrize("epi", [
    f.EpilogueDAG((ACC, replace(BIAS, dtype="fp16"), RES, LINEAR.nodes[-1])),
    f.EpilogueDAG((ACC, BIAS, replace(RES, dtype="bf16"), LINEAR.nodes[-1])),
    f.EpilogueDAG((ACC, BIAS, RES, replace(LINEAR.nodes[-1], fence="fp16_rne"))),
    f.EpilogueDAG((*DUAL.nodes[:-1], replace(DUAL.nodes[-1], args=(0, 1)))),
    f.EpilogueDAG((ACC, replace(ACC, role="gate"), DUAL.nodes[-1])),
    f.EpilogueDAG((*DUAL.nodes[:-1], replace(DUAL.nodes[-1], fence="fast_exp"))),
])
def test_cuda_rejects_incompatible_operands(epi):
    spec, _ = contract(epi)
    resources = [_report(), _report(symbol="tc_res_acc_bias_128x64"), _report(symbol="tc_res_acc_128x64")]
    assert not cuda.build_wave50_registrations(spec, arch="sm_89", resources=resources,
                                              dag=epi, dag_digest=epi.digest())


def test_odd_scatter_uses_scalar_tail():
    assert f.check_scatter_legality("atomic_bf162", target_arch="sm_103a", t=2, n=129, b_atomic=2,
                                    loose=True, l2_bytes=1 << 20, top_k=4) == "scatter"
    assert cuda.select_moe_scatter_mode(2, 129, 4, arch="sm_103a", l2_bytes=1 << 20,
                                        order=OrderPolicy.BOUNDED, approx_firewall=False) == "exclusive_gather"
    gpu = Mock()
    paths, _ = cuda._moe_ops(gpu, None, 2, 4, 129, 96, cuda._moe_layout(2, 4, 4), 1, 2, 3, bf=True)
    assert set(paths) == {"unfused", "exclusive_gather"}
    source, _ = cuda.build_cuda_source(arch="sm_103a")
    down = source.split("DEV void down(")[1].split("DEV void gather(")[0]
    assert "if (col >= N) continue;" in down and "if (col+1 >= N) continue;" not in down
    for first, second in (("((H*)out)[idx] = a;", "((H*)out)[idx+1] = b;"),
                          ("((float*)out)[idx] = u0;", "((float*)out)[idx+1] = u1;"),
                          ("atomicAdd((float*)out+idx, u0);", "atomicAdd((float*)out+idx+1, u1);")):
        assert first in down and "if (col+1 < N) " + second in down


def test_metal_rejects_unimplemented_operations():
    pro = f.PrologueDAG((replace(X, dtype="bf16"), Node("INPUT", (), "M", "f32", role="rstd"),
                         Node("INPUT", (), "K", "bf16", role="gamma"),
                         Node("SCALE_AFFINE", (2, 1, 0), "MK", "f32", role="lhs", fence="bf16_fence")))
    linear = Node("LINEAR_COMB", (1, 0), "MN", "f32")
    post = f.EpilogueDAG((*DUAL.nodes, BIAS, linear))
    pre = f.EpilogueDAG((ACC, BIAS, linear, DUAL.nodes[1], DUAL.nodes[2]))
    assert metal.spec_from_functor(None, pre).has_bias
    reversed_dual = f.EpilogueDAG((*DUAL.nodes[:-1], replace(DUAL.nodes[-1], args=(0, 1))))
    for p, e, error in ((pro, DUAL, "unsupported_prologue"), (None, post, "unsupported_composed_epilogue"),
                        (None, reversed_dual, "unsupported_composed_epilogue"),
                        (None, scatter("exclusive_gather"), "scatter"),
                        (None, quant(32, "e4m3fnuz"), "unsupported_quant_format")):
        with pytest.raises(ValueError, match=error):
            metal.spec_from_functor(p, e)
        raw = metal.Wave50CoissueSpec(prologue=p.nodes if p else (), epilogue=e.nodes,
                                      prologue_digest=f.functor_digest(p), epilogue_digest=e.digest())
        with pytest.raises(ValueError, match=error):
            metal.build_wave50_program_spec(raw)


@pytest.mark.parametrize("field,value", [
    ("group_size", 64), ("pre_quant_fence", False), ("epilogue_op", metal.EPILOGUE_WARP_QUANT_FP8),
    ("has_bias", True), ("has_residual", True), ("out_dtype", "f32"), ("scatter_mode", "exclusive_gather"),
    ("top_k", 4), ("prologue", IDENTITY.nodes), ("epilogue", DUAL.nodes),
    ("prologue_digest", IDENTITY.digest()), ("epilogue_digest", DUAL.digest()),
    ("residual_pre_fence", True),
])
def test_metal_bound_fields(field, value):
    epi = quant(32)
    changes = {field: value}
    with pytest.raises(ValueError, match="digest"):
        metal.spec_from_functor(None, epi, **changes)
    config = metal.spec_from_functor(None, epi)
    with pytest.raises(ValueError):
        metal.build_wave50_program_spec(replace(config, **changes))


def test_metal_bias_and_numeric_firewall():
    epi = f.EpilogueDAG((ACC, BIAS, Node("LINEAR_COMB", (1, 0), "MN", "f32")))
    with pytest.raises(ValueError, match="digest"):
        metal.spec_from_functor(None, epi, has_bias=False)
    config = metal.spec_from_functor(None, DUAL, strict_math=False)
    for order in OrderPolicy:
        for firewall in (True, False):
            reason = metal.check_wave50_metal4_legality(config, metal.Wave50TileConfig(),
                                                        order=order, approx_firewall=firewall)
            assert reason == (None if order == OrderPolicy.BOUNDED and not firewall else "numeric_fence")
    with pytest.raises(ValueError, match="numeric_fence"):
        metal.build_wave50_program_spec(config)


@pytest.mark.parametrize("snippet", [
    "if (0 == sg) { auto a = gemm_tile(x); }",
    "if (ready && (0 == simdgroup_id)) { auto a = gemm_tile(x); }",
    "if (test(x, (sg + 1))) { auto a = gemm_tile(x); }",
    "if (0 == sg) { foo(); } else { auto a = gemm_tile(x); }",
    "if (sg == 0) { foo(); } else if (ok) { foo(); } else { matmul2d<16,16,16> m; }",
])
def test_metal_divergent_predicates(snippet):
    with pytest.raises(ValueError, match="G4c_MPP_EXECUTION_SCOPE"):
        metal.validate_msl_legality(metal.WAVE50_COISSUE_MSL + snippet)


def test_registered_admissibility_and_terminal_slot_coverage():
    # Intermediate-only slot registration on LINEAR_COMB -> QUANT_INT8_TILE must fail closed.
    lin_quant = f.EpilogueDAG((
        ACC,
        Node("LINEAR_COMB", (0,), "MN", "f32"),
        Node("QUANT_INT8_TILE", (0,), "MN", "int8", group_size=32, pre_quant_fence=True),
    ))
    spec_lq = replace(contract(lin_quant)[0], epilogue_digest=lin_quant.digest())
    inter_slot = f.encode_fused_slot("SingleAcc_Unsplit", "LinearComb", 1, lin_quant.digest())
    cand_inter = cs.ScheduleCandidate(
        replace(ir.ContractionSchedule("MMA_MFMA", 128, 64, 32, 1, 8), epilogue_ops=(inter_slot,)),
        implementation_id="inter_only",
    )
    reg_inter = cs.RegisteredImplementation(L4.name, spec_lq.digest(), cand_inter, "m16n8k16", epi=lin_quant)
    assert cs.verify_registered_functor_digests(spec_lq, reg_inter) == "digest_mismatch"

    # Unfenced quantization registered on strict spec must fail admissibility in _estimate.
    unfenced = f.EpilogueDAG((ACC, Node("QUANT_INT8_TILE", (0,), "MN", "int8",
                                         group_size=32, pre_quant_fence=False)))
    spec_u = replace(contract(unfenced)[0], epilogue_digest=unfenced.digest())
    slot_u = f.encode_fused_slot("SingleAcc_Unsplit", "WarpQuant", 1, unfenced.digest())
    cand_u = cs.ScheduleCandidate(
        replace(BASE, epilogue_ops=(slot_u,)),
        implementation_id="unfenced_q",
    )
    reg_u = cs.RegisteredImplementation(L4.name, spec_u.digest(), cand_u, "m16n8k16", epi=unfenced)
    assert cs._estimate(spec_u, cand_u, L4, True, registered=reg_u).reject_reason == "numeric_fence"

    # Apple10 BF162 scatter registered on strict spec must fail admissibility in _estimate.
    sc = scatter("atomic_bf162")
    spec_s = replace(contract(sc)[0], epilogue_digest=sc.digest())
    slot_s = f.encode_fused_slot("SingleAcc_Unsplit", "WeightedScatter", 3, sc.digest())
    cand_s = cs.ScheduleCandidate(
        replace(ir.ContractionSchedule("MMA_MFMA", 16, 128, 32, 1, 4), epilogue_ops=(slot_s,)),
        implementation_id="apple_atomic",
        compiler_report=cs.CompilerResourceReport(64, 0, 8192),
    )
    reg_s = cs.RegisteredImplementation(M5.name, spec_s.digest(), cand_s, "m16n8k16", epi=sc)
    assert cs._estimate(spec_s, cand_s, M5, True, registered=reg_s).reject_reason == "scatter"


def test_wave48_isolation_and_serve_defaults():
    sources = [Path(pure_wave48.__file__).read_text(), *vars(pure_wave48)]
    _, wave50_kernels = cuda.build_cuda_source(arch="sm_103a", include_sm103_tcgen05=True)
    for profile in pure_wave48.DEVICES.values():
        assert wave50_kernels.keys().isdisjoint(pure_wave48.kernel_names(profile))
        sources.extend((pure_wave48.source(profile), *pure_wave48.kernel_names(profile)))
    wave50_leaked_into_wave48 = any(token in src.lower() for src in sources
                                   for token in ("wave50", "wave 50", "w50_", "tc_pair_", "tc_wq_", "tc_res_acc_"))
    assert not wave50_leaked_into_wave48
    cfg = serve_adapter._layout(_config())
    weights = dict.fromkeys(cfg.shapes, 1024) | {"freq": 2048}
    with ExitStack() as owner:
        driver = BatchDriver(owner)
        with closing(pure_serve_engine.Episode(driver, cfg, weights, 2, 1, 37)) as episode:
            assert not episode.wave50_fusion and episode.wave50_plan is None
    weights = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2048), buffers={})
    ext = SimpleNamespace(device_info=lambda: {"supports_apple10": True})
    engine = HFQ4Metal4Engine(weights, ext=ext)
    assert not engine.wave50_coissue
    with pytest.raises(ValueError, match="wave50_coissue"):
        engine.build_wave50_coissue_plan(metal.spec_from_functor(None, DUAL), metal.Wave50TileConfig())
