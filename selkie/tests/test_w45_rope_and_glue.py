"""CPU checks for rotary contracts, launch ownership and portable row emission."""
from dataclasses import replace
import math
import re
import subprocess
import sys

import numpy as np
import pytest

from selkie import models
from selkie.codegen import emit_program, schedule_program
from selkie.lower.auto_fuse import prepare_fusion, run_auto_fusion_pipeline
from selkie.lower.glue import (
    DirectAppendBinding, KVDestinationMode, PostProjGlue, PostProjVariant, PostQKVGlue,
    build_glue_plan, can_fold_norm_gamma, discover_glue_candidates, estimate_post_proj_smem_bytes,
    lower_post_proj_glue, lower_post_qkv_glue, select_post_proj_variant,
)
from selkie.lower.micro_islands import DEFAULT_TIER1_LENGTHS, sink_commutative_frontier
from selkie.lower.subgraph_ir import (
    Elementwise, Load, Store, SubgraphProgram, Tensor, eval_subgraph_fp64, make_numcheck_cases,
)
from selkie.lower.tpu_plan import lower_tpu_execution_plan, verify_tpu_execution_plan
from selkie.models import llama, qwen3
from selkie.numeric import bf16_fence_np, swar_e4m3fn_pack
from selkie.numpy_ref import _position
from selkie.ops import OP_ATTR_SCHEMAS, OpKind
from selkie.rope import (
    RoPESpec, apply_rope_reference, compute_inv_freq_f32, compute_rope_mscale_f32,
    rope_canary_check, rope_layout_divergence, rope_spec_from_op, rope_spec_from_scaling,
)
from selkie.target import TPU_HARDWARE_PROFILES
from selkie.verifier_core import verify_model_spec
from .test_w35_subgraph_codegen import HOST_SIM, MOCK_HEADER, MockPallas


def _oracle(x, pos, spec):
    """Scalar frequency math, FP32 phase and independent pair-by-pair stores."""
    r = spec.rotary_dim
    out = x.copy()
    for i in range(r // 2):
        w = math.pow(spec.theta, -2 * i / r)
        scale = 1.
        if spec.schedule_kind == "llama3":
            f, lo, hi, ctx = spec.schedule_params
            u = min(1., max(0., (ctx * w / math.tau - lo) / (hi - lo)))
            w *= u + (1. - u) / f
        if spec.schedule_kind == "yarn":
            f, ctx = spec.schedule_params
            lo = math.floor(r * math.log(ctx / (math.tau * 32)) / (2 * math.log(spec.theta)))
            hi = math.ceil(r * math.log(ctx / math.tau) / (2 * math.log(spec.theta)))
            t = min(1., max(0., (i - lo) / (hi - lo)))
            w *= 1. - t + t / f
            scale += .1 * math.log(f)
        phase = np.float32(w) * np.float32(pos)
        c, s = np.float32(scale) * np.cos(phase), np.float32(scale) * np.sin(phase)
        j, k = (i, i + r // 2) if spec.layout == "neox" else (2*i, 2*i + 1)
        out[..., j] = x[..., j] * c - x[..., k] * s
        out[..., k] = x[..., j] * s + x[..., k] * c
    return out


def _rotary_program(spec):
    return SubgraphProgram(name="rotate", dims=dict(m=1, d=spec.head_dim), ops=(
        Load("x", Tensor("x", "md")), Load("p", Tensor("p", "m", "i32")),
        Elementwise("rot", "rope", ("x", "p"), rope_spec=spec),
        Store(Tensor("out", "md"), "rot")))


def _pallas(program, arrays, active=None):
    kernel = emit_program(program, "pallas")
    ns = {}
    exec(kernel.source, ns)
    return ns[kernel.entry_points[0]](arrays, active_m=active, pl=MockPallas, jnp=np)


@pytest.mark.parametrize("layout", ["neox", "interleaved"])
@pytest.mark.parametrize("r", [64, 128])
@pytest.mark.parametrize("kind,params", [("base", ()), ("llama3", (8., 1., 4., 8192.)),
                                          ("yarn", (4., 8192.))])
@pytest.mark.parametrize("pos", [0, 17, 65535])
def test_rotary_matrix(layout, r, kind, params, pos):
    spec = RoPESpec(layout, 128, r, 500000., kind, params)
    x = np.random.default_rng(45).normal(size=(1, 128)).astype("f")
    ref = _oracle(x, pos, spec)
    program = _rotary_program(spec)
    data = dict(x=x, p=np.array([pos], np.int32))
    case, = make_numcheck_cases(program)
    for out in (apply_rope_reference(x, pos, spec), case.make_candidate()(data)["out"],
                case.make_reference()(data)["out"], _pallas(program, data)["out"]):
        np.testing.assert_array_max_ulp(out, ref, maxulp=1)
        np.testing.assert_array_equal(out[:, r:].view("u4"), x[:, r:].view("u4"))
    for backend in ("msl", "hip", "cuda"):
        source = emit_program(program, backend).source
        assert f"< {r})" in source and "inv_rot[" in source
        assert (f"+ {r//2})" in source and f"% {r//2})" in source) if layout == "neox" else "^ 1" in source
    if kind != "yarn":
        p = dict(mode="rope", rope_layout=layout, theta=spec.theta, rotary_dim=r,
                 head_dim=128, scaling=params or 1., q_scale=.25)
        y = _position([x[None], np.array([pos])], (), p)
        np.testing.assert_array_equal(y[0], .25 * ref)


def test_canary_and_tail_bits():
    spec = RoPESpec("neox", 128, 128)
    wrong = replace(spec, layout="interleaved")
    assert rope_canary_check(spec) == pytest.approx(142.62433)
    with pytest.raises(ValueError, match="max_abs_err=142"):
        rope_canary_check(spec, lambda x, pos: apply_rope_reference(x, pos, wrong))
    assert rope_canary_check(spec, lambda x, p: _oracle(x, p, spec)) == 0
    # The silicon falsifier's frequencies() uses theta=500000 and BF16 stores.
    x = np.arange(1, 129, dtype=np.float32)
    a, b = (bf16_fence_np(apply_rope_reference(x, 7, replace(s, theta=500000.))) for s in (spec, wrong))
    assert np.max(np.abs(a - b)) == 137.
    assert rope_layout_divergence(replace(spec, rotary_dim=2)) == 0.
    x = np.tile(x, 2).astype(np.float64)
    x.view(np.uint64)[[66, 193]] = [0x8000000000000000, 0x7ff8000000000001]
    out = apply_rope_reference(x, 17, replace(spec, rotary_dim=64))
    np.testing.assert_array_equal(out.view("u8").reshape(2, 128)[:, 64:],
                                  x.view("u8").reshape(2, 128)[:, 64:])


@pytest.mark.parametrize("bad", [
    dict(layout=""), dict(head_dim=True), dict(head_dim=0), dict(head_dim=129),
    dict(rotary_dim=1), dict(rotary_dim=130), dict(rotary_dim=0), dict(rotary_dim=64.),
    dict(theta=0), dict(theta=math.inf), dict(attention_factor=math.nan), dict(trig_mode="bf16"),
    dict(schedule_kind="linear", schedule_params=(-1.,)), dict(schedule_kind="unknown"),
    dict(schedule_kind="llama3", schedule_params=(4, 2, 2, 8192)),
    dict(schedule_kind="yarn", schedule_params=(1., 8192., 1., 32.)),
    dict(schedule_kind="yarn", schedule_params=(4., 0.)),
    dict(schedule_kind="mrope", mrope_sections=(0, 32)), dict(schedule_kind="mrope", mrope_sections=(30,)),
])
def test_bad_specs(bad):
    with pytest.raises(ValueError):
        replace(RoPESpec("neox", 128, 64), **bad)


def test_layout_required_and_digest():
    with pytest.raises(TypeError):
        RoPESpec(head_dim=128, rotary_dim=64)
    with pytest.raises(ValueError):
        rope_spec_from_op(dict(head_dim=128))
    s = rope_spec_from_op(dict(head_dim=128, rotary_dim=64, rope_pairing="neox"))
    specs = (s, replace(s, layout="interleaved"), replace(s, rotary_dim=128),
             replace(s, theta=math.nextafter(s.theta, math.inf)), replace(s, frequency_version=2),
             replace(s, schedule_kind="linear", schedule_params=(2.,)),
             replace(s, schedule_kind="linear", schedule_params=(3.,)),
             replace(s, schedule_kind="mrope", mrope_sections=(16, 16)),
             replace(s, schedule_kind="mrope", mrope_sections=(12, 20)),
             replace(s, attention_factor=2.), replace(s, truncate=False))
    assert len({v.digest() for v in specs}) == len(specs)
    assert len({_rotary_program(v).canonical_digest() for v in specs}) == len(specs)
    assert len({schedule_program(_rotary_program(v), "cuda").cache_key for v in specs[:7]}) == 7
    assert s.digest() != replace(s, trig_mode="step_f32_table").digest()
    linear = rope_spec_from_scaling(2., head_dim=128, rotary_dim=64, theta=10000., layout=s.layout)
    np.testing.assert_array_equal(compute_inv_freq_f32(linear), compute_inv_freq_f32(s) / 2)
    assert compute_rope_mscale_f32(linear) == 1.


def test_mrope_and_step_tables():
    spec = RoPESpec("neox", 8, 6, schedule_kind="mrope", mrope_sections=(1, 2))
    x = np.arange(32, dtype="f").reshape(2, 16)
    pos = np.array([[0, 1], [2, 3]], np.int32)
    expected = apply_rope_reference(x, pos, spec)
    program = lower_post_qkv_glue(PostQKVGlue(2, 2, 1, spec))
    data = dict(position=pos.T, q_in=x.reshape(2, 2, 8), k_in=x[:, :8, None].reshape(2, 1, 8),
                v_in=np.ones((2, 1, 8)))
    tables = replace(spec, trig_mode="step_f32_table")
    step = lower_post_qkv_glue(PostQKVGlue(2, 2, 1, tables))
    phase = np.repeat(pos.T.astype("f"), (1, 2), axis=1) * compute_inv_freq_f32(spec)
    for p, a in ((program, data), (step, dict(data, cos=np.cos(phase), sin=np.sin(phase)))):
        case, = make_numcheck_cases(p)
        for y in (case.make_candidate()(a), case.make_reference()(a), _pallas(p, a)):
            np.testing.assert_array_equal(y["q_out"].reshape(2, 16), bf16_fence_np(expected))


@pytest.mark.parametrize("builder,mod,n", [(models.llama3_8b, llama, 3), (models.qwen3_30b_a3b, qwen3, 5)])
def test_model_and_discovery(builder, mod, n):
    model = builder(layers=2)
    verify_model_spec(model)
    assert mod.rope_spec_for_model(model).layout == "neox"
    for op in model.ops:
        assert set(dict(op.attrs)) == OP_ATTR_SCHEMAS[op.op]
    assert DEFAULT_TIER1_LENGTHS == tuple(range(2, 13))
    order = sink_commutative_frontier(model.ops)
    assert order != model.ops
    written = set()
    for op in order:
        assert all("." not in k or k in written for k in op.inputs)
        written.update(t.name for t in op.outputs)
    prepared = prepare_fusion(model)
    result = run_auto_fusion_pipeline(prepared)
    assert result.prefusion_plan == prepared.prefusion_plan
    assert len(result.glue_plan.islands) == len(result.subgraph_programs) == 6
    assert len(result.glue_plan.islands[0].op_ids) == n
    assert all(len(i.tile_accesses) == 3 and not i.occupancy.certified for i in result.glue_plan.islands)
    assert tuple(s.candidate for s in result.glue_plan.selections) == discover_glue_candidates(model)
    assert result.glue_plan.islands[2].op_ids == ("l0.out", "l1.attention_norm")
    assert not result.glue_plan.rejections
    assert run_auto_fusion_pipeline(prepared, materialize=False).source_digest == prepared.spec_digest
    explicit = run_auto_fusion_pipeline(prepared, programs=result.subgraph_programs[:1])
    assert len(explicit.emitted_kernels) == 1 and explicit.glue_plan is None


def test_sinking_barriers_and_mismatch():
    model = models.qwen3_30b_a3b(layers=1)
    by_id = {op.op_id: op for op in model.ops}
    norm, linear = by_id["l0.q_norm"], by_id["l0.k_proj"]
    assert sink_commutative_frontier((norm, linear)) == (linear, norm)
    for pair in ((norm, replace(linear, inputs=(norm.op_id,))),
                 (norm, replace(linear, state_reads=("alias",))),
                 (replace(norm, state_writes=("kv",)), linear),
                 (norm, replace(linear, outputs=norm.outputs)),
                 (replace(norm, inputs=(linear.op_id,)), linear)):
        assert sink_commutative_frontier(pair) == pair
    visit, = model.visits
    k = by_id["l0.k_rope"]
    bad = replace(k, attrs=tuple(sorted(dict(k.attrs, theta=10000.).items())))
    dirty = replace(model, visits=(replace(visit, ops=tuple(bad if o == k else o for o in visit.ops)),))
    assert "mismatch" in build_glue_plan(dirty).rejections[0].reason


def test_direct_append_and_mask():
    spec = RoPESpec("neox", 64, 32)
    dest = KVDestinationMode.DIRECT_APPEND
    b = DirectAppendBinding("cache", (512, 64, 64, 1), 8, (4, 5, 1), (True, False, True), "exclusive")
    for kwargs in (dict(tree_verify=True, binding=b), dict(commit_bindings=("journal",), binding=b), {}):
        with pytest.raises(ValueError):
            PostQKVGlue(3, 4, 1, spec, destination=dest, **kwargs)
    for change in (dict(ownership_proof=""), dict(row_positions=(1, 1, 1)), dict(row_positions=(8, 0, 0))):
        with pytest.raises(ValueError):
            replace(b, **change)
    with pytest.raises(ValueError):
        PostQKVGlue(3, 3, 2, spec)
    plan = build_glue_plan(models.llama3_8b(layers=1), destination=dest, binding=b)
    assert "PENDING_KV" in plan.rejections[0].reason
    site = PostQKVGlue(3, 4, 1, spec, destination=dest, binding=b, kv_codec="fp8")
    p = lower_post_qkv_glue(site)
    a = dict(q_in=np.ones((3, 4, 64)), k_in=np.ones((3, 1, 64)), v_in=np.ones((3, 1, 64)),
             position=np.array([7, 9, 8], np.int32), slots=np.array(b.slots, np.int32))
    ref = eval_subgraph_fp64(p, a)
    np.testing.assert_array_equal(ref["v_out"][[1, 4]], swar_e4m3fn_pack(np.full((2, 1, 64), 32., "f")))
    assert not ref["v_out"][5].any()
    for k, x in _pallas(p, a).items():
        np.testing.assert_array_equal(x, ref[k])
    for slots, error in (([4, -2, 1], "bounds"), ([4, 4, 1], "collision")):
        with pytest.raises(ValueError, match=error):
            _pallas(p, dict(a, slots=np.array(slots, np.int32)))
    kernel = emit_program(p, "cuda")
    check, body = kernel.stages
    assert check.kind == "scatter_validate" and check.grid_dims == (1, 1, 1)
    assert body.grid_dims == site.grid
    assert "== -1) continue;" in kernel.source and "[0] != 0) return;" in kernel.source


@pytest.mark.parametrize("d", [2048, 4096, 8192, 16384])
def test_register_row(d):
    desc = PostProjGlue(2, d, requires_grad=True, quant=True)
    p, = lower_post_proj_glue(desc)
    assert desc.smem_bytes == estimate_post_proj_smem_bytes(d) == (64 if d > 8192 else 32)
    for backend in ("cuda", "msl", "hip"):
        k = emit_program(p, backend)
        stage, = k.stages
        assert stage.reduction_stage.mode == "single_tg" and stage.block_dims[0] == desc.threads
        assert k.shared_mem_bytes == desc.smem_bytes
        assert k.source.count("b_x_in +") == k.source.count("b_proj +") == 1
        assert "b_x_in[" not in k.source and "b_proj[" not in k.source
        assert "float tile[" in k.source and not k.metadata["workspace"]
    data = dict(x_in=np.ones((2, d)), proj=np.full((2, d), 1/256), gamma=np.ones(d))
    data["proj"][0, 1] = 3/256
    result = _pallas(p, data)
    np.testing.assert_array_equal(result["r_out"], bf16_fence_np(data["x_in"] + data["proj"]))
    assert result["r_out"][0, 0] == 1 and result["r_out"][0, 1] == 1 + 1/64
    assert result["rrms_f32"].dtype == np.float32


def test_grid_and_policy():
    qkv = PostQKVGlue(8, 64, 8, RoPESpec("neox", 128, 64), qk_norm=True)
    for backend in ("msl", "hip", "cuda"):
        k = emit_program(lower_post_qkv_glue(qkv), backend)
        assert k.stages[0].grid_dims == qkv.grid == (8, 20, 1)
        assert k.shared_mem_bytes == 0 and k.stages[0].block_dims == (128, 1, 1)
        assert "row >= int(active_M)" in k.source and ".y) * 4 + tid / 32" in k.source
        assert "threadgroup_barrier" not in k.source and "__syncthreads" not in k.source
    a, b = PostProjVariant.OPTION_A, PostProjVariant.OPTION_B
    assert select_post_proj_variant(128, device="b300_mig1g_sm103", epilogue_supported=True) == b
    assert select_post_proj_variant(512, device="b300_mig1g_sm103", epilogue_supported=True) == a
    assert select_post_proj_variant(17, epilogue_supported=True) == a
    assert select_post_proj_variant(17, m_star=17, epilogue_supported=True) == b
    assert select_post_proj_variant(512) == b
    for kw in (dict(split_k=2), dict(requires_grad=True), dict(checkpoint_conflict=True), dict(opaque_gemm=True)):
        assert select_post_proj_variant(512, epilogue_supported=True, **kw) == b
    for kw in (dict(inplace=True), dict(variant=a)):
        with pytest.raises(ValueError):
            PostProjGlue(1, 8192, requires_grad=True, **kw)
    assert len(lower_post_proj_glue(PostProjGlue(256, 4096, a))) == 2
    assert can_fold_norm_gamma() == (True, "ok")
    for codec in ("w8a8", "mxfp8", "nvfp4"):
        assert not can_fold_norm_gamma(activation_codec=codec)[0]
    for codec in ("q4_g64", "awq", "nvfp4", "mxfp8"):
        assert not can_fold_norm_gamma(weight_codec=codec)[0]
    assert not can_fold_norm_gamma(consumers=("fp32 router", "quantized GroupedMoE"))[0]


def test_epilogue_selection_and_fences():
    model = models.qwen3_30b_a3b(layers=1)
    plan = build_glue_plan(model, m=512, device="b300_mig1g_sm103", epilogue_supported=True)
    qkv, attn, moe = plan.selections
    assert qkv.candidate.family == "PostQKVGlue"
    assert attn.candidate.op_ids == ("l0.o_proj", "l0.residual", "l0.mlp_norm")
    assert attn.candidate.gamma_folding[0] is False
    assert all(len(s.programs) == 2 for s in (attn, moe))
    a = PostProjGlue(2, 4096, PostProjVariant.OPTION_A, bias=True, quant=True)
    epilogue, norm = lower_post_proj_glue(a)
    fused, = lower_post_proj_glue(replace(a, variant=PostProjVariant.OPTION_B))
    case, = make_numcheck_cases(fused)
    data, _ = case.make_inputs(45, case.default_shape, ())
    first = _pallas(epilogue, data)
    second = _pallas(norm, {**first, "gamma": data["gamma"]})
    for k, out in _pallas(fused, data).items():
        np.testing.assert_array_equal(out, {**first, **second}[k])
    assert select_post_proj_variant(1, d=32768, epilogue_supported=True) == PostProjVariant.OPTION_A
    assert select_post_proj_variant(1, immediate_norm=False, epilogue_supported=True) == PostProjVariant.OPTION_A
    assert can_fold_norm_gamma(dynamic_quant=True)[0] is False
    assert can_fold_norm_gamma(prepacked_weights=True)[0] is False


def test_yarn_untruncated_ramp_and_position_broadcast():
    spec = RoPESpec("neox", 128, 64, schedule_kind="yarn", schedule_params=(2., 8192., 16., 2.),
                    truncate=False, attention_factor=1.25)
    i = np.arange(32, dtype=np.float64)
    lo, hi = (32 * np.log(8192 / (math.tau * b)) / np.log(10000) for b in (16, 2))
    u = np.clip((i - lo) / (hi - lo), 0, 1)
    expected = (10000. ** (-i / 32) * (1 - u + u / 2)).astype("f")
    np.testing.assert_array_equal(compute_inv_freq_f32(spec), expected)
    assert compute_rope_mscale_f32(spec) == 1.25
    x = np.ones((2, 2, 256), "f")
    out = apply_rope_reference(x, np.array([0, 17]), spec, phase_precision="f64")
    assert np.all(out[:, 0, :64] == 1.25)
    np.testing.assert_array_equal(out[..., :128], out[..., 128:])
    assert not np.array_equal(out[:, 0], out[:, 1])
    with pytest.raises(ValueError):
        apply_rope_reference(x[..., :-1], 1, spec)


def test_tpu_union():
    profile = TPU_HARDWARE_PROFILES["tpu_v6e_1"]
    model = models.qwen3_30b_a3b(layers=2)
    plan = lower_tpu_execution_plan(model, profile, glue=True)
    verify_tpu_execution_plan(plan, profile)
    owners = {k: i for i, l in enumerate(plan.launches) for k in l.op_ids}
    for i, (launch, stage) in enumerate(zip(plan.launches, plan.stages)):
        if launch.family.endswith("Glue"):
            assert len(launch.live_outputs) == 3
            assert sum(n for _, n in launch.live_outputs) == stage.write_bytes
            assert launch.vmem_bytes >= stage.write_bytes
            assert len(stage.block_shapes) == 3
        if launch.family == "PostQKVGlue":
            assert len(launch.weight_layouts) == 2
            assert len(launch.dependencies) == 3
        for op in model.ops:
            if op.op_id in launch.op_ids:
                assert all(owners[k] == i or owners[k] in launch.dependencies for k in op.inputs if k in owners)
    assert owners["l0.out"] == owners["l1.attention_norm"]


@pytest.mark.skipif(sys.platform != "linux", reason="pthread_barrier_t")
def test_emitted_arithmetic_on_cpu(tmp_path):
    """Execute the generated C++ with the repository's CPU shuffle/barrier simulator."""
    sim = HOST_SIM.replace('#include "mock.h"', '').replace("waves[4]", "waves[8]").replace(
        "lanes[2][128]", "lanes[2][256]")
    source = [MOCK_HEADER.replace("#pragma once", "#define __constant__ const"), sim]
    main = ["int main() {"]
    payload, expected = bytearray(), []
    programs = [_rotary_program(RoPESpec(layout, 128, r)) for layout in ("neox", "interleaved")
                for r in (64, 128)]
    programs.append(lower_post_qkv_glue(PostQKVGlue(2, 4, 1, RoPESpec("neox", 128, 64), qk_norm=True)))
    programs.extend(lower_post_proj_glue(PostProjGlue(2, 8192, quant=True)))
    types = dict(bf16="__nv_bfloat16", f32="float", i32="int", i8="int8_t")
    for i, p in enumerate(programs):
        p = replace(p, name=f"probe_{i}")
        kernel = emit_program(p, "cuda")
        body = re.sub(r"^#include.*$", "", kernel.source, flags=re.M)
        source.append(f"namespace run{i} {{\n{body}\n}}")
        case, = make_numcheck_cases(p)
        data, _ = case.make_inputs(7, case.default_shape, ())
        if "p" in data:
            data["p"][:] = 7
            data["x"] = np.arange(1, 129, dtype="f")[None]
        if "position" in data:
            data["position"][:] = (17, 7)
        ref = eval_subgraph_fp64(p, data, active_m=1)
        main.append("{")
        plan = schedule_program(p, "cuda")
        for t in plan.bindings:
            x = data[t.name] if t.name in data else ref[t.name]
            main.append(f"alignas(16) {types[t.dtype]} b_{t.name}[{x.size}] = {{}};")
            if t.name in data:
                if t.dtype == "bf16":
                    x = (x.view("u4") >> 16).astype("u2")
                payload.extend(x.tobytes())
                main.append(f"if (fread(b_{t.name}, sizeof(b_{t.name}), 1, stdin) != 1) return 1;")
        stage, = kernel.stages
        m, groups, _ = stage.grid_dims
        args = ", ".join((*kernel.metadata["bindings"][0][:-1], "1u"))
        main.append(f"launch({m},{groups},{stage.block_dims[0]},[&]{{run{i}::{kernel.entry_points[0]}({args});}});")
        for t in plan.bindings:
            if t.name in ref:
                main.append(f"fwrite(b_{t.name}, sizeof(b_{t.name}), 1, stdout);")
                expected.append((t, ref[t.name]))
        main.append("}")
    exe = tmp_path / "simulate"
    subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-x", "c++", "-", "-o", str(exe)],
                   input="\n".join((*source, *main, "}")), text=True, check=True)
    result = subprocess.run([exe], input=payload, stdout=subprocess.PIPE, check=True, timeout=30)
    offset = 0
    for t, ref in expected:
        dtype = np.uint16 if t.dtype == "bf16" else ref.dtype
        got = np.frombuffer(result.stdout, dtype, count=ref.size, offset=offset)
        offset += got.nbytes
        if t.dtype == "bf16":
            got = (got.astype("u4") << 16).view("f")
        np.testing.assert_allclose(got.reshape(ref.shape), ref, atol=2e-5, rtol=2e-6, err_msg=t.name)
    assert offset == len(result.stdout)
