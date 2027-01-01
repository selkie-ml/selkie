"""Offline Metal 4 glue certification. Never create a device or a command queue."""
from dataclasses import replace
from itertools import product
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from selkie import models
from selkie.backends.metal4 import DEFAULT_REGISTRY, compile_model_metal4, registry
from selkie.backends.metal4.compile_model import _Layout, _glue_regions
from selkie.backends.metal4.glue_kernels import (
    build_post_qkv_glue, build_proj_residual, build_residual_rmsnorm,
)
from selkie.backends.metal4.qwen4_kernels import Tape
from selkie.ir import AccessMode
from selkie.lower.execution_plan import BarrierKind, verify_execution_plan
from selkie.lower.fusion import fuse_model
from selkie.lower.glue import (
    DirectAppendBinding, KVDestinationMode, PostProjGlue, PostProjVariant, PostQKVGlue,
)
from selkie.models.llama import _Decoder
from selkie.ops import OpKind
from selkie.rope import (
    RoPESpec, apply_rope_reference, compute_inv_freq_f32, compute_rope_mscale_f32,
    rope_canary_check, rope_spec_from_op,
)


def _compile(tmp_path, source, std):
    if not shutil.which("xcrun"):
        pytest.skip("requires the offline Metal toolchain")
    assert "metal_packed_numeric" not in source
    src, air = tmp_path / "glue.metal", tmp_path / "glue.air"
    src.write_text(source)
    result = subprocess.run(["xcrun", "metal", "-std=" + std, "-Werror", "-c", str(src),
                             "-o", str(air)], capture_output=True, text=True)
    assert result.returncode == 0 and "warning:" not in result.stderr, result.stderr
    assert air.stat().st_size


def _direct():
    return DirectAppendBinding("cache", (16*1024, 1024, 128, 1), 16, (5, 6, 8, 9),
                               (True, True, False, True), "exclusive stream")


STANDARDS = ("metal4.0", "metal4.1")


@pytest.mark.parametrize("std", STANDARDS)
@pytest.mark.parametrize("layout,r,codec,mode,norm,bias", tuple(product(
    ("neox", "interleaved"), (64, 128), ("bf16", "fp8"), KVDestinationMode, (False, True), (False, True))))
def test_compile_post_qkv(tmp_path, std, layout, r, codec, mode, norm, bias):
    direct = mode is KVDestinationMode.DIRECT_APPEND
    site = PostQKVGlue(4, 32, 8, RoPESpec(layout, 128, r), kv_codec=codec, qk_norm=norm,
                       bias=tuple("qkv") if bias else (), destination=mode,
                       binding=_direct() if direct else None)
    kernel = build_post_qkv_glue(site, bf16_before_scale=True, scale_offset=1.)
    assert kernel.destination is mode
    assert ("cache[" in kernel.source) == direct
    assert ("pending_k[" in kernel.source) != direct
    assert ("simd_sum(ss)" in kernel.source) == norm
    assert ("v_bias[" in kernel.source) == bias
    _compile(tmp_path, kernel.source, std)


@pytest.mark.parametrize("std", STANDARDS)
@pytest.mark.parametrize("d", (1, 2048, 4096, 8192, 8193, 16384))
@pytest.mark.parametrize("quant", (False, True))
def test_compile_row(tmp_path, std, d, quant):
    site = PostProjGlue(4, d, quant=quant, bias=True, emit_rrms=d != 1)
    kernel = build_residual_rmsnorm(site, quant_codec="int8" if d <= 4096 else "e4m3fn",
                                    fixed_scale=.125 if d in (1, 16384) else None)
    _compile(tmp_path, kernel.source, std)


@pytest.mark.parametrize("std", STANDARDS)
def test_compile_proj_residual(tmp_path, std):
    kernel = build_proj_residual(PostProjGlue(4, 4096, PostProjVariant.OPTION_A, bias=True))
    assert "x_new[base+i]=bfloat(bf16_fence(" in kernel.source
    _compile(tmp_path, kernel.source, std)


@pytest.mark.parametrize("std", STANDARDS)
@pytest.mark.parametrize("name", ("post_qkv_glue", "residual_rmsnorm"))
def test_compile_bound_shader(tmp_path, std, name):
    model = models.qwen3_30b_a3b(layers=1, kv_codec="fp8")
    bundle = compile_model_metal4(model, buckets=(1,))
    kernel = next(k for k in bundle.execution_plan.kernels if k.entry_name == name)
    _compile(tmp_path, kernel.msl_source, std)


def _context(model):
    graph = fuse_model(model)
    tensors = {t.name: t for op in model.ops for t in op.outputs}
    layout = _Layout(graph, None, model.max_len, tensors, True)
    tape = Tape(layout, 4, "verify")
    for name in tensors:
        if name not in tape.ids:
            tape.temp(name, 4*int(np.prod(tensors[name].shape[2:]))*2)
    return registry.EmitContext(graph, layout, tape, "target_verify", False, tensors, {})


def _check_constants(source, spec):
    values = re.search(r"inv_freq_bits\[\] = \{ (.*?) \};", source)[1]
    bits = [int(word[:-1], 16) for word in values.split(", ")]
    np.testing.assert_array_equal(bits, compute_inv_freq_f32(spec).view(np.uint32))
    scale = np.float32(compute_rope_mscale_f32(spec)).view(np.uint32)
    assert f"mscale=as_type<float>(0x{scale:08x}u)" in source
    assert "float si=metal::precise::sincos(phase, co)" in source and "pow(" not in source


@pytest.mark.parametrize("std", STANDARDS)
@pytest.mark.parametrize("layout", ("neox", "interleaved"))
def test_compile_position(tmp_path, std, layout):
    ctx = _context(models.llama3_8b(layers=1))
    node = next(o for o in ctx.graph.model.ops if o.op is OpKind.PositionalEncode)
    # Companion layout metadata is outside the closed schema-v2 model attributes.
    p = dict(node.attrs, rotary_dim=64, rope_layout=layout, q_scale=.75)
    node = replace(node, attrs=tuple(p.items()))
    registry._emit_position(ctx, node, p)
    artifact, = ctx.tape.artifacts.values()
    source = artifact.msl_source
    _check_constants(source, rope_spec_from_op(node))
    assert ("j=i+R/2" if layout == "neox" else "i=2*pair_idx") in source
    assert "if (offset<R)" in source and "rcb.row_pos[m]" in source and "y*0.75f" in source
    _compile(tmp_path, source, std)


@pytest.mark.parametrize("layout,r", tuple(product(("neox", "interleaved"), (64, 128))))
def test_rope(layout, r):
    spec = RoPESpec(layout, 128, r, 1e6, "yarn", (4., 8192.))
    site = PostQKVGlue(4, 32, 8, spec, kv_codec="fp8", q_scale=.25)
    source = build_post_qkv_glue(site).source
    _check_constants(source, spec)
    assert ("p+R/2" if layout == "neox" else "i=2*p, j=i+1") in source
    assert "if (p<R/2) ab=rotate_pair" in source and "ab*=0.25f" in source
    assert source.count("rotate_pair(ab, rcb.row_pos[row]") == 2
    assert "pack_e4m3fn(bf16_fence(ab.x)*16.f)" in source
    assert "pack_e4m3fn(float(v_in[base+i])*32.f)" in source
    assert rope_canary_check(spec) > 10
    x = np.arange(128, dtype=np.float32)
    np.testing.assert_array_equal(apply_rope_reference(x, 7, spec, q_scale=.25)[r:], .25*x[r:])


@pytest.mark.parametrize("m,kv", tuple(product((1, 4, 8), (4, 8))))
def test_head_budget(m, kv):
    k = build_post_qkv_glue(PostQKVGlue(m, 32, kv, RoPESpec("neox", 128, 128)))
    assert k.grid == (m, (32+2*kv)//4, 1) and k.grid[0]*k.grid[1] <= 480
    assert k.threads == 128 and k.tg_mem_bytes == k.wg_barriers == 0
    assert "row=tg.x" in k.source and "row>=M" in k.source and "tg.y>=M" not in k.source
    assert "threadgroup_barrier" not in k.source


@pytest.mark.parametrize("d,quant", tuple(product((1, 257, 2048, 4096, 8192, 8193, 16384), (False, True))))
def test_row_budget(d, quant):
    site = PostProjGlue(4, d, quant=quant)
    k = build_residual_rmsnorm(site)
    assert k.threads == (256 if d <= 8192 else 512)
    assert k.tg_mem_bytes == k.threads//8 <= 64 <= 16384
    assert k.wg_barriers == (3 if quant else 1)
    assert f"threadgroup float partial[{k.threads//32}]" in k.source
    assert ("ushort4 saved[" if d % (4*k.threads) == 0 else "ushort saved[") in k.source
    assert k.source.count("x_in[") == k.source.count("proj[") == k.source.count("x_new[") == 1
    assert "device const bfloat *x_in" in k.source and "device bfloat *x_new" in k.source
    assert ("simd_max(" in k.source) == quant
    with pytest.raises(ValueError):
        build_residual_rmsnorm(site, inputs=("x_new", "proj"))


def test_rejections():
    for d in (-1, 0, 16385):
        with pytest.raises(ValueError):
            build_residual_rmsnorm(PostProjGlue(1, d))
    spec = RoPESpec("neox", 128, 128)
    site = PostQKVGlue(4, 32, 8, spec, destination=KVDestinationMode.DIRECT_APPEND, binding=_direct())
    for kwargs in (dict(tree_verify=True), dict(commit_bindings=("journal",)), dict(binding=None),
                   dict(m=3), dict(binding=replace(_direct(), strides=(1, 1, 1, 1)))):
        with pytest.raises(ValueError):
            build_post_qkv_glue(replace(site, **kwargs))
    for kwargs in (dict(ownership_proof=" "), dict(row_positions=(4, 4, 5, 6)), dict(capacity=5)):
        with pytest.raises(ValueError):
            replace(_direct(), **kwargs)
    for kind in ("target_verify", "target_vacr", "target_commit"):
        with pytest.raises(ValueError):
            build_post_qkv_glue(site, kind=kind)
    assert "slots[] = { 5l, 6l, -1l, 9l }" in build_post_qkv_glue(site).source


def _qwen3_8b():
    g = _Decoder(4096, 151936, 1, 4096, 8, "bf16", "bf16", 1e-6)
    x = g.embed()
    for i in range(36):
        with g.layer(i):
            y = g.norm("attention_norm", x, g.d)
            y = g.gqa(y, 32, 8, 128, 1_000_000., 1., qk_norm=True)
            x = g.act("residual", "add", g.d, x, y)
            y = g.swiglu(g.norm("mlp_norm", x, g.d), 12288)
            x = g.act("out", "add", g.d, x, y)
    return g.finish("Qwen3-8B", g.norm("final_norm", x, g.d))


def _counts(plan):
    return (sum(len(e.ops) for e in plan.epochs),
            sum(e.pre_barrier is not BarrierKind.NONE for e in plan.epochs))


def _launches(plan):
    return [o for e in plan.epochs for o in e.ops]


@pytest.mark.parametrize("builder,ar,verify", [
    (models.llama3_8b, ((393, 392), (265, 264)), ((389, 388), (261, 260))),
    (_qwen3_8b, ((513, 512), (297, 296)), ((509, 508), (293, 292))),
    (models.qwen3_30b_a3b, ((778, 729), (490, 489)), ((773, 724), (485, 484))),
])
def test_plans(builder, ar, verify):
    # Other tests may have loaded an optional SDK in the parent interpreter.
    script = f"""
from {builder.__module__} import {builder.__name__} as builder
from selkie.tests.test_w45_metal4_glue import _check_plans
_check_plans(builder, {ar!r}, {verify!r})
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, timeout=60)


def _check_plans(builder, ar, verify):
    model = builder()
    old = compile_model_metal4(model, buckets=(1, 4), enable_glue=False)
    new = compile_model_metal4(model, buckets=(1, 4))
    for bundle in (old, new):
        for plan in bundle.plans:
            verify_execution_plan(plan, cache_line_bytes=bundle.cache_line_bytes)
        assert bundle.graph.commit_bindings == model.commit_bindings
    for kind, expected in (("target_ar", ar), ("target_verify", verify)):
        assert tuple(_counts(b.named_plans[kind][0]) for b in (old, new)) == expected
        launches = _launches(new.named_plans[kind][0])
        assert sum(o.op_id.startswith("post_qkv_glue_") for o in launches) == len(model.visits)
        assert sum(o.op_id.startswith("residual_rmsnorm_") for o in launches) == 2*len(model.visits)
    before, after = (b.named_plans["target_commit"][0] for b in (old, new))
    assert before.epochs == after.epochs and before.kernels == after.kernels
    assert "torch" not in sys.modules and "mlx" not in sys.modules


@pytest.mark.parametrize("builder,digest", [
    (models.llama3_8b, "34bbdcec721efadbe383c2b23632c90af720b8370a8322f84481614e271a0e1b"),
    (models.qwen3_30b_a3b, "c4905e966efe8b7967aa4f3624af8b0014a5e46ee86e973c30cebc234bc44a28"),
])
def test_legacy_replay(builder, digest):
    plan = compile_model_metal4(builder(), buckets=(1,), enable_glue=False).execution_plan
    assert plan.plan_digest == digest


def test_certified_tape_unchanged():
    model = models.qwen4_35b_a3b(models.Qwen4Config.tiny())
    before = compile_model_metal4(model, buckets=(1, 4), enable_glue=False)
    after = compile_model_metal4(model, buckets=(1, 4))
    assert before.named_plans == after.named_plans
    assert not any(k.entry_name == "post_qkv_glue" for k in after.execution_plan.kernels)


@pytest.mark.parametrize("separate", (False, True))
def test_journal_and_live_out(separate):
    model = models.qwen3_30b_a3b(layers=1, kv_codec="fp8")
    bundle = compile_model_metal4(model, buckets=(1, 4), ar_inplace=False,
                                  disabled_rules=("fanout_linear",) if separate else ())
    for kind, (plan,) in bundle.named_plans.items():
        verify_execution_plan(plan)
        launches = _launches(plan)
        names = [o.op_id.rpartition("_")[0] for o in launches]
        assert ("commit_kv_linear" in names) == (kind != "target_verify")
        if kind == "target_commit":
            assert "post_qkv_glue" not in names
            continue
        i = names.index("post_qkv_glue")
        assert names[i+1] == "selkie_gqa"
        assert (names[i-3:i] == ["selkie_linear"]*3 if separate else names[i-1] == "selkie_fanout_linear")
        kernel = next(k for k in plan.kernels if k.kernel_id == launches[i].kernel_id)
        assert kernel.support_icb and "rcb.row_pos[row]" in kernel.msl_source
        assert "cache[" not in kernel.msl_source
        writes = [b for b in launches[i].bindings if b.access is AccessMode.WRITE]
        assert [plan.slots[b.slot_id].name for b in writes] == ["scratch", "l0.pending_k", "l0.pending_v"]
        assert [(b.slot_id, b.byte_offset) for b in writes] == [
            (b.slot_id, b.byte_offset) for b in launches[i+1].bindings[:3]]
        first, second = [op for name, op in zip(names, launches) if name == "residual_rmsnorm"]
        x, proj, residual, norm = first.bindings[:4]
        assert len({(b.slot_id, b.byte_offset) for b in (x, proj, residual, norm)}) == 4
        skip = second.bindings[0]
        assert (skip.slot_id, skip.byte_offset) == (residual.slot_id, residual.byte_offset)


def test_registry_and_misses():
    entries = {e.name: e for e in DEFAULT_REGISTRY.entries}
    for key in ("post_qkv_glue", "residual_rmsnorm", "residual_rmsnorm_quant", "proj_residual"):
        assert entries[key].priority == 75 and entries[key].supports_icb
    ctx = _context(models.qwen3_30b_a3b(layers=1))
    graph = ctx.graph
    for name, params in (("l0.q_norm", dict(eps=.1)), ("l0.k_norm", dict(group_size=128)),
                         ("l0.k_rope", dict(theta=10000.)), ("l0.q_rope", dict(rotary_dim=64))):
        def changed(region):
            node = region.ops[0]
            if node.op_id != name:
                return region
            return replace(region, ops=(replace(node, attrs=tuple(dict(node.attrs, **params).items())),))
        ctx.graph = replace(graph, ops=tuple(map(changed, graph.ops)))
        assert all(r.pattern != "post_qkv_glue" for r in _glue_regions(ctx, DEFAULT_REGISTRY))
    # A second reader of an internal tensor makes the contraction illegal.
    reader = replace(graph.ops[-1], inputs=(*graph.ops[-1].inputs, "l0.k_rope"))
    ctx.graph = replace(graph, ops=(*graph.ops[:-1], reader))
    assert all(r.pattern != "post_qkv_glue" for r in _glue_regions(ctx, DEFAULT_REGISTRY))
