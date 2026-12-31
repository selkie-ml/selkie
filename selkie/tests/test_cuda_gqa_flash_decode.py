"""CPU checks for grouped CUDA decode, graph routing and runtime cascade controls."""
from dataclasses import replace
import subprocess
import sys

import pytest

from selkie.backends.cuda_cute import cascade_attn, emit, graph_runner, stage_open
from selkie.lower import gqa_flash_decode as gqa, plan, prefix_tree
from selkie.tests.graphs import routed_block


def _ir(batch=1, codec=gqa.KVCodec("bf16"), gate=False):
    return gqa.GQAFlashDecodeIR(batch, 1, 8, 4, 128, 128, gqa.Disjoint(None, None),
                                codec, gate=gate, capacity=4096)


@pytest.mark.parametrize("codec", ["bf16", "fp8", "fp8_e4m3fn"])
def test_static_grouped_kernels(codec):
    src = emit.emit_flash_decoding_kernel("sm103", 40, 8, 128, kv_codec=codec, pdl_overlap=True)
    stem = "selkie_gqa_decode_" + ("bf16" if codec == "bf16" else "fp8") + "_d128_t4_"
    for name in (stem + "direct", stem + "split", "selkie_flash_merge_128",
                 "selkie_flash_decode", "selkie_flash_merge"):
        assert f'extern "C" __global__ void {name}(' in src
    assert "@wait" not in src and "@trigger" not in src
    body = src.split("void gqa_decode_d128_t4(", 1)[1].split('extern "C"', 1)[0]
    assert body.index("cudaGridDependencySynchronize") < body.index("gqa_load8(k + offset)")
    assert body.index("cudaTriggerProgrammaticLaunchCompletion") > body.index("gqa_store<GATED>")
    for token in ("float k_scale, float v_scale", "vf[i] *= v_scale", "k_scale) * rsqrtf(128.f)",
                  "SUBWARPS = 8", "t_next = t + SUBWARPS", "gi < g_cnt",
                  "(sub & 1) ? 0xffff0000u : 0x0000ffffu", "fmax_nan(peak[gi], dot)",
                  "__float_as_uint(peak[gi]) != 0xff800000u && !selkie_nan(next)",
                  "flash_weight(peak[gi], next)", "flash_weight(dot, next)"):
        assert token in body
    assert "0.0625f" not in body and "0.03125f" not in body
    for offset in (8, 4, 2, 1):
        assert f"__shfl_xor_sync(sub_mask, dot, {offset}, 16)" in body
    assert body.count("__shared__") == 3
    for array in ("sm_peak[4][8]", "sm_mass[4][8]", "sm_acc[4][8][128]"):
        assert f"__shared__ float {array}" in body
    assert "mass == 0.f ? 0.f : num / mass" in src
    if codec == "bf16":
        assert "reinterpret_cast<const uint4*>(x)" in src and "(x) & 15u" in src
    else:
        assert "reinterpret_cast<const uint2*>(x)" in src and "(x) & 7u" in src
        assert "unpack_e4m3fn4_prmt(raw.x)" in src and "selkie_flash_decode_gqa_fp8_d128(" in src


def test_legacy_and_custom_scales():
    legacy = emit.emit_certification_bundle("sm89")
    direct = legacy.split("if (splits == 1) {")[1].split("}")[0]
    assert "selkie_gqa_decode_fp8_d128_t4_direct<<<" in direct
    assert "scratch" not in direct and "flash_merge" not in direct
    assert "selkie_flash_decode_gqa_fp8_d128<<<" in legacy
    assert "L, H, KV, S, 0.0625f, 0.03125f);" in legacy
    assert "selkie_flash_merge_128<<<batch*h,128,0,stream>>>(scratch,out,hd,splits)" in legacy
    src = emit.emit_flash_decoding_kernel("sm89", 32, 8, 128, k_scale=.125, v_scale=.25)
    assert "kv_load4(k+offset,d,D,0.125f)" in src and "kv_load4(v+offset,d,D,0.25f)" in src
    assert src.count("float k_scale = 0.125f, float v_scale = 0.25f") == 2
    assert "selkie_gqa_decode_" not in emit.emit_flash_decoding_kernel("sm89", 32, 8, 64)
    with pytest.raises(ValueError):
        emit.emit_flash_decoding_kernel("sm89", 32, 8, 128, v_scale=float("nan"))


@pytest.mark.parametrize("gate", [False, True])
def test_scheduled_routes(gate):
    ir = _ir(16, gate=gate)
    direct = emit.select_cuda_decode_schedule(ir, arch="sm89")
    assert direct == gqa.select_split_kv(ir, gqa.l4_resources())
    assert direct.direct_write and direct.split_k == 1 and direct.workspace_bytes == 0
    src = emit.emit_grouped_flash_decode(ir, direct, arch="sm_89")
    assert "selkie_gqa_decode_bf16_d128_t4_direct(" in src
    assert "_t4_split(" not in src and "selkie_flash_merge" not in src
    entry = src.split("_t4_direct(")[1]
    assert "scratch" not in entry and "float* out" in entry
    assert ("const float* gate" in entry) == gate
    assert f"gqa_decode_d128_t4<true, true, {str(gate).lower()}>" in entry
    assert "if (mass != 0.f && gate) y *= selkie_sigmoid(gate[i])" in src

    ir = _ir(3, gate=gate)
    split = emit.select_cuda_decode_schedule(ir, arch="sm_103a")
    assert split.split_k == 3 and split.workspace_bytes == 3 * 32 * 3 * 130 * 4
    src = emit.emit_grouped_flash_decode(ir, split, arch="sm103")
    assert "selkie_gqa_decode_bf16_d128_t4_split(" in src and "_t4_direct(" not in src
    assert "dst + (r * S + s) * 130" in src and "partial[0] = m_peak; partial[1] = m_mass" in src
    assert "gqa_decode_d128_t4<true, false, false>" in src
    merge = src.split("void selkie_flash_merge_128(")[1]
    assert "for (int s = 0; s < S; ++s)" in merge and "(row * S + s) * (D + 2)" in merge
    assert merge.index("if (p[1] == 0.f) continue") < merge.index("flash_weight")
    assert f"gqa_store<{str(gate).lower()}>" in merge


def test_schedule_overrides_and_width_guard():
    ir = _ir(codec=gqa.fp8_e4m3fn_codec(.125, .25))
    resources = gqa.l4_resources().with_driver_overrides(driver_n_cu=42)
    schedule = emit.select_cuda_decode_schedule(ir, arch="sm90", ctx=512,
                                                resources=resources, candidate_splits=[2])
    assert schedule == gqa.select_split_kv(ir, resources, ctx=512, candidate_splits=[2])
    src = emit.emit_grouped_flash_decode(ir, schedule, arch="sm90")
    assert "float k_scale = 0.125f, float v_scale = 0.25f" in src
    with pytest.raises(ValueError, match="D=128"):
        emit.emit_grouped_flash_decode(replace(ir, d_v=64), schedule, arch="sm90")


def test_graph_direct_and_legacy_split():
    physical = plan.lower(routed_block(max_batch=2))
    graph = graph_runner.build_cuda_graph_plan(physical, flash_splits=1, decode_route="direct")
    assert graph.decode_route == "direct" and graph.flash_splits == 1
    decode, = [n for n in graph.nodes if n.kernel_name.startswith("selkie_flash_")]
    assert decode.kernel_name == "selkie_flash_decode" and decode.route == "direct"
    assert decode.direct_write and decode.workspace_bytes == 0
    assert (decode.grid, decode.threads) == ((16, 1, 1), (32, 1, 1))
    src = emit.emit_flash_decoding_kernel("sm89", 2, 1, 32, kv_codec="bf16", splits=1, route=decode.route)
    entry = src.split("void selkie_flash_decode(")[1].split("void selkie_flash_merge(")[0]
    assert "scratch" not in entry and "out[i] = y" in entry
    with pytest.raises(ValueError, match="flash_splits"):
        graph_runner.build_cuda_graph_plan(physical, flash_splits=2, decode_route="direct")
    with pytest.raises(ValueError):
        replace(graph, decode_route="split")
    for count in (1, 4):
        split = graph_runner.build_cuda_graph_plan(physical, flash_splits=count)
        assert split.decode_route == "split" and split.plan_digest != graph.plan_digest
        stages = [n for n in split.nodes if n.route == "split"]
        assert [n.kernel_name for n in stages] == ["selkie_flash_decode", "selkie_flash_merge"]
        assert all(n.workspace_bytes == 16 * count * 34 * 4 and not n.direct_write for n in stages)


def test_cascade_positions_are_runtime_data():
    tree = prefix_tree.plan_tree([-1, 0, 0], [0]*3, [0, 1, 1], 512, 64, 4, suffix_len=64,
                                 profile=prefix_tree.L4_SM89, H=32, KV=8, D=128, bucket_m=4)
    a, b = (cascade_attn.lower_prefix_tree_plan(replace(tree, positions=pos), arch="sm89")
            for pos in ((0, 1, 1), (21, 22, 23)))
    assert a["positions"] == (0, 1, 1, 0) and b["positions"] == (21, 22, 23, 0)
    assert a["source_key"] == b["source_key"] and a["source"] == b["source"]
    src = a["source"]
    assert "positions[]=" not in src and "NPOS" not in src
    assert src.count("const unsigned* tree, const int* positions, float* partial") == 12
    assert src.count("!positions || B*M<=0") == 2
    args = dict(n_heads=32, kv_heads=8, head_dim=128, prefix_kv_splits=1)
    assert src == cascade_attn.emit_cascade_prefix_attn_source("sm89", **args, window=64)
    plain = cascade_attn.emit_cascade_prefix_attn_source("sm89", **args)
    assert plain.count("const unsigned* tree, float* partial, float* out") == 12
    for live in ("active_m", "nullptr"):
        assert plain.count(f"plen,slen,{live},tree,partial,out,B,M,P,S,lo,nullptr") == 6


def test_tensor_cascade_masks_poison_per_row():
    src = cascade_attn.emit_cascade_prefix_attn_source(
        "sm89", n_heads=32, kv_heads=8, head_dim=128, prefix_kv_splits=4)
    tensor = src.split("void tensor_cascade(")[1]
    assert tensor.index("cp.async.wait_group 0") < tensor.index("key=0") < tensor.index("mma16(score")
    assert tensor.index("val=0") < tensor.index("trans16(vals") < tensor.index("mma16(acc")
    assert tensor.count("& 0x7fffu)>=0x7f80u") == 2
    assert "bad |= ok && (!finite || bad_kv[col-start])" in tensor
    assert "poison[r] |=" in tensor and "if(poison[r])" in tensor


def test_open_stage_and_framework_free_emission():
    assert "lower/gqa_flash_decode" in stage_open.CORE
    assert "selkie/lower/gqa_flash_decode.py" in stage_open.manifest(numcheck=False)
    subprocess.run([sys.executable, "-B", "-c", """
import sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] == 'torch':
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
assert 'torch' not in sys.modules
from selkie.backends.cuda_cute import cascade_attn, emit, graph_runner
from selkie.lower.gqa_flash_decode import GQAFlashDecodeIR, Disjoint, KVCodec
ir = GQAFlashDecodeIR(1, 1, 8, 4, 128, 128, Disjoint(None, None), KVCodec('bf16'), capacity=512)
schedule = emit.select_cuda_decode_schedule(ir, arch='sm89')
assert emit.emit_grouped_flash_decode(ir, schedule, arch='sm89')
assert emit.emit_flash_decoding_kernel('sm89', 32, 8, 128)
assert 'torch' not in sys.modules
"""], check=True, timeout=30)
