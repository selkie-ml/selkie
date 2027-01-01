"""Host-executed regressions for faults, wide offsets and reduction order."""
from dataclasses import replace
import re
import subprocess
import sys

import numpy as np
import pytest

from selkie.backends.cuda_cute.train_emit import emit_cuda_training_source
from selkie.codegen import emit_cuda, emit_hip, emit_msl, emit_program
from selkie.codegen.common import CUDA_SM90, HIP_WAVE32, HIP_WAVE64, MSL_4_1
from selkie.contracts import OrderPolicy, VerificationError
from selkie.lower.glue import PostProjGlue, PostQKVGlue, lower_post_proj_glue, lower_post_qkv_glue
from selkie.lower.subgraph_ir import ReductionStage, RowOrBlockReduce
from selkie.rope import RoPESpec
from selkie.tests.test_p2_codegen_bugs import _compile, _cuda
from selkie.tests.test_training_backends import _cuda_tied_plan
from selkie.tests.test_w35_subgraph_codegen import HOST_SIM, MOCK_HEADER, Recipe, router


TARGETS = (CUDA_SM90, HIP_WAVE32, HIP_WAVE64, MSL_4_1)
EXACT = OrderPolicy.EXACT
LINUX = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires pthread_barrier_t")


def test_indexed_load_fault(tmp_path):
    g = Recipe("indexed", m=3, t=2, d=2)
    g.load("idx", "m", "i32")
    g.load("x", "td", "i32", index="idx")
    g.store("out", "md", "x", "i32")
    p = g.program()
    kernel = emit_cuda(p)
    flag, = kernel.metadata["fault_status"]
    assert kernel.metadata["workspace"][flag] == ("i32", 3)
    assert not kernel.metadata["scatter_status"]
    src = kernel.source
    idx = re.search(r"int (v\d+) = b_idx\[", src)[1]
    guard = src.index(f"if ({idx} < 0 || {idx} >= 2) return;")
    assert src.index(f"if (tid == 0) work_{flag}[row] = 1;") < guard
    assert guard < src.index("b_out[") < src.index(f"if (tid == 0) work_{flag}[row] = 0;")
    data = dict(idx=np.array([1, -1, 2], np.int32), x=np.arange(4, dtype=np.int32).reshape(2, 2))
    valid = dict(data, idx=np.array([1, 0, 1], np.int32))
    run = _cuda(tmp_path, p)
    got = run(data, warmup=valid)
    np.testing.assert_array_equal(got["work_" + flag], [0, 1, 1])
    np.testing.assert_array_equal(got["out"][0], [2, 3])
    np.testing.assert_array_equal(got["out"][1:], 0x55555555)
    np.testing.assert_array_equal(run(valid, warmup=data)["work_" + flag], 0)


def test_split_indexed_load_fault_without_scatter(tmp_path):
    g = Recipe("split_indexed", m=2, t=2, d=4)
    g.load("idx", "m", "i32")
    g.load("x", "td", index="idx")
    stage = ReductionStage("split_2pass", "d", 2, threads_per_group=32)
    g.ops.append(RowOrBlockReduce("total", "sum", "x", "d", reduction_stage=stage))
    g.store("out", "m", "total")
    p = g.program()
    kernel = emit_cuda(p)
    flag, = kernel.metadata["fault_status"]
    assert kernel.source.count(f"if (part == 0 && tid == 0) work_{flag}[row] = ") == 2
    valid = dict(idx=np.array([0, 1], np.int32), x=np.ones((2, 4), np.float32))
    got = _cuda(tmp_path, p)(dict(valid, idx=np.array([0, 2], np.int32)), warmup=valid)
    np.testing.assert_array_equal(got["work_" + flag], [0, 1])
    assert got["out"][0] == 4 and got["out"].view(np.uint32)[1] == 0x55555555


def test_oversized_active_batch_marks_all_scatter_domains(tmp_path):
    g = Recipe("oversized", m=2, c=3, t=4)
    g.load("idx", "m", "i32")
    for axis in "ct":
        g.store("out_" + axis, axis, "idx", "i32", index="idx")
    p = g.program()
    got = _cuda(tmp_path, p)(dict(idx=np.array([0, 1], np.int32)), active_m=3)
    for name, status in emit_cuda(p).metadata["scatter_status"].items():
        np.testing.assert_array_equal(got["work_" + status], [1])
        np.testing.assert_array_equal(got[name], 0x55555555)


def _heads():
    g = Recipe("heads", m=1, c=2, h=64, k=1, d=128)
    g.load("slots", "m", "i32")
    for key, axis in zip("qkv", "hkk"):
        g.load(key, "m" + axis + "d")
        g.store(key + "_out", "mhd" if key == "q" else "ckd", key, index="" if key == "q" else "slots")
    return replace(g.program(), row_schedule="head_local")


def _body(kernel):
    return re.sub(r"^#include.*$", "", kernel.source, flags=re.M)


@LINUX
def test_head_local_direct_fault(tmp_path):
    kernel = emit_cuda(_heads())
    status = kernel.metadata["scatter_status"]["k_out"]
    assert f"if (l == 0) work_{status}[0] = 1; return;" in kernel.source
    (tmp_path / "mock.h").write_text(MOCK_HEADER)
    # Invoke only the first key lane, bypassing scatter_validate entirely.
    exe = _compile(tmp_path, HOST_SIM + _body(kernel) + f"""
        int main() {{
            blockIdx.y = 16;
            for (int slot : {{-2, -1, 2}}) {{
                int fault = 0;
                {kernel.entry_points[1]}(&slot, nullptr, nullptr, nullptr, nullptr,
                                         nullptr, nullptr, &fault, 1);
                if (fault != (slot != -1)) return 1;
            }}
        }}
    """)
    subprocess.run([exe], check=True)


def _partition():
    g = Recipe("wide", m=1, h=64, d=128)
    g.load("x", "mhd")
    stage = ReductionStage("split_2pass", "d", 2, threads_per_group=128)
    for op in ("prefix_scan", "sum"):
        g.ops.append(RowOrBlockReduce(op, op, "x", "d", reduction_stage=stage))
        g.store("out_" + op, "mhd" if op == "prefix_scan" else "mh", op)
    g.quant("x", "mhd", "i8")
    return g.program()


def _register():
    p, = lower_post_proj_glue(PostProjGlue(2, 2048, quant=True))
    return p


@pytest.mark.parametrize("target", TARGETS)
def test_wide_addresses(target):
    wide = "long" if target == MSL_4_1 else "int64_t"
    head = emit_program(_heads(), target).source
    assert f"b_q[(row)*{wide}(8192)" in head
    assert f"b_q_out[(({wide}(row) * 64 + {wide}(head)) * 128 + {wide}(j))]" in head
    src = emit_program(_partition(), target).source
    assert f"work_prefix_scan[({wide}(row) * 64 + r) * 128 + j]" in src
    assert f"work_sum[({wide}(row) * 64 + r) * 2 + part]" in src
    assert f"b_out_prefix_scan[{wide}(row) * 8192 + i]" in src
    for j in ("j", "part"):
        assert f"work_scale[{wide}(row) * 2 + {j}]" in src
    assert f"[{wide}(row) * 2048 + j]" in emit_program(_register(), target).source
    ranked = emit_program(router(32, corrected=True), target).source
    assert f"{wide} pos = {wide}(row) * 8 + j;" in ranked
    assert f"{wide} tile = pos / 128;" in ranked
    assert f"for ({wide} i = t * 128;" in ranked
    assert f"i < {wide}(active_M) * 8;" in ranked
    small = emit_program(router(2, corrected=True), target).source
    assert f"for ({wide} i = 0; i < {wide}(active_M) * 8;" in small


def test_wide_address_execution(tmp_path):
    head = emit_cuda(_heads()).source
    scan = emit_cuda(_partition()).source
    load = re.search(r"b_q\[(.*?)\]", head)[1]
    store = re.search(r"b_q_out\[(.*?)\]", head)[1]
    prefix = re.search(r"work_prefix_scan\[(.*?)\] = total;", scan)[1]
    exe = _compile(tmp_path, f"""
        #include <stdint.h>
        int main() {{
            int head = 3, j = 5, r = head;
            int rows[] = {{262144, 33554432}};
            for (int row : rows) {{
                int64_t expected = int64_t(row) * 8192 + 389;
                if ({load} != expected || {store} != expected || {prefix} != expected) return 1;
            }}
        }}
    """)
    subprocess.run([exe], check=True)


def _reductions():
    g = Recipe("folds", m=1, d=128)
    g.load("x", "md")
    g.load("w", "d")
    for op in ("sum", "sum_sq", "dot", "mean", "lse", "softmax"):
        g.ops.append(RowOrBlockReduce(op, op, "x", "d", weight="w" if op == "dot" else ""))
        g.store("out_" + op, "md" if op == "softmax" else "m", op)
    return g.program()


@pytest.mark.parametrize("target", TARGETS)
def test_exact_canonical_reductions(target):
    p = _reductions()
    kernel = emit_program(p, target, order_policy=EXACT)
    assert kernel.metadata["order_policy"] == "exact"
    default = emit_program(p, target)
    assert kernel.cache_key != default.cache_key
    for policy in (OrderPolicy.ORDERED, OrderPolicy.BOUNDED):
        ordered = emit_program(p, target, order_policy=policy)
        assert ordered.source == default.source and ordered.cache_key != default.cache_key
    src = kernel.source
    wave_sum = src.split("float wave_sum(float v) {")[1].split("}")[0]
    assert "xor" not in wave_sum
    assert f"for (int src = 0; src < {target.wave_size}; ++src)" in wave_sum
    assert {"msl": "simd_shuffle(v, ushort(src))", "cuda": "__shfl_sync(0xffffffffu, v, src)",
            "hip": f"__shfl(v, src, {target.wave_size})"}[target.backend] in wave_sum
    wide = "long" if target == MSL_4_1 else "int64_t"
    loop = f"for ({wide} j = 0; j < 128; ++j)"
    assert src.count("if (lane == 0) {\n            " + loop) == 8
    assert src.count("acc = wave_bcast0(acc);") == 6
    assert src.count("mass = wave_bcast0(mass);") == 2
    assert "acc += dot4(" not in src
    site = PostQKVGlue(1, 4, 2, RoPESpec("neox", 128, 64), qk_norm=True)
    head = emit_program(lower_post_qkv_glue(site), target, order_policy=EXACT).source
    assert head.count("if (l == 0) {\n            " + loop) == 2
    if target.wave_size == 64:
        assert len(re.findall(r" = __shfl\(v\d+, 0, 32\);", head)) == 2
    else:
        assert head.count(" = wave_bcast0(") == 2


@LINUX
def test_exact_wave_bits(tmp_path):
    (tmp_path / "mock.h").write_text(MOCK_HEADER)
    # Launch exactly one wave per block, so every lane joins each shuffle.
    code = [HOST_SIM, """
        float __shfl(float v, int src, int width) {
            static float lanes[64];
            lanes[threadIdx.x] = v;
            __syncthreads();
            float result = lanes[src % width];
            __syncthreads();
            return result;
        }
        float __shfl_sync(unsigned, float v, int src) { return __shfl(v, src, 32); }
    """]
    main = ["""int main() {
        float x[128] = {1e16f, 1.f, -1e16f, 1.f}, w[128];
        for (auto& value : w) value = 1.f;
    """]
    for i, t in enumerate((CUDA_SM90, HIP_WAVE32, HIP_WAVE64)):
        p = replace(_reductions(), name=f"folds_{i}")
        kernel = emit_program(p, replace(t, max_threads=t.wave_size), order_policy=EXACT)
        code.append(f"namespace run{i} {{\n{_body(kernel)}\n}}")
        main.append(f"""{{
            float out[133] = {{}};
            launch(1, 1, {t.wave_size}, [&] {{
                run{i}::{kernel.entry_points[0]}(x, w, out, out+1, out+2, out+3, out+4, out+5, 1);
            }});
            fwrite(out, sizeof(out), 1, stdout);
        }}""")
    exe = _compile(tmp_path, "\n".join([*code, *main, "}"]))
    bits = np.frombuffer(subprocess.check_output([exe], timeout=30), np.uint32).reshape(3, 133)
    np.testing.assert_array_equal(bits[0], bits[1])
    np.testing.assert_array_equal(bits[0], bits[2])
    np.testing.assert_array_equal(bits[0].view(np.float32)[[0, 2, 3, 5]], [1, 1, 1/128, 1])


@pytest.mark.parametrize("op", ("sum", "sum_sq", "dot", "mean", "softmax", "lse", "prefix_scan"))
def test_exact_rejects_split(op):
    g = Recipe("split", m=1, d=8192)
    g.load("x", "md")
    g.ops.append(RowOrBlockReduce(op, op, "x", "d", weight="x" if op == "dot" else ""))
    g.store("out", "md" if op in ("softmax", "prefix_scan") else "m", op)
    with pytest.raises(ValueError, match="EXACT forbids split_2pass"):
        emit_cuda(g.program(), order_policy=EXACT)


def test_order_policy_validation():
    p = _reductions()
    for emit in (emit_cuda, emit_hip, emit_msl):
        with pytest.raises(ValueError, match="expected an OrderPolicy"):
            emit(p, order_policy="exact")
    with pytest.raises(ValueError, match="register_row"):
        emit_cuda(_register(), order_policy=EXACT)
    with pytest.raises(ValueError, match="Pallas"):
        emit_program(p, "pallas", order_policy=EXACT)
    bundle = emit_program(p, TARGETS, order_policy=EXACT)
    assert all(k.metadata["order_policy"] == "exact" for k in bundle.kernels)


def test_training_atomic_order():
    plan = _cuda_tied_plan()
    default = emit_cuda_training_source(plan)
    assert "atomicAdd" in default
    for policy in (OrderPolicy.ORDERED, OrderPolicy.BOUNDED):
        assert emit_cuda_training_source(plan, order_policy=policy) == default
    with pytest.raises(VerificationError, match="atomicAdd.*rmsnorm_bwd.*ce_bwd"):
        emit_cuda_training_source(plan, order_policy=EXACT)
    with pytest.raises(VerificationError, match="expected an OrderPolicy"):
        emit_cuda_training_source(plan, order_policy="exact")
