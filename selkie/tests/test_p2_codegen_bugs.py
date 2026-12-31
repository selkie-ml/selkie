"""CPU regressions for the row IR, mock Pallas and compiled device source."""
from dataclasses import replace
import re
import subprocess
import sys

import numpy as np
import pytest

from selkie.codegen import emit_program, schedule_program
from selkie.codegen.common import CUDA_SM90
from selkie.lower.subgraph_ir import (
    CodecPackLayout, Elementwise, QuantDequant, ReductionStage, RowOrBlockReduce,
    TileSpec, _candidate_reduce, _shape, decode_codec, encode_codec, eval_subgraph_fp64,
)
from selkie.tests.test_layout_view import view
from selkie.tests.test_w35_subgraph_codegen import HOST_SIM, MOCK_HEADER, MockPallas, Recipe


def _pallas(program, data, active_m=None):
    kernel = emit_program(program, "pallas")
    namespace = {}
    exec(kernel.source, namespace)
    return namespace[kernel.entry_points[0]](data, active_m, pl=MockPallas, jnp=np)


def _compile(tmp_path, source):
    exe = tmp_path / "run"
    subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
                    "-I", str(tmp_path), "-x", "c++", "-", "-o", str(exe)],
                   input=source, text=True, check=True)
    return exe


def _cuda(tmp_path, program, checks=""):
    """Compile once per graph. Return destination and workspace arrays for each launch."""
    if not sys.platform.startswith("linux"):
        pytest.skip("pthread_barrier_t simulator requires Linux")
    (tmp_path / "mock.h").write_text(MOCK_HEADER)
    for name in ("cuda_runtime", "cuda_fp16", "cuda_bf16"):
        (tmp_path / f"{name}.h").write_text('#include "mock.h"\n')
    target = replace(CUDA_SM90, max_threads=32)
    kernel = emit_program(program, target)
    dims = dict(program.dims)
    types = {"i32": ("int", np.int32), "f32": ("float", np.float32),
             "bf16": ("__nv_bfloat16", np.uint16)}
    inputs, outputs = {}, {}
    lines = [HOST_SIM, kernel.source, "int main() {", checks, "unsigned active_M;"]

    def buffer(name, dtype, shape, read=False):
        ctype, storage = types.get(dtype, ("uint8_t", np.uint8))
        lines.append(f"alignas(16) {ctype} {name}[{np.prod(shape)}];")
        if read:
            lines.append(f"if (fread({name}, sizeof({name}), 1, stdin) != 1) return 1;")
            inputs[name[2:]] = dtype
        else:
            # Poison unwritten destinations and status words, including for active_M=0.
            lines.append(f"memset(static_cast<void*>({name}), 0x55, sizeof({name}));")
            outputs[name] = (shape, storage)

    # Reuse workspace across launches while poisoning destinations each time.
    for name, (dtype, size) in kernel.metadata["workspace"].items():
        buffer("work_" + name, dtype, (size,))
    lines.append("while (fread(&active_M, 4, 1, stdin) == 1) {")
    for t in schedule_program(program, target).bindings:
        buffer("b_" + t.name, t.dtype, _shape(t.axes, dims, t.dtype), t.name not in program.outputs)
    for stage, entry, args in zip(kernel.stages, kernel.entry_points, kernel.metadata["bindings"], strict=True):
        assert args[-1] == "active_M"
        rows, parts, _ = stage.grid_dims
        lines.append(f"launch({rows}, {parts}, {stage.block_dims[0]}, [&]{{ {entry}({', '.join(args)}); }});")
    for name in outputs:
        lines.append(f"fwrite({name}, sizeof({name}), 1, stdout);")
    exe = _compile(tmp_path, "\n".join([*lines, "}", "}"]))

    def frame(data, active_m):
        stream = bytearray(np.uint32(dims["m"] if active_m is None else active_m).tobytes())
        for name, dtype in inputs.items():
            x = data[name]
            if dtype == "bf16":
                x = (x.view(np.uint32) >> 16).astype(np.uint16)
            stream.extend(x.tobytes())
        return stream

    def run(data, active_m=None, *, warmup=None):
        stream = frame(warmup, active_m) if warmup is not None else bytearray()
        stream.extend(frame(data, active_m))
        raw = subprocess.check_output([exe], input=stream, timeout=30)
        if warmup is not None:
            raw = raw[len(raw) // 2:]
        result, pos = {}, 0
        for name, (shape, storage) in outputs.items():
            x = np.frombuffer(raw, storage, np.prod(shape), offset=pos).reshape(shape)
            pos += x.nbytes
            if storage == np.uint16:
                x = (x.astype(np.uint32) << 16).view(np.float32)
            result[name.removeprefix("b_")] = x
        assert pos == len(raw)
        return result

    return run


@pytest.mark.parametrize("d,vec", [(6, 1), (6, 4), (5, 4), (8, 4)])
def test_indexed_physical_stride(tmp_path, d, vec):
    g = Recipe("table", m=3, t=5, d=d, k=4, h=2)
    g.load("idx", "m", "i32")
    g.load("a", "t", index="idx", axes="m")
    g.load("x", "td", out="full", index="idx", axes="md")
    g.load("x", "td", out="short", index="idx", axes="mk")
    g.load("x", "td", out="repeat", index="idx", axes="mhk", strides=(d, 0, 1), offset=1)
    g.load("z", "thd", index="idx", axes="mhk")
    g.ops.append(RowOrBlockReduce("ss", "sum_sq", "short", "k"))
    for key, axes in (("a", "m"), ("full", "md"), ("short", "mk"), ("repeat", "mhk"),
                      ("z", "mhk"), ("ss", "m")):
        g.store("out_" + key, axes, key)
    p = replace(g.program(), tile_spec=TileSpec(vec_width=vec))
    idx = np.array([1, 4, 0], np.int32)
    data = dict(idx=idx, a=np.arange(5, dtype=np.float32),
                x=np.arange(5*d, dtype=np.float32).reshape(5, d),
                z=np.arange(10*d, dtype=np.float32).reshape(5, 2, d))
    rows = data["x"][idx]
    expected = dict(out_a=idx, out_full=rows, out_short=rows[:, :4],
                    out_repeat=np.repeat(rows[:, None, 1:5], 2, axis=1),
                    out_z=data["z"][idx, :, :4], out_ss=(rows[:, :4] ** 2).sum(1))
    src = emit_program(p, "cuda").source
    assert ("reinterpret_cast<const float4*>" in src) == (d % 4 == 0 and vec == 4)
    for run in (eval_subgraph_fp64, _pallas):
        got = run(p, data)
        for key, value in expected.items():
            np.testing.assert_array_equal(got[key], value)
    got = _cuda(tmp_path, p)(data)
    for key, value in expected.items():
        np.testing.assert_array_equal(got[key], value)


def test_indexed_short_row_and_restrictions(tmp_path):
    g = Recipe("short_row", m=1, t=4, d=4, k=2)
    g.load("idx", "m", "i32")
    g.load("x", "td", axes="mk", index="idx")
    g.store("out", "mk", "x")
    p = g.program()
    data = dict(idx=np.array([1], np.int32), x=np.arange(16, dtype=np.float32).reshape(4, 4))
    for got in (eval_subgraph_fp64(p, data), _pallas(p, data), _cuda(tmp_path, p)(data)):
        np.testing.assert_array_equal(got["out"], [[4, 5]])
    idx, load, store = p.ops
    for change, message in ((dict(view=view((1, 2))), "indexed layout view"),
                            (dict(broadcast_from="td", axes="mtd"), "invalid broadcast"),
                            (dict(tensor=replace(load.tensor, dtype="nvfp4")), "indexed packed")):
        with pytest.raises(ValueError, match=message):
            replace(p, ops=(idx, replace(load, **change), store)).validate()


def test_decode_byte_sentinels_and_signed_scales(tmp_path):
    assert CodecPackLayout("nvfp4", scale_dtype="fp8_e4m3fn") == CodecPackLayout("nvfp4")
    g = Recipe("decode", m=4, d=4, b=1)
    for fmt in ("mxfp8", "nvfp4"):
        g.load(fmt, "md", fmt)
        g.load(fmt + "_s", "mb", "u8")
        g.ops.append(QuantDequant(fmt + "_value", fmt, fmt, fmt + "_s", decode=True))
        g.store(fmt + "_out", "md", fmt + "_value")
    p = g.program()
    data = dict(mxfp8=np.tile(np.array([126, 127, 254, 255], np.uint8), (4, 1)),
                mxfp8_s=np.array([[127], [255], [127], [127]], np.uint8),
                nvfp4=np.full((4, 2), 0x22, np.uint8),
                nvfp4_s=np.array([[254], [127], [255], [56]], np.uint8))
    mx = decode_codec(data["mxfp8"], data["mxfp8_s"], "mxfp8")
    np.testing.assert_equal(mx[0], [448, np.nan, -448, np.nan])
    assert np.isnan(mx[1]).all()
    scales = np.arange(256, dtype=np.uint8)
    finite = scales[(scales & 127) != 127, None]
    decoded = decode_codec(np.full((254, 1), 0x22, np.uint8), finite, "nvfp4")
    np.testing.assert_equal(decoded[127:], -decoded[:127])
    assert decoded[-1, 0] == -448
    for invalid in (127, 255):
        with pytest.raises(ValueError, match="E4M3FN"):
            decode_codec(data["nvfp4"][:1], np.array([[invalid]], np.uint8), "nvfp4")
    for got in (_pallas(p, data), _cuda(tmp_path, p)(data)):
        np.testing.assert_equal(got["mxfp8_out"], mx)
        np.testing.assert_equal(got["nvfp4_out"], np.repeat([[-448], [np.nan], [np.nan], [1]], 4, 1))


def test_mxfp8_peak_exponent_and_nonfinite(tmp_path):
    below = np.nextafter(np.float32(.125), np.float32(0))
    x = np.array([[below, 2.**-21], [.125, 0], [0, -0.], [2.**-149, 0],
                  [1, np.nan], [np.inf, 1], [1, -np.inf]], np.float32)
    g = Recipe("encode", m=len(x), d=2, b=1)
    g.load("x", "md")
    g.quant("x", "md", "mxfp8")
    p = g.program()
    cuda = _cuda(tmp_path, p, """
        if (encode_mxfp8(NAN) != 127 || encode_mxfp8(-NAN) != 127 ||
            nearest_code(NAN, 8, 7, 126) != 127 || encode_nvfp4(NAN) > 15) return 2;
    """)
    codes, scales = encode_codec(x.astype(np.float64), "mxfp8")
    np.testing.assert_equal(scales[:, 0], [115, 116, 0, 0, 255, 255, 255])
    np.testing.assert_equal(codes[0], [126, 1])
    np.testing.assert_equal(codes[4:], 127)
    assert encode_codec(np.array([np.nextafter(.125, 0)]), "mxfp8")[1][0] == 115
    for got in (eval_subgraph_fp64(p, dict(x=x)), _pallas(p, dict(x=x)), cuda(dict(x=x))):
        np.testing.assert_equal(got["scales"], scales)
        np.testing.assert_equal(got["packed"], codes)
        assert np.isnan(got["decoded"][4:]).all()


def test_partition_arithmetic(tmp_path):
    g = Recipe("partition", m=1, d=2**24)
    g.load("x", "md")
    for op in ("sum", "sum_sq", "prefix_scan", "lse"):
        g.ops.append(RowOrBlockReduce(op, op, "x", "d"))
        g.store("out_" + op, "md" if op == "prefix_scan" else "m", op)
    g.quant("x", "md", "i8")
    p = g.program()
    for target, wide, group in (("msl", "long", "tg"), ("hip", "int64_t", "blockIdx"),
                                ("cuda", "int64_t", "blockIdx")):
        kernel = emit_program(p, target)
        assert [s.grid_dims[1] for s in kernel.stages] == [4096] * 5 + [1]
        src = kernel.source
        assert src.count(f"{wide} part = {wide}({group}.y);") == 5
        assert f"for ({wide} p = 1; p < 4096 && p * 16777216 / 4096" in src
        assert src.count(f"for ({wide} j = part * 16777216 / 4096") == 6
        assert f"for ({wide} j = ((part + 1) * 16777216 / 4096)" in src
        assert "j + 3 < (part + 1) * 16777216 / 4096" in src
    # Execute the generated CUDA expressions without allocating a 16M-element graph.
    decl = re.search(r"int64_t part = .*?;", src)[0]
    lo, hi = re.search(r"int64_t j = (part .*?) \+ lane; j < (.*?);", src).groups()
    exe = _compile(tmp_path, f"""
        #include <stdint.h>
        int main() {{
            struct {{ unsigned y; }} blockIdx;
            unsigned parts[] = {{0, 127, 128, 4095}};
            for (unsigned i : parts) {{
                blockIdx.y = i;
                {decl}
                if ({lo} != i * 4096 || {hi} != (i + 1) * 4096) return 1;
                if (i == 4095 && {hi} != 16777216) return 2;
            }}
        }}
    """)
    subprocess.run([exe], check=True)


def test_scatter_active_batch(tmp_path):
    g = Recipe("scatter_rows", m=9, t=10)
    g.load("idx", "m", "i32")
    g.load("x", "m")
    g.store("out", "t", "x", index="idx")
    g.store("copy", "t", "x", index="idx")
    p = g.program()
    for target in ("msl", "hip", "cuda"):
        kernel = emit_program(p, target)
        status = kernel.metadata["scatter_status"]["out"]
        assert kernel.metadata["scatter_status"]["copy"] == status
        assert kernel.metadata["workspace"][status] == ("i32", 1)
        assert kernel.stages[0].kind == "scatter_validate"
        assert kernel.stages[0].grid_dims == (1, 1, 1)
        assert all(args[-1] == "active_M" for args in kernel.metadata["bindings"])
    cuda = _cuda(tmp_path, p)
    for slots, code in (([], 0), ([0], 0), ([2, 0], 0), ([0, 0], 2), ([-1], 1),
                        ([10], 1), ([1, 10], 1), ([0, 0, -1], 1), ([*range(8), 0], 2)):
        active = len(slots)
        data = dict(idx=np.array(slots + [0] * (9 - active), np.int32),
                    x=np.arange(1, 10, dtype=np.float32))
        expected = np.zeros(10, np.float32)
        if not code:
            expected[slots] = data["x"][:active]
        for run in (eval_subgraph_fp64, _pallas):
            if code:
                message = "scatter collision" if code == 2 else "row or gather index out of bounds"
                with pytest.raises(ValueError, match=message):
                    run(p, data, active_m=active)
            else:
                np.testing.assert_equal(run(p, data, active_m=active)["out"], expected)
        got = cuda(data, active)
        np.testing.assert_equal(got["work_" + status], [code])
        expected.view(np.uint32)[expected == 0] = 0x55555555
        for name in ("out", "copy"):
            np.testing.assert_equal(got[name], expected)


def test_computed_scatter_index_and_distinct_capacities(tmp_path):
    g = Recipe("computed", m=2, d=4, t=3)
    g.load("x", "md")
    stage = ReductionStage("split_2pass", "d", 2, threads_per_group=32, merge_op="max")
    g.ops.append(RowOrBlockReduce("idx", "argmax", "x", "d", reduction_stage=stage))
    g.store("full", "d", "idx", "i32", index="idx")
    g.store("short", "t", "idx", "i32", index="idx")
    p = g.program()
    info = emit_program(p, "cuda").metadata
    assert info["workspace"][info["exported_buffers"]["idx"]] == ("i32", 2)
    cuda = _cuda(tmp_path, p)
    for slots, codes in (([1, 0], [0, 0]), ([0, 3], [0, 1]), ([2, 2], [2, 2])):
        data = dict(x=np.eye(4, dtype=np.float32)[slots])
        got = cuda(data)
        for key, code in zip(("full", "short"), codes):
            np.testing.assert_equal(got["work_" + info["scatter_status"][key]], [code])
            expected = np.full_like(got[key], 0x55555555)
            if not code:
                expected[slots] = slots
            np.testing.assert_equal(got[key], expected)


def test_scatter_index_from_invalid_table_row(tmp_path):
    g = Recipe("indirect", m=2, t=2)
    g.load("row", "m", "i32")
    g.load("idx", "t", "i32", index="row")
    g.store("out", "t", "row", "i32", index="idx")
    p = g.program()
    info = emit_program(p, "cuda").metadata
    got = _cuda(tmp_path, p)(dict(row=np.array([0, 2], np.int32), idx=np.array([1, 0], np.int32)))
    np.testing.assert_equal(got["work_" + info["exported_buffers"]["idx"]], [1, -1])
    np.testing.assert_equal(got["work_" + info["scatter_status"]["out"]], [1])
    np.testing.assert_equal(got["out"], 0x55555555)


def test_split_argmax_scatter_rejects_invalid_table_row(tmp_path):
    g = Recipe("indirect_split", m=2, t=2, d=4)
    g.load("row", "m", "i32")
    g.load("scores", "td", index="row")
    stage = ReductionStage("split_2pass", "d", 2, threads_per_group=32, merge_op="max")
    g.ops.append(RowOrBlockReduce("idx", "argmax", "scores", "d", reduction_stage=stage))
    g.store("out", "d", "row", "i32", index="idx")
    p = g.program()
    valid = dict(row=np.array([0, 1], np.int32), scores=np.eye(2, 4, dtype=np.float32))
    invalid = dict(valid, row=np.array([0, 2], np.int32))
    for run in (eval_subgraph_fp64, _pallas):
        np.testing.assert_equal(run(p, valid)["out"], [0, 1, 0, 0])
        with pytest.raises(ValueError, match="row or gather index out of bounds"):
            run(p, invalid)
        np.testing.assert_equal(run(p, invalid, active_m=1)["out"], 0)

    info = emit_program(p, "cuda").metadata
    status = "work_" + info["scatter_status"]["out"]
    cuda = _cuda(tmp_path, p)
    assert cuda(valid)[status][0] == 0
    got = cuda(invalid, warmup=valid)
    np.testing.assert_equal(got["work_" + info["exported_buffers"]["idx"]], [0, -1])
    assert got[status][0] == 1
    np.testing.assert_equal(got["out"], 0x55555555)
    assert cuda(invalid, active_m=1)[status][0] == 0
    assert cuda(valid, warmup=invalid)[status][0] == 0


def test_gather_oob_guard_and_storage_types(tmp_path):
    g = Recipe("columns", m=2, d=2, k=5, t=3)
    g.load("idx", "mk", "i32")
    g.load("rows", "m", "i32")
    data = dict(idx=np.tile(np.array([-1, 1, 2, -2**31, 2**31-1], np.int32), (2, 1)),
                rows=np.array([2, 0], np.int32))
    for dtype in ("f32", "i32", "bf16"):
        g.load(dtype, "td", dtype, index="rows")
        g.ops.append(Elementwise(dtype + "_values", "gather", (dtype, "idx"), dtype=dtype))
        g.store("out_" + dtype, "mk", dtype + "_values", dtype)
        data[dtype] = (np.array([[0, 16777217], [1, 2], [7, 8]], np.int32) if dtype == "i32"
                       else np.array([[np.nan, -4], [1, 2], [7, 8]], np.float32))
    p = g.program()
    src = emit_program(p, "cuda").source
    # The row is uniform and validated once. Only the column load is conditional.
    row = re.search(r"int (v\d+) = b_rows\[.*?\];", src)[1]
    assert f"if ({row} < 0 || {row} >= 3) return;" in src
    for dtype in ("f32", "i32", "bf16"):
        assert re.search(r"if \((v\d+) >= 0 && \1 < 2\) \{[^{}]*b_" + dtype + r"\[\(" + row + r"\)", src)
    for got in (eval_subgraph_fp64(p, data), _pallas(p, data), _cuda(tmp_path, p)(data)):
        for dtype in ("f32", "i32", "bf16"):
            actual = got["out_" + dtype]
            assert actual.dtype == data[dtype].dtype
            np.testing.assert_equal(actual, [[0, 8, 0, 0, 0], [0, data[dtype][0, 1], 0, 0, 0]])


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("axes", ["md", "mdh"])
def test_empty_softmax_and_lse(tmp_path, axes, split):
    g = Recipe("normalize", m=3, d=4, h=2)
    g.load("x", axes)
    stage = ReductionStage("split_2pass", "d", 2, threads_per_group=32, merge_op="lse") if split else None
    for op in ("softmax", "lse"):
        g.ops.append(RowOrBlockReduce(op, op, "x", "d", reduction_stage=stage))
        g.store("out_" + op, axes if op == "softmax" else axes.replace("d", ""), op)
    p = g.program()
    x = np.array([[-np.inf]*4, [-np.inf, -np.inf, 1, 1], [0, np.inf, 1, 2]], np.float32)
    if axes == "mdh":
        x = np.stack((x, x[:, ::-1]), -1)
    data = dict(x=x)
    with np.errstate(invalid="ignore"):
        candidate = {"out_" + n.op: _candidate_reduce(n, data, p.validate(), dict(p.dims))
                     for n in p.ops if isinstance(n, RowOrBlockReduce)}
        results = (eval_subgraph_fp64(p, data), candidate, _pallas(p, data), _cuda(tmp_path, p)(data))
    for got in results:
        soft, lse = got["out_softmax"], got["out_lse"]
        assert soft.dtype == lse.dtype == np.float32
        assert (soft[0] == 0).all() and not np.signbit(soft[0]).any()
        assert np.isneginf(lse[0]).all()
        np.testing.assert_equal(soft[1], np.where(np.isfinite(x[1]), .5, 0))
        np.testing.assert_allclose(lse[1], 1 + np.log(2))
        assert np.isnan(soft[2]).all() and np.isnan(lse[2]).all()
    if split:
        for op in ("softmax", "lse"):
            mass = results[-1]["work_" + op + "_mass"].reshape(3, -1, 2)
            np.testing.assert_equal(mass[0], 0)
            np.testing.assert_equal(mass[1, 0], [0, 2])
