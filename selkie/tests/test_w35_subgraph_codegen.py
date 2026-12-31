"""Open workload recipes and cross-target conformance tests for row subgraphs."""
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import pytest

from selkie.backends.rocm_hip.stage_open import _has_denied
from selkie.cli import _imports
from selkie.codegen import emit_program, schedule_program
from selkie.codegen.common import (
    CUDA_SM89, CUDA_SM90, CUDA_SM100A, CUDA_SM103A, HIP_WAVE32, HIP_WAVE64,
    MSL_4_1, PALLAS_TPU_V5E, PALLAS_TPU_V6E,
)
from selkie.lower.subgraph_ir import (
    CodecPackLayout, Elementwise, EpilogueHook, Load, NumericContract, QuantDequant,
    ReductionStage, RowOrBlockReduce, Store, SubgraphProgram, Tensor, decode_codec,
    encode_codec, eval_subgraph_fp64, make_numcheck_cases, pack_nvfp4_nibbles,
    pack_q4_g64_nibbles, unpack_nvfp4_nibbles, unpack_q4_g64_nibbles,
)
from selkie.numcheck.registry import CPUAdapter, NumcheckRegistry
from selkie.numcheck.types import AtomicPolicy, CaseSpec
from selkie.numeric import bf16_fence_np, swar_e4m3fn_unpack


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (ROOT / "lower/subgraph_ir.py", *sorted((ROOT / "codegen").glob("*.py")))
ROWS = (1, 4, 8, 32)
CODECS = ("i8", "mxfp8", "nvfp4", "q4_g64")


class Recipe:
    def __init__(self, name, **dims):
        self.name, self.dims, self.ops = name, dims, []

    def load(self, name, layout, dtype="f32", *, out=None, **view):
        self.ops.append(Load(out or name, Tensor(name, layout, dtype), **view))

    def store(self, name, axes, src, dtype="f32", **view):
        self.ops.append(Store(Tensor(name, axes, dtype), src, **view))

    def rms(self, src, prefix=""):
        self.ops.extend((
            RowOrBlockReduce(prefix + "ss", "sum_sq", src, "d"),
            Elementwise(prefix + "var", "affine", (prefix + "ss", 1 / self.dims["d"], 1e-6)),
            Elementwise(prefix + "inv", "rsqrt", (prefix + "var",)),
            Elementwise(prefix + "unit", "mul", (src, prefix + "inv")),
            EpilogueHook(prefix + "norm", "scale", (prefix + "unit", "gain")),
        ))

    def quant(self, src, axes, codec):
        scale_axes = "m" if codec == "i8" else axes[:-1] + "b"
        scale_dtype = "u8" if codec in ("mxfp8", "nvfp4") else "f32"
        factor = 0.25 if codec == "nvfp4" else 1.0
        self.ops.append(QuantDequant("code", src, codec, "scale", tensor_scale=factor))
        self.store("packed", axes, "code", codec)
        self.store("scales", scale_axes, "scale", scale_dtype)
        self.ops.append(QuantDequant("restored", "code", codec, "scale", True, tensor_scale=factor))
        self.store("decoded", axes, "restored")

    def program(self):
        outputs = tuple(n.tensor.name for n in self.ops if isinstance(n, Store))
        return SubgraphProgram(name=self.name, axes=tuple(self.dims), ops=tuple(self.ops),
                               outputs=outputs, dims=tuple(self.dims.items()))


def read_norm_quant(m, codec="i8"):
    g = Recipe("read_norm_quant", m=m, d=64, b=64 // (CodecPackLayout(codec).group_size or 64))
    g.load("x", "md")
    g.load("gain", "d")
    g.rms("x")
    g.quant("norm", "md", codec)
    return g.program()


def post_qkv(m):
    g = Recipe("post_qkv", m=m, h=3, d=16, f=144, p=8, c=m + 3)
    g.load("slots", "m", "i32")
    g.load("gain", "d")
    for angle in ("cosine", "sine"):
        g.load(angle, "cp", out=angle + "_row", axes="mp", gather_index="slots")
    for i, part in enumerate(("query", "key", "value")):
        g.load("joint", "mf", "bf16", out=part, axes="mhd", offset=48 * i, strides=(144, 16, 1))
        if part != "value":
            g.rms(part, part)
            g.ops.append(Elementwise(part + "rot", "rope",
                                     (part + "norm", "cosine_row", "sine_row"), width=16))
    g.store("query_out", "mhd", "queryrot", "bf16")
    g.store("key_cache", "chd", "keyrot", "bf16", index="slots")
    g.store("value_cache", "chd", "value", "bf16", index="slots")
    return g.program()


def router(m, e=128, k=8, corrected=False):
    g = Recipe("corrected" if corrected else "selected", m=m, d=64, e=e, k=k)
    g.load("x", "md")
    g.load("gain", "d")
    g.load("matrix", "ed", "bf16")
    g.rms("x")
    g.ops.append(RowOrBlockReduce("logits", "dot", "norm", "d", weight="matrix"))
    if corrected:
        g.load("bias", "e")
        g.ops.extend((Elementwise("raw", "sigmoid", ("logits",)),
                      Elementwise("score", "bias_add", ("raw", "bias"))))
    g.ops.append(RowOrBlockReduce("best", "topk", "score" if corrected else "logits",
                                  "e", k_axis="k", indices="indices", k=k))
    if corrected:
        g.ops.extend((
            Elementwise("chosen", "gather", ("raw", "indices")),
            RowOrBlockReduce("mass", "sum", "chosen", "k"),
            Elementwise("prob", "div", ("chosen", "mass")),
            EpilogueHook("weights", "scale", ("prob", 2.5)),
            RowOrBlockReduce("runs", "expert_runs", "indices", "k",
                             run_start="start", run_length="length"),
        ))
        g.store("rank", "mk", "runs", "i32")
        g.store("starts", "mk", "start", "i32")
        g.store("lengths", "mk", "length", "i32")
    else:
        g.ops.append(RowOrBlockReduce("weights", "softmax", "best", "k"))
    g.store("ids", "mk", "indices", "i32")
    g.store("probabilities", "mk", "weights")
    return g.program()


def p2_merge(m):
    g = Recipe("p2_merge", m=m, h=2, s=4, d=16, e=32)
    g.load("parts", "mhsd")
    g.load("logs", "mhs")
    g.load("projection", "ed")
    g.ops.extend((
        RowOrBlockReduce("logmass", "lse", "logs", "s"),
        Elementwise("shift", "sub", ("logs", "logmass")),
        Elementwise("mass", "exp", ("shift",)),
        Elementwise("weighted", "mul", ("parts", "mass")),
        RowOrBlockReduce("merged", "sum", "weighted", "s"),
        RowOrBlockReduce("projected", "dot", "merged", "d", weight="projection"),
        EpilogueHook("result", "scale", ("projected", 0.5)),
    ))
    g.quant("result", "mhe", "i8")
    return g.program()


def conv_res(m):
    g = Recipe("conv_res", m=m, t=5, d=67)
    g.load("samples", "mtd")
    g.load("filter", "td")
    g.load("residual", "md")
    g.load("gain", "d")
    g.ops.extend((
        Elementwise("taps", "mul", ("samples", "filter")),
        RowOrBlockReduce("conv", "sum", "taps", "t"),
        EpilogueHook("activated", "silu", ("conv",)),
        Elementwise("skip", "add", ("activated", "residual")),
    ))
    g.rms("skip")
    g.store("result", "md", "norm")
    return g.program()


def recipes(m, *, variants=False):
    yield read_norm_quant(m)
    yield post_qkv(m)
    yield router(m)
    yield p2_merge(m)
    yield conv_res(m)
    if variants:
        for codec in CODECS[1:]:
            yield read_norm_quant(m, codec)
        yield router(m, 128, 32)
        yield router(m, 256, 8)
        yield router(m, 256, 32)
        yield router(m, 128, corrected=True)
        yield router(m, 256, corrected=True)


def split_probes(m):
    """Exercise nonaligned partitions, stable normalization and overlapping cuts."""
    g = Recipe("partition", m=m, d=67)
    g.load("x", "md")
    # Fence the logits before comparing softmax. FP64 would otherwise retain
    # small differences below the FP32 spacing of eight at this magnitude.
    g.ops.append(Elementwise("shifted", "add", ("x", 1e8)))
    g.ops.append(Elementwise("large", "cast", ("shifted",), dtype="f32"))
    for op, merge in (("argmax", "max"), ("prefix_scan", "sum"), ("softmax", "lse"),
                      ("mean", "sum"), ("min", "min"), ("lse", "lse")):
        stage = ReductionStage("split_2pass", "d", 3, threads_per_group=128, merge_op=merge)
        src = "large" if op == "softmax" else "x"
        g.ops.append(RowOrBlockReduce(op, op, src, "d", reduction_stage=stage))
        axes = "md" if op in ("prefix_scan", "softmax") else "m"
        g.store("out_" + op, axes, op, "i32" if op == "argmax" else "f32")
    yield g.program()

    g = Recipe("flat_scale", m=m, h=4, d=1025)
    g.load("x", "mhd")
    g.quant("x", "mhd", "i8")
    yield g.program()

    p = router(m)
    spec = ReductionStage("split_2pass", "d", 3, threads_per_group=128)
    yield replace(p, ops=tuple(replace(n, reduction_stage=spec)
                              if getattr(n, "op", "") == "dot" else n for n in p.ops))


def arrays(program):
    rng = np.random.default_rng(152)
    d = dict(program.dims)
    data = {}
    for n in program.ops:
        if not isinstance(n, Load) or n.tensor.name in data:
            continue
        t = n.tensor
        x = rng.standard_normal(tuple(d[a] for a in t.axes)).astype(np.float32)
        if t.name == "slots":
            x = rng.permutation(d["c"])[:d["m"]].astype(np.int32)
        if t.name == "matrix":
            x *= 0.125
        data[t.name] = bf16_fence_np(x) if t.dtype == "bf16" else x
    return data


def compare(actual, expected):
    assert actual.keys() == expected.keys()
    for name, ref in expected.items():
        got = actual[name]
        assert got.shape == ref.shape, name
        if ref.dtype.kind in "ui":
            np.testing.assert_array_equal(got, ref, err_msg=name)
        else:
            assert np.isfinite(got).all()
            np.testing.assert_allclose(got, ref, rtol=2e-5, atol=3e-6, err_msg=name)


def test_no_hardcoded_workload_templates():
    forbidden = ("c1_", "c2_", "c3_", "c4_", "c5_", "read_norm_quant", "post_qkv",
                 "p2_merge", "conv_res", "frontier", "inkling",
                 "qwen", "dspark", "llama", "coda", "moe_router")
    for path in SOURCES:
        text = path.read_text().lower()
        assert not _has_denied(text), path
        assert not [word for word in forbidden if word in text], path
        assert not re.search(r"\bc[1-5]\b", text), path


def test_no_sdk_imports():
    for path in SOURCES:
        package = "selkie." + path.parent.name
        tree = ast.parse(path.read_text(), filename=str(path))
        for line, module in _imports(tree, package):
            root = module.split(".")[0]
            assert root not in {"torch", "jax", "jaxlib", "mlx", "cuda", "cupy", "triton", "Metal"}
            assert root in sys.stdlib_module_names | {"numpy", "selkie"}, (path, line, module)
            assert not module.startswith(("selkie.backends", "selkie.tests")), (path, line)
            if path.stem == "subgraph_ir":
                assert not module.startswith("selkie.codegen")
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = getattr(node.func, "id", getattr(node.func, "attr", ""))
                assert func not in ("__import__", "import_module"), (path, node.lineno)


def test_numeric_contract_rejects_unsafe_accumulators():
    for dtype in ("bf16", "f16", "fp16"):
        for key in ("acc_dtype", "compute_dtype", "reduce_dtype"):
            with pytest.raises(ValueError):
                NumericContract(**{key: dtype})
        for op in ("sum", "max", "lse", "softmax", "topk", "argmax", "exp", "sigmoid"):
            g = Recipe("numeric", m=1, d=32, k=4)
            g.load("x", "md")
            if op in ("exp", "sigmoid"):
                g.ops.append(Elementwise("y", op, ("x",)))
            elif op == "topk":
                g.ops.append(RowOrBlockReduce("y", op, "x", "d", "k", "ids"))
            else:
                g.ops.append(RowOrBlockReduce("y", op, "x", "d"))
            axes = "md" if op in ("exp", "sigmoid", "softmax") else "mk" if op == "topk" else "m"
            g.store("out", axes, "y", "i32" if op == "argmax" else "f32")
            g.program().validate()
            with pytest.raises(ValueError):
                g.ops[1] = replace(g.ops[1], acc_dtype=dtype)
                g.program().validate()

    p = conv_res(8)
    data = arrays(p)
    ref = eval_subgraph_fp64(p, data)
    compare(eval_subgraph_fp64(p, data, stress_dtype="f32"), ref)
    for dtype in ("bf16", "f16"):
        got = eval_subgraph_fp64(p, data, stress_dtype=dtype)
        assert np.max(np.abs(got["result"] - ref["result"])) > 1e-4

    g = Recipe("storage", m=1, d=3)
    g.load("x", "md")
    g.ops.extend((Elementwise("rounded", "cast", ("x",), dtype="bf16"),
                  Elementwise("diff", "sub", ("rounded", "x"))))
    g.store("error", "md", "diff")
    x = np.array([[1.005, 2.0007, 0.75]], dtype=np.float32)
    compare(eval_subgraph_fp64(g.program(), {"x": x}), {"error": bf16_fence_np(x) - x})


def test_codec_round_trip():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 128)).astype(np.float32)
    x[0] = 0
    codes = np.arange(16, dtype=np.uint8)
    for pack, unpack in ((pack_nvfp4_nibbles, unpack_nvfp4_nibbles),
                         (pack_q4_g64_nibbles, unpack_q4_g64_nibbles)):
        np.testing.assert_array_equal(pack(codes), codes[::2] + 16 * codes[1::2])
        np.testing.assert_array_equal(unpack(pack(codes)), codes)
        np.testing.assert_array_equal(unpack(pack(codes[:-1]), width=15), codes[:-1])
    for codec in CODECS:
        layout = CodecPackLayout(codec)
        bias = x.reshape(4, 2, 64).min(-1)
        options = {"bias": bias} if codec == "q4_g64" else {}
        if codec == "nvfp4":
            options["tensor_scale"] = 0.5
        q, s = encode_codec(x, codec, **options)
        y = decode_codec(q, s, codec, **options)
        assert q.shape == (4, 128 // layout.elements_per_byte)
        np.testing.assert_array_equal(encode_codec(y, codec, **options)[0], q)
        if codec == "i8":
            assert q.dtype == np.int8
            np.testing.assert_allclose(s, np.abs(x).max(-1) / 127)
            expected = q.astype(float) * s[:, None]
        elif codec == "mxfp8":
            assert s.dtype == q.dtype == np.uint8
            expected = swar_e4m3fn_unpack(q) * np.exp2(s.astype(float) - 127).repeat(32, -1)
        else:
            assert q.dtype == np.uint8 and q.nbytes == x.size // 2
            nibbles = np.stack((q & 15, q >> 4), axis=-1).reshape(x.shape)
            if codec == "nvfp4":
                levels = np.array([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
                signed = levels[nibbles & 7] * np.where(nibbles & 8, -1., 1.)
                expected = signed * swar_e4m3fn_unpack(s).repeat(16, -1) * 0.5
            else:
                expected = nibbles.astype(float) * s.repeat(64, -1) + bias.repeat(64, -1)
        np.testing.assert_array_equal(y, expected)
    tiny = np.arange(0, 16, 0.125)[:, None] / 512 * np.linspace(-1, 1, 16)
    q, s = encode_codec(tiny, "nvfp4")
    codes2, scales2 = encode_codec(decode_codec(q, s, "nvfp4"), "nvfp4")
    np.testing.assert_array_equal(codes2, q)
    np.testing.assert_array_equal(scales2, s)


def check_runs(ids, output):
    order = np.argsort(ids.ravel(), kind="stable")
    counts = np.bincount(ids.ravel())
    rows = len(ids)
    np.testing.assert_array_equal(output["rank"][:rows].ravel()[order], np.arange(ids.size))
    np.testing.assert_array_equal(output["starts"][:rows], (np.cumsum(counts) - counts)[ids])
    np.testing.assert_array_equal(output["lengths"][:rows], counts[ids])


def check_recipe(p, data, out):
    """Independent formulas catch common-mode mistakes in the two lowerings."""
    d = dict(p.dims)
    x = {name: v.astype(float) for name, v in data.items()}

    def rms(a):
        return a * x["gain"] / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + 1e-6)

    if p.name in ("corrected", "selected"):
        corrected = p.name == "corrected"
        logits = rms(x["x"]) @ x["matrix"].T
        raw = 1 / (1 + np.exp(-logits)) if corrected else logits
        scores = raw + x["bias"] if corrected else raw
        ids = np.argsort(-scores, axis=-1, kind="stable")[:, :d["k"]]
        np.testing.assert_array_equal(out["ids"], ids)
        selected = np.take_along_axis(raw, ids, axis=-1)
        if corrected:
            check_runs(ids, out)
        else:
            selected = np.exp(selected - selected.max(-1, keepdims=True))
        probs = selected / selected.sum(-1, keepdims=True) * (2.5 if corrected else 1.)
        np.testing.assert_allclose(out["probabilities"], probs, rtol=1e-6)
    elif p.name == "post_qkv":
        slots = data["slots"]
        q, k, v = x["joint"].reshape(d["m"], 3, 3, 16).transpose(1, 0, 2, 3)
        angle = x["cosine"][slots] + 1j * x["sine"][slots]
        for a, got in ((q, out["query_out"]), (k, out["key_cache"][slots])):
            pair = rms(a).view(np.complex128) * angle[:, None, :]
            np.testing.assert_allclose(got, bf16_fence_np(pair.view(float)), atol=1e-6)
        np.testing.assert_allclose(out["value_cache"][slots], v)
    elif p.name == "conv_res":
        conv = np.einsum("mtd,td->md", x["samples"], x["filter"])
        compare(out, {"result": rms(conv / (1 + np.exp(-conv)) + x["residual"])})
    else:
        if p.name == "p2_merge":
            mass = np.exp(x["logs"])
            weights = mass / mass.sum(-1, keepdims=True)
            value = np.einsum("mhs,mhsd,ed->mhe", weights, x["parts"], x["projection"]) * .5
        else:
            value = rms(x["x"])
        op = next(n for n in p.ops if isinstance(n, QuantDequant))
        kw = dict(tensor_scale=op.tensor_scale)
        q, s = encode_codec(value, op.codec, **kw)
        compare(out, {"packed": q, "scales": s, "decoded": decode_codec(q, s, op.codec, **kw)})


def test_fp64_reference_all_clusters():
    for m in ROWS:
        for p in recipes(m, variants=True):
            data = arrays(p)
            full = eval_subgraph_fp64(p, data)
            check_recipe(p, data, full)
            active = m // 2
            partial = eval_subgraph_fp64(p, data, active_m=active)
            for key, output in partial.items():
                written = data["slots"][:active] if key.endswith("_cache") else np.arange(active)
                unused = np.setdiff1d(np.arange(len(output)), written)
                assert not np.any(output[unused])
                if key == "rank":
                    check_runs(full["ids"][:active], partial)
                elif key not in ("starts", "lengths"):
                    np.testing.assert_allclose(output[written], full[key][written])
    p = router(4, 256, 32)
    data = arrays(p)
    data["matrix"].fill(0)
    check_recipe(p, data, eval_subgraph_fp64(p, data))
    p = post_qkv(4)
    data = arrays(p)
    data["slots"].fill(0)
    with pytest.raises(ValueError):
        eval_subgraph_fp64(p, data)
    with pytest.raises(ValueError):
        replace(p, ops=p.ops[::-1]).validate()
    with pytest.raises(ValueError):
        replace(p, ops=(p.ops[0], *p.ops)).validate()


def test_split_2pass_and_tg_budget_guards():
    for e in (128, 256):
        p = router(4, e)
        for target in (MSL_4_1, CUDA_SM90, HIP_WAVE32, HIP_WAVE64, PALLAS_TPU_V6E):
            kernel = emit_program(p, target)
            first, second = kernel.stages[:2]
            assert (first.kind, second.kind) == ("split_partials", "split_merge")
            for index, stage in enumerate((first, second)):
                assert stage.barrier_guarded
                r = stage.reduction_stage
                assert r.mode == "split_2pass" and r.split_axis == "e" and r.split_factor > 1
                assert r.stage_index == index and r.partial_dtype == "f32"
    g = Recipe("long_dot", m=4, d=4099)
    g.load("x", "md")
    g.load("w", "d")
    g.ops.append(RowOrBlockReduce("dot", "dot", "x", "d", weight="w"))
    g.store("total", "m", "dot")
    long_dot = g.program()
    for target in (MSL_4_1, CUDA_SM90, HIP_WAVE64, PALLAS_TPU_V5E):
        plan = schedule_program(long_dot, target)
        first, second = plan.stages
        assert first.grid_dims[1] == first.reduction_stage.split_factor > 1
        assert second.reduction_stage.stage_index == 1
        assert first.reduction_stage.split_axis == "d" and first.vector_width == 4
        assert len(plan.dependency_levels) == len(long_dot.ops) and plan.live_ranges["dot"] == (2, 3)
        assert plan.workspace["dot"] == ("f32", 4 * first.grid_dims[1])
        assert emit_program(long_dot, target).source

    p = post_qkv(4)
    stages = schedule_program(p, MSL_4_1).stages
    with pytest.raises(ValueError):
        replace(p, stages=(replace(stages[0], barrier_guarded=False), *stages[1:])).validate()

    # Deliberately force an excessively large intermediate. No tensor is allocated.
    g = Recipe("budget", m=1, s=2, d=8192)
    g.load("x", "msd")
    g.ops.append(RowOrBlockReduce("y", "sum", "x", "s"))
    g.store("out", "md", "y")
    assert MSL_4_1.max_tg_mem_bytes == 16384
    with pytest.raises(ValueError):
        emit_program(g.program(), MSL_4_1)
    assert emit_program(g.program(), replace(MSL_4_1, max_tg_mem_bytes=32768)).shared_mem_bytes == 32768
    with pytest.raises(ValueError):
        replace(MSL_4_1, max_tg_mem_bytes=32769)
    for target, limit in ((PALLAS_TPU_V5E, 16), (PALLAS_TPU_V6E, 48)):
        assert target.vmem_limit_bytes == limit << 20
        g.dims["d"] = 1 << 22
        with pytest.raises(ValueError):
            emit_program(g.program(), target)


def test_emission_speed_under_5ms():
    targets = (MSL_4_1, CUDA_SM90, HIP_WAVE64, PALLAS_TPU_V6E)
    times = {}
    print("\nrecipe               Metal    CUDA     HIP  Pallas  (median ms)")
    for p in recipes(8):
        row = []
        for target in targets:
            samples = []
            for _ in range(11):
                start = perf_counter_ns()
                emitted = emit_program(p, target)
                samples.append((perf_counter_ns() - start) * 1e-6)
                assert emitted.source
            row.append(median(samples))
            times[p.name, target.name] = row[-1]
        print(f"{p.name:20}" + "".join(f"{x:8.3f}" for x in row))
    assert len(times) == 20
    assert max(times.values()) < 5., times


def test_cache_key_determinism():
    p = router(4)
    key = emit_program(p, CUDA_SM90).cache_key
    assert re.fullmatch("[a-f0-9]{64}", key)
    annotated = replace(p, metadata=(("comment", "hello"), ("path", "/tmp/foo")))
    assert p.canonical_digest() == annotated.canonical_digest()
    assert key == emit_program(annotated, CUDA_SM90).cache_key
    assert key != emit_program(p, CUDA_SM89).cache_key
    # Unsafe accumulators are rejected before obtaining a cache key.
    with pytest.raises(ValueError):
        emit_program(replace(p, numeric_contract=NumericContract(acc_dtype="bf16")), CUDA_SM90)
    strict = replace(p, numeric_contract=NumericContract(ulp_limit=0))
    assert key != emit_program(strict, CUDA_SM90).cache_key
    assert len({emit_program(read_norm_quant(4, c), CUDA_SM90).cache_key for c in CODECS}) == 4
    keys = set()
    for factor in (2, 4):
        stage = ReductionStage("split_2pass", "e", factor, merge_op="topk_merge")
        ops = tuple(replace(n, reduction_stage=stage) if getattr(n, "op", "") == "topk" else n
                    for n in p.ops)
        keys.add(emit_program(replace(p, ops=ops), CUDA_SM90).cache_key)
    assert len(keys) == 2


MOCK_HEADER = r"""
#pragma once
#include <stdint.h>
#include <math.h>
#include <string.h>
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
using __half = float;
struct __nv_bfloat16 {
    uint16_t bits;
    __nv_bfloat16() = default;
    __nv_bfloat16(float x) {
        uint32_t u;
        memcpy(&u, &x, 4);
        bits = (u + 32767 + ((u >> 16) & 1)) >> 16;
    }
    operator float() const {
        uint32_t u = uint32_t(bits) << 16;
        float x;
        memcpy(&x, &u, 4);
        return x;
    }
};
using hip_bfloat16 = float;
struct dim3 { unsigned x, y, z; };
extern dim3 blockIdx, blockDim;
extern thread_local dim3 threadIdx;
struct alignas(16) float4 { float x, y, z, w; };
float4 make_float4(float, float, float, float);
void __syncthreads();
template<typename T> T __shfl_xor_sync(unsigned, T, int, int=32);
template<typename T> T __shfl_xor(T, int, int);
uint64_t __ballot(int);
"""


HOST_SIM = r"""
#include "mock.h"
#include <pthread.h>
#include <stdio.h>
#include <thread>
#include <vector>

dim3 blockIdx, blockDim;
thread_local dim3 threadIdx;
pthread_barrier_t waves[4], block;
void __syncthreads() { pthread_barrier_wait(&block); }
float4 make_float4(float x, float y, float z, float w) { return {x,y,z,w}; }

template<typename T> T __shfl_xor_sync(unsigned, T x, int delta, int width) {
    // Alternate buffers so the next shuffle can publish while slow lanes
    // finish reading. Its barrier completes before this buffer is reused.
    static T lanes[2][128];
    static thread_local unsigned phase = 0;
    auto& current = lanes[phase];
    phase ^= 1;
    unsigned tid = threadIdx.x;
    current[tid] = x;
    pthread_barrier_wait(&waves[tid / width]);
    return current[tid ^ delta];
}

template<typename F> void launch(unsigned rows, unsigned groups, unsigned threads, F kernel) {
    pthread_barrier_init(&block, nullptr, threads);
    for (unsigned i=0; i<threads/32; i++) pthread_barrier_init(&waves[i], nullptr, 32);
    blockDim = {threads,1,1};
    for (unsigned row=0; row<rows; row++) for (unsigned part=0; part<groups; part++) {
        blockIdx = {row,part,0};
        std::vector<std::thread> pool;
        for (unsigned tid=0; tid<threads; tid++) {
            pool.emplace_back([=]{ threadIdx = {tid,0,0}; kernel(); });
        }
        for (auto& worker : pool) worker.join();
    }
    pthread_barrier_destroy(&block);
    for (unsigned i=0; i<threads/32; i++) pthread_barrier_destroy(&waves[i]);
}
"""


def simulate_cuda(tmp_path):
    """Exercise the emitted kernels, stage bindings, actual rendezvous and masked stores."""
    types = {"f32": "float", "bf16": "__nv_bfloat16", "i32": "int", "i8": "int8_t"}
    code, main, stream, outputs = [HOST_SIM], ["int main() {"], bytearray(), []
    for i, p in enumerate((*recipes(2, variants=True), *split_probes(2))):
        active = 2 if p.name == "corrected" else 1
        p = replace(p, name=f"recipe_{i}")
        kernel = emit_program(p, CUDA_SM90)
        code.append(f"namespace group_{i} {{\n{kernel.source}\n}}")
        data = arrays(p)
        if any(isinstance(n, QuantDequant) and n.codec == "q4_g64" for n in p.ops):
            # A negative outlier must not set the scale of an unsigned positive range.
            data["x"][0, 2] = -25
        ref = eval_subgraph_fp64(p, data, active_m=active)
        main.append("{")
        plan = schedule_program(p, CUDA_SM90)
        for t in plan.bindings:
            a = data[t.name] if t.name in data else ref[t.name]
            main.append(f"alignas(16) {types.get(t.dtype, 'uint8_t')} b_{t.name}[{a.size}] = {{}};")
            if t.name in data:
                if t.dtype == "bf16":
                    a = (a.view(np.uint32) >> 16).astype(np.uint16)
                stream.extend(a.tobytes())
                main.append(f"if (fread(b_{t.name}, sizeof(b_{t.name}), 1, stdin) != 1) return 1;")
        for name, (dtype, size) in kernel.metadata["workspace"].items():
            main.append(f"{types[dtype]} work_{name}[{size}] = {{}};")
        for stage, entry, bindings in zip(kernel.stages, kernel.entry_points, kernel.metadata["bindings"]):
            args = ", ".join((*bindings[:-1], f"{active}u"))
            m, groups, _ = stage.grid_dims
            assert stage.block_dims[0] <= 128 and bindings[-1] == "active_M"
            main.append(f"launch({m},{groups},{stage.block_dims[0]},[&]{{ group_{i}::{entry}({args}); }});")
        for t in plan.bindings:
            if t.name in ref:
                main.append(f"fwrite(b_{t.name}, sizeof(b_{t.name}), 1, stdout);")
                outputs.append((t.name, t.dtype, ref[t.name]))
        main.append("}")
    exe = tmp_path / "simulate"
    subprocess.run(["g++", "-std=c++17", "-O1", "-pthread", "-I", str(tmp_path), "-x", "c++",
                    "-", "-o", str(exe)], input="\n".join((*code, *main, "}")), text=True, check=True)
    result = subprocess.run([exe], input=stream, stdout=subprocess.PIPE, check=True, timeout=60)
    pos = 0
    for key, dtype, expected in outputs:
        storage = np.uint16 if dtype == "bf16" else expected.dtype
        got = np.frombuffer(result.stdout, storage, count=expected.size, offset=pos)
        pos += got.nbytes
        if dtype == "bf16":
            got = (got.astype(np.uint32) << 16).view(np.float32)
        compare({key: got.reshape(expected.shape)}, {key: expected})
    assert pos == len(result.stdout)


def test_gxx_syntax_zero_warnings(tmp_path):
    (tmp_path / "mock.h").write_text(MOCK_HEADER)
    for include in ("cuda_fp16.h", "cuda_bf16.h", "cuda_runtime.h", "hip/hip_runtime.h",
                    "hip/hip_bfloat16.h", "hip/hip_fp16.h"):
        header = tmp_path / include
        header.parent.mkdir(exist_ok=True)
        header.write_text('#include "mock.h"\n')
    command = ["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path)]
    # Keep each kernel in its own translation unit. Precompile the first
    # include so g++ needn't parse the mock SDK and math headers 78 times.
    for include in ("cuda_runtime.h", "hip/hip_runtime.h"):
        header = tmp_path / include
        result = subprocess.run([*command, "-x", "c++-header", header, "-o", str(header) + ".gch"],
                                capture_output=True, text=True)
        assert result.returncode == 0 and not result.stderr, result.stderr[:5000]
    batches = []
    for target in (CUDA_SM89, CUDA_SM90, CUDA_SM100A, CUDA_SM103A, HIP_WAVE32, HIP_WAVE64):
        files = []
        for i, p in enumerate(recipes(4, variants=True)):
            kernel = emit_program(p, target)
            src = kernel.source
            assert kernel.shared_mem_bytes <= target.max_tg_mem_bytes
            assert 'extern "C" __global__' in src and "__launch_bounds__" in src
            assert "unsigned active_M" in src and "float4" in src
            if p.name in ("corrected", "selected"):
                assert len(kernel.entry_points) >= 2
                if target.backend == "hip":
                    assert "__shfl_xor(" in src and "__ballot(" in src
                    assert f"uint{target.wave_size}_t" in src
                    assert "lds_padded_stride(" in src
                    steps = [int(i) for i in re.findall(r"__shfl_xor\(v, (\d+),", src)]
                    expected = [16, 8, 4, 2, 1] if target.wave_size == 32 else [32, 16, 8, 4, 2, 1]
                    assert steps[:len(expected)] == expected
                else:
                    assert "__shfl_xor_sync(0xffffffffu" in src
            path = tmp_path / f"{target.name}_{i}.cpp"
            path.write_text(src)
            files.append(str(path))
        batches.append(files)

    def check_target(files):
        result = subprocess.run([*command, "-fsyntax-only", *files], capture_output=True, text=True)
        assert result.returncode == 0 and not result.stderr, result.stderr[:5000]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check_target, batches))
    if sys.platform.startswith("linux"):  # pthread_barrier_t is unavailable on macOS.
        simulate_cuda(tmp_path)


def test_msl_structural_checks():
    for p in recipes(8, variants=True):
        kernel = emit_program(p, MSL_4_1)
        src = kernel.source
        assert kernel.shared_mem_bytes <= 16384
        for token in ("#include <metal_stdlib>", "using namespace metal;", "MTLLanguageVersion4_1",
                      "MTLMathModeSafe", "float4", "threadgroup_barrier(mem_flags::mem_threadgroup)"):
            assert token in src
        assert src.count("{") == src.count("}") and src.count("(") == src.count(")")
        assert all(stage.barrier_guarded for stage in kernel.stages)
        assert "active_M" in src and not re.search(r"if\s*\(\s*(row|m)\s*<\s*active_M", src)
        if p.name in ("selected", "corrected"):
            assert "simd_shuffle_xor" in src
            assert "stage_0" in src and "stage_1" in src


class MockPallas:
    """Apply real index maps to padded arrays, preserving disjoint output writes."""

    @dataclass
    class BlockSpec:
        block_shape: tuple
        index_map: object

        def view(self, buf, i):
            origin = self.index_map(i)
            assert len(origin) == len(self.block_shape) == buf.ndim
            idx = tuple(slice(k * n, (k + 1) * n) for k, n in zip(origin, self.block_shape))
            block = buf[idx]
            assert block.shape == self.block_shape
            return block

    @staticmethod
    def pallas_call(kernel, *, grid, in_specs, out_specs, out_shape):
        def call(*inputs):
            assert len(inputs) == len(in_specs) and len(out_shape) == len(out_specs)
            outputs = tuple(np.empty(x.shape, x.dtype) for x in out_shape)
            for i in range(grid[0]):
                blocks = (s.view(a, i) for s, a in zip((*in_specs, *out_specs), (*inputs, *outputs)))
                kernel(*blocks)
            return outputs

        return call


def test_pallas_syntax_and_mock_execution():
    for target in (PALLAS_TPU_V5E, PALLAS_TPU_V6E):
        for m in ROWS:
            for p in (*recipes(m, variants=True), *split_probes(m)):
                kernel = emit_program(p, target)
                assert kernel.vmem_bytes <= target.vmem_limit_bytes
                info = kernel.metadata
                assert info["padded_m"] == m + info["pad_m"] and info["padded_m"] % 8 == 0
                assert info["padded_k"] % 128 == 0 and 0 <= info["pad_k"] < 128
                assert info["num_tiles"] == info["padded_m"] * info["padded_k"] // 1024
                assert info["unpad_bounds"] and "pl.BlockSpec" in kernel.source
                for key, (rows, cols) in info["block_shapes"].items():
                    assert rows % 8 == 0 and cols % 128 == 0
                    assert 0 <= cols - info["unpad_bounds"][key][1] < 128
                namespace = {}
                tree = ast.parse(kernel.source)
                exec(compile(tree, f"<{p.name}>", "exec"), namespace)
                run = namespace[kernel.entry_points[0]]
                data = arrays(p)
                for active in (m, m // 2):
                    ref = eval_subgraph_fp64(p, data, active_m=active)
                    compare(run(data, active_m=active, pl=MockPallas, jnp=np), ref)


def test_numcheck_auto_cases():
    registry = NumcheckRegistry()
    adapter = CPUAdapter()
    for p in (*recipes(4), router(4, corrected=True)):
        specs = make_numcheck_cases(p, seed=19)
        assert specs
        for spec in specs:
            assert isinstance(spec, CaseSpec) and spec.atomic_policy is AtomicPolicy.DETERMINISTIC
            assert spec.check_kinds and spec.family == "subgraph_codegen"
            assert dict(spec.default_shape) == dict(p.dims)
            meta = dict(spec.metadata)
            assert meta["digest"] == p.canonical_digest() and "numeric_contract" in meta and "codecs" in meta
            hash((spec.check_kinds, spec.default_shape, spec.metadata, spec.output_policies))
            registry = registry.register_case(spec)
            assert registry.get_case(spec.name) is spec
            shape = dict(spec.default_shape)
            x, _ = spec.make_inputs(7, shape, ())
            again, _ = spec.make_inputs(7, shape, ())
            compare(x, again)
            ref = spec.make_reference()(x)
            compare(ref, eval_subgraph_fp64(p, x))
            run = adapter.run_case(spec, shape=shape, arch=None, cold=True)
            compare(run(x), ref)
