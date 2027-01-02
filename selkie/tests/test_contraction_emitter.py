"""Structural, ABI and CPU execution checks for emitted contractions."""
import ast
import ctypes
from dataclasses import replace
from importlib import import_module
from itertools import product
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.codegen.contraction_emitter import emit_contraction, emit_pallas_contraction, make_bindings
from selkie.lower.contraction_ir import (
    CodecKind, CodecPackLayout, ContractionFamily, ContractionSchedule, ContractionSpec,
    EpilogueKind, EpilogueSpec, FP8Format, bitwise_equal_f32, cast_output, decode_weights,
    ordered_f32_ulp_diff, reference_contract,
)


ROOT = Path(__file__).resolve().parents[1]
BACKENDS = dict(cuda="cuda_cute", hip="rocm_hip", metal="metal4", pallas="tpu_pallas")
DISPATCH_BACKENDS = dict(cuda="cuda_cute")
SCHEDULE = ContractionSchedule("REG_VEC", 8, 32, 128, 1, 1)
SIZES = (1, 2, 4, 8)
F = np.float32
BF = CodecPackLayout("bf16")
AWQ = CodecPackLayout("awq_u4", pack_bits=32, order="awq_interleaved", group_size=13)
MX = CodecPackLayout("fp8", scale_dtype="e8m0")
UZ = CodecPackLayout("fp8", fp8_format=FP8Format.E4M3FNUZ)
NV = CodecPackLayout("nvfp4", pack_bits=32, fp8_format=FP8Format.E4M3FNUZ)


def _spec(layout=BF, kind="none", m=7, n=64, k=2304, lhs="f32", out="f32", up=None):
    argmax = kind == "argmax_partial"
    return ContractionSpec(m, n, k, layout, lhs_dtype=lhs,
                           rhs_up_layout=(up or layout) if kind == "dual_swiglu" else None,
                           out_aux_dtype="i32" if argmax else None,
                           epilogue=EpilogueSpec(kind, out, "stage1" if argmax else "final"))


@pytest.mark.parametrize("target,codec,kind", list(product(BACKENDS, CodecKind, EpilogueKind)))
def test_grid(target, codec, kind):
    spec = _spec(CodecPackLayout(codec), kind, n=65)
    for bm, split in product(SIZES, repeat=2):
        schedule = replace(SCHEDULE, bm=bm, split_k=split)
        program = emit_contraction(spec, schedule, target)
        src = program.source
        forbidden = ("".join(("TO", "DO")), "".join(("FIX", "ME")), "{{", "}}",
                     "".join(("Not", "Implemented")))
        assert src and not any(t in src for t in forbidden)
        assert program.numerics_id == spec.digest()
        assert program.schedule_id and program.epilogue_stage == spec.epilogue.stage
        assert program.workspace_bytes == (0 if split == 1 else
                                            split * 7 * 65 * (8 if spec.rhs_up_layout else 4))
        assert len(program.launches) == 1 + (split > 1)
        for i, launch in enumerate(program.launches):
            assert launch.stage == ("merge" if i else "main")
            assert launch.bindings == make_bindings(spec, schedule, stage=launch.stage)
            assert launch.symbol in src and launch.shared_bytes == 0
            if split > 1:
                assert ("partial_up" in launch.bindings) == bool(spec.rhs_up_layout)
                assert ("out" in launch.bindings) == bool(i)
            if target == "pallas":
                assert launch.grid == (1, 1, 1 if i else split)
                assert launch.block == (8, 128, 128)
                continue
            wave = 64 if target == "hip" else 32
            arg = kind == "argmax_partial" and (i or split == 1)
            assert launch.grid == (2 if arg and wave == 64 else 3, (7 + bm - 1)//bm,
                                   1 if i else split)
            assert launch.block == (wave, 1, 1)
            if target != "metal":
                sig = src.split('extern "C" __global__ void ' + launch.symbol + "(")[1].split(")")[0]
                assert tuple(re.findall(r"\*(\w+)", sig)) == launch.bindings
                assert sig.endswith("int M, int N, int K")
        if target == "pallas":
            assert not program.strict_ulp
            assert "(max(8, BM), 128, BK)" in src and "pl.pallas_call(" in src
            compile(src, "<pallas>", "exec")
            continue
        assert program.strict_ulp
        assert all(s not in src for s in ("__shared__", "__syncthreads", "threadgroup ",
                                          "threadgroup_barrier", "<metal_tensor>"))
        assert "shfl_xor8(v, 4)" in src and f"st[BM][{7 - (split.bit_length() - 1)}]" in src
        assert "float4 v = *reinterpret_cast<" in src and "k0 + 3 < K" in src
        if codec == CodecKind.Q4_G64:
            main = src.split("void contraction_main(")[1]
            assert main.index("row_w =") < main.index("row_g =") < main.index("for (int i =")
            assert main.index("scale = scales[g]") < main.index("unsigned word =") < main.index("for (int j =")
        if kind == "argmax_partial":
            assert "XOR32(val, d)" in src and "XOR32(idx, d)" in src
        if target == "cuda":
            assert all(s in src for s in ("__fmul_rn", "__fadd_rn", "lop3.b32",
                                          "__shfl_xor_sync(0xffffffffu, v, d, 8)"))
            assert {"--fmad=false", "--ftz=false", "--prec-div=true",
                    "--prec-sqrt=true", "-arch=sm_89"} <= set(program.compile_flags)
            if kind == "argmax_partial":
                assert "__shfl_xor_sync(0xffffffffu, v, d, 32)" in src
        elif target == "hip":
            assert program.vgpr_hint == 60
            assert all(s in src for s in ("#pragma STDC FP_CONTRACT OFF", "__builtin_amdgcn_ubfe",
                                          "__shfl_xor(v, d, 8)"))
            assert "fnuz" not in src
            if codec in (CodecKind.NVFP4, CodecKind.FP8):
                assert "e4m3fn(" in src
            assert {"-ffp-contract=off", "-fdenormal-fp-math=ieee",
                    "--offload-arch=gfx942", "--genco"} <= set(program.compile_flags)
        else:
            assert all(s in src for s in ("#if __METAL_VERSION__ < 400", "ushort4",
                                          "simd_shuffle_xor", "precise::exp"))
            assert "MTLMathModeSafe" in program.compile_flags


def test_variants_and_validation():
    spec = _spec(UZ, "dual_swiglu", up=NV, k=33)
    schedule = replace(SCHEDULE, split_k=8, bn=2)
    for arch in ("sm_89", "sm_90", "sm_100a", "sm_103a"):
        program = emit_contraction(spec, schedule, arch=arch)
        assert program.launches[0].grid == (32, 1, 2)
        assert program.launches[0].block == (32, 1, 1)
        assert program.workspace_bytes == 2 * 7 * 64 * 8
        assert f"-arch={arch}" in program.compile_flags
    for arch in ("gfx942", "gfx1100", "gfx1200"):
        program = emit_contraction(spec, schedule, "hip", arch=arch)
        assert "e4m3fnuz" in program.source
        assert program.launches[0].block[0] == (64 if arch == "gfx942" else 32)
    assert "#if __METAL_VERSION__ < 410" in emit_contraction(
        spec, schedule, "metal", arch="metal41").source
    assert emit_pallas_contraction(spec, schedule) == emit_contraction(spec, schedule, "pallas")
    with pytest.raises(ValueError, match="target"):
        emit_contraction(spec, schedule, "unknown")
    with pytest.raises(ValueError, match="stage"):
        make_bindings(spec, schedule, stage="unknown")
    with pytest.raises(ValueError, match="bn"):
        emit_contraction(_spec(kind="argmax_partial"), schedule)
    with pytest.raises(ValueError, match="stage1"):
        emit_contraction(replace(_spec(kind="argmax_partial"), epilogue=EpilogueSpec("argmax_partial")),
                         replace(SCHEDULE, split_k=2))


@pytest.mark.parametrize("target,backend", DISPATCH_BACKENDS.items())
def test_dispatch(target, backend):
    dispatch = import_module(f"selkie.backends.{backend}.contraction_dispatch").dispatch_contraction
    result = dispatch(_spec(), SCHEDULE)
    assert result.mode == "reg_vec" and result.program == emit_contraction(_spec(), SCHEDULE, target)
    assert result.delegate_ref is None
    oversized = replace(SCHEDULE, bm=16)
    with pytest.raises(ValueError, match="REG_VEC.*bm <= 8"):
        emit_contraction(_spec(), oversized, target)
    with pytest.raises(ValueError, match="REG_VEC.*bm <= 8"):
        dispatch(_spec(), oversized)
    for schedule in (replace(oversized, family=ContractionFamily.MMA_MFMA),
                     replace(SCHEDULE, family=ContractionFamily.MMA_MFMA),
                     replace(SCHEDULE, family=ContractionFamily.NAX_TCGEN05)):
        with pytest.raises(ValueError, match="matrix-core"):
            emit_contraction(_spec(), schedule, target)
        with pytest.raises(ValueError, match="bn"):
            dispatch(_spec(kind="argmax_partial"), replace(schedule, bn=16))
        if schedule.family == ContractionFamily.NAX_TCGEN05 and target != "metal":
            with pytest.raises(ValueError, match="ineligible_family"):
                dispatch(_spec(), schedule)
            continue
        for layout in [CodecPackLayout(c) for c in CodecKind] + [MX]:
            supported = {
                "cuda": (BF, CodecPackLayout("fp16"), CodecPackLayout("fp8"), CodecPackLayout("q4_g64")),
                "hip": (BF, CodecPackLayout("q4_g64")),
                "metal": tuple(CodecPackLayout(c) for c in CodecKind if c != CodecKind.AWQ_U4) + (MX,),
                "pallas": (BF, CodecPackLayout("q4_g64"), CodecPackLayout("nvfp4")),
            }
            if layout not in supported[target]:
                with pytest.raises(ValueError, match="native|awq"):
                    dispatch(_spec(layout), schedule)
                continue
            result = dispatch(_spec(layout), schedule)
            assert result.mode == "matrix_core_delegate" and result.program is None
            assert result.backend == backend
            assert result.delegate_ref.startswith(f"selkie.backends.{backend}.")
            module, _, symbol = result.delegate_ref.rpartition(".")
            assert getattr(import_module(module), symbol).__name__ == result.target_symbol


def test_import_boundaries():
    paths = [ROOT / "codegen/contraction_emitter.py", Path(__file__)]
    paths.extend(ROOT / "backends" / b / "contraction_dispatch.py" for b in DISPATCH_BACKENDS.values())
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [node.module] if isinstance(node, ast.ImportFrom) else [n.name for n in node.names]
                assert all(name.split(".")[0] != "torch" for name in names)


def _encode(a, dtype):
    if dtype == "f32":
        return a
    if dtype == "bf16":
        return (cast_output(a, dtype).view(np.uint32) >> 16).astype(np.uint16)
    return a.astype(np.float16).view(np.uint16)


def _weights(rng, layout, n, k):
    size = (n, k)
    group = (n, (k + layout.group_size - 1)//layout.group_size)
    codec = layout.codec
    buffers = {}
    if codec in ("fp16", "bf16"):
        w = _encode(rng.standard_normal(size, dtype=F) / F(8), codec)
    elif codec == "fp8":
        w = rng.integers(0, 65, size, np.uint8)
        w |= rng.integers(0, 2, size, np.uint8) << 7
        if layout.fp8_format == FP8Format.E4M3FNUZ:
            w[w == 128] = 0
        if layout.scale_dtype == "e8m0":
            scales = rng.integers(123, 128, group, np.uint8)
            scales[0] = 0
            buffers["scales"] = scales
        else:
            buffers["scales"] = rng.random(group, dtype=F)
    else:
        count = layout.pack_bits//4
        w = rng.integers(0, 1 << layout.pack_bits, (n, (k + count - 1)//count),
                         np.uint32 if count == 8 else np.uint8)
        if codec == "nvfp4":
            buffers["scales"] = rng.integers(0, 48, group, np.uint8)
            buffers["tensor_scale"] = np.array(.77, dtype=F)
        else:
            buffers["scales"] = rng.random(group, dtype=F) / F(32)
            buffers["zeros"] = (rng.integers(0, 16, group, np.uint8) if codec == "awq_u4"
                                else rng.standard_normal(group, dtype=F) / F(8))
    return dict(w=w, **buffers), decode_weights(layout, w, k=k, **buffers)


def _inputs(spec, schedule, edge=None):
    rng = np.random.default_rng(42)
    m, n, k = spec.m, spec.n, spec.k
    a = rng.standard_normal((m, k), dtype=F) / F(8)
    buffers, w = _weights(rng, spec.rhs_layout, n, k)
    if edge == "signed":
        a.fill(-0.)
        buffers["w"].fill(0x3f80)
        w.fill(1)
    elif edge == "extreme":
        a.fill(1)
        w.fill(0)
        w[:, 0] = [-1000, 1000, -1000, 1000]
        buffers["w"] = _encode(w, "bf16")
    elif edge == "fence":
        a.fill(0)
        a[:, 0] = np.array([0x3f808000, 0x3f818000, 0xffc12345], np.uint32).view(F)
        buffers["w"].fill(0x3f80)
        w.fill(1)
    elif edge == "unscaled":
        buffers["scales"] = None
        w = decode_weights(spec.rhs_layout, buffers["w"])
    buffers["x"] = _encode(a, spec.lhs_dtype)
    extra = {}
    if spec.rhs_up_layout:
        up, extra["w_up"] = _weights(rng, spec.rhs_up_layout, n, k)
        buffers.update({key + "_up": value for key, value in up.items()})
    if spec.epilogue.kind == "bias":
        extra["bias"] = rng.standard_normal(n, dtype=F)
    if spec.epilogue.kind == "residual":
        extra["residual"] = rng.standard_normal((m, n), dtype=F)
    buffers.update({k: v for k, v in extra.items() if k != "w_up"})
    y, idx = reference_contract(spec, cast_output(a, spec.lhs_dtype), w, schedule=schedule, **extra)
    if idx is None:
        y = cast_output(y, spec.epilogue.out_dtype)
    return buffers, y, idx


def _check(spec, buffers, y, idx):
    actual = buffers["out"]
    if idx is not None:
        assert np.array_equal(idx, buffers["indices"])
    elif spec.epilogue.out_dtype != "f32":
        actual = decode_weights(CodecPackLayout("bf16" if spec.epilogue.out_dtype == "bf16" else "fp16"),
                                actual)
    assert ordered_f32_ulp_diff(actual, y) == 0
    assert bitwise_equal_f32(actual, y)


class _NumpyGrid:
    """Execute Pallas index maps, scratch lifetimes and tile bodies with NumPy."""
    @staticmethod
    def BlockSpec(shape, index):
        def view(a, grid):
            coords = index(*grid)
            assert len(coords) == len(shape) == a.ndim
            return a[tuple(i if n is None else slice(n*i, n*(i+1))
                           for i, n in zip(coords, shape, strict=True))]
        return view

    def program_id(self, axis):
        return self.position[axis]

    @staticmethod
    def when(test):
        return lambda fn: fn() if test else None

    def pallas_call(self, kernel, *, grid, in_specs, out_specs, out_shape, scratch_shapes=(), **kw):
        def run(*arrays):
            out = tuple(np.full(s, np.nan, d) for s, d in out_shape)
            scratch = tuple(np.empty(s, d) for s, d in scratch_shapes)
            for self.position in np.ndindex(grid):
                refs = [view(a, self.position) for view, a in
                        zip(in_specs + out_specs, arrays + out, strict=True)]
                kernel(*refs, *scratch)
            return out
        return run


def _run_pallas(program, arrays):
    ns = dict(jnp=np, pl=_NumpyGrid(), jax=SimpleNamespace(ShapeDtypeStruct=lambda *a: a),
              pltpu=SimpleNamespace(VMEM=lambda *a: a, CompilerParams=dict))
    tree = ast.parse(program.source)
    tree.body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(tree, "<pallas>", "exec"), ns)
    for launch in program.launches:
        fn = ns[launch.symbol]
        names = launch.bindings[:fn.__code__.co_argcount]
        result = fn(*(arrays[n] for n in names))
        outputs = result if isinstance(result, tuple) else (result,)
        arrays.update(zip(launch.bindings[len(names):], outputs, strict=True))


@pytest.mark.parametrize("split", SIZES)
def test_pallas_tile_math(split):
    schedule = replace(SCHEDULE, split_k=split, bk=64)
    for layout, kind in zip((BF, AWQ, MX, NV, UZ, CodecPackLayout("q4_g64")),
                            (*EpilogueKind, EpilogueKind.DUAL_SWIGLU), strict=True):
        spec = _spec(layout, kind, m=9, n=131, k=533, up=CodecPackLayout("fp16"))
        program = emit_pallas_contraction(spec, schedule)
        arrays, y, idx = _inputs(spec, schedule)
        _run_pallas(program, arrays)
        _check(spec, arrays, y, idx)


# XOR masks descend. Every dependency of the lowest lane is consequently
# available when visiting lanes in reverse order. The other halves of each
# butterfly have no path to a store, so they need only record their inputs.
_HOST = r"""
#include <stdint.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
#define __device__
#define __global__
#define __forceinline__ inline
struct alignas(16) float4 { float x, y, z, w; };
struct { int x, y, z; } blockIdx, threadIdx;
template<class T, class U> T cast(U u) { T t; std::memcpy(&t, &u, sizeof(t)); return t; }
float __uint_as_float(unsigned u) { return cast<float>(u); }
unsigned __float_as_uint(float f) { return cast<unsigned>(f); }
_Float16 __ushort_as_half(uint16_t u) { return cast<_Float16>(u); }
uint16_t __half_as_ushort(_Float16 h) { return cast<uint16_t>(h); }
float __half2float(_Float16 h) { return h; }
_Float16 __float2half_rn(float f) { return f; }
float __fadd_rn(float a, float b) { return a+b; }
float __fmul_rn(float a, float b) { return a*b; }
unsigned __builtin_amdgcn_ubfe(unsigned w, int s, int b) { return (w >> s) & ((1u << b)-1); }
int tick;
template<class T> T __shfl_xor(T v, int d, int width) {
    static T history[32][65536];
    int lane = threadIdx.x & 31, i = tick++;
    if (i >= 65536 || d >= width) std::abort();
    history[lane][i] = v;
    return (lane & d) ? v : history[lane ^ d][i];
}
#define __shfl_xor_sync(mask, v, d, width) __shfl_xor(v, d, width)
"""


_METAL_HOST = r"""
#define __METAL_VERSION__ 410
namespace metal {
using uint = unsigned;
using ushort = uint16_t;
using uchar = uint8_t;
using half = _Float16;
using uint3 = decltype(blockIdx);
using std::fabs;
template<class T, class U> T as_type(U u) { return cast<T>(u); }
namespace precise { using std::exp; }
template<class T> T simd_shuffle_xor(T x, ushort d) { return __shfl_xor(x, d, 32); }
}
"""


def _host_source(program, serial):
    src = re.sub(r"^#include .*", "", program.source, flags=re.M)
    if program.target == "metal":
        # Translate address spaces, attributes and vector syntax for the host.
        src = re.sub(r" \[\[\w+(?:\(\d+\))?\]\]", "", src)
        src = re.sub(r"\b(device|thread|constant) ", "", src)
        src = src.replace("kernel void", "static void")
        src = src.replace("uint3 bid,\n    uint tid", "uint3 bid = blockIdx, uint tid = threadIdx.x")
        src = src.replace("__builtin_is_aligned(p, 16)", "(uintptr_t(p) & 15u) == 0")
        src = src.replace("DEV ushort4 unpack4", "DEV std::array<ushort, 4> unpack4")
        src = src.replace("return ushort4(uint4(word) >> uint4(0, 4, 8, 12)) & ushort4(15);",
                          "return {ushort(word&15), ushort(word>>4&15), "
                          "ushort(word>>8&15), ushort(word>>12&15)};")
    src = src.replace('extern "C" __global__', 'static')
    src = src.replace('asm("lop3.b32 %0, %1, 15, 0, 0xc0;" : "=r"(q) : "r"(word >> shift));',
                      "q = (word >> shift) & 15u;")
    wrappers = []
    for launch in program.launches:
        sig = src.split("void " + launch.symbol + "(")[1].split(")")[0]
        types = re.findall(r"(\w+) \*\w+", sig)
        assert len(types) == len(launch.bindings)
        args = ", ".join(f"({t}*)p[{i}]" for i, t in enumerate(types))
        gx, gy, gz = launch.grid
        wrappers.append(f"""
extern "C" void run{serial}_{launch.stage}(void **p, int M, int N, int K) {{
    for (blockIdx.z = 0; blockIdx.z < {gz}; ++blockIdx.z)
    for (blockIdx.y = 0; blockIdx.y < {gy}; ++blockIdx.y)
    for (blockIdx.x = 0; blockIdx.x < {gx}; ++blockIdx.x)
    for (threadIdx.x = {launch.block[0]}-1; threadIdx.x >= 0; --threadIdx.x) {{
        tick = 0;
        {launch.symbol}({args}, M, N, K);
    }}
}}
""")
    return f"namespace unit{serial} {{\n" + src + "".join(wrappers) + "}\n"


def _cases():
    layouts = [CodecPackLayout(c) for c in CodecKind] + [AWQ, MX, UZ, NV]
    for i, layout in enumerate(layouts):
        for kind, split in product(EpilogueKind, SIZES):
            yield (_spec(layout, kind, up=layouts[i-1]),
                   replace(SCHEDULE, split_k=split), None)
    # Short final words, unaligned metadata, clipped N and every output fence.
    for i, layout in enumerate(layouts + [CodecPackLayout("q4_g64", pack_bits=32),
                                          replace(AWQ, order="row_major")]):
        dtype = ("f32", "bf16", "f16", "fp16")[i % 4]
        for split in (1, 8):
            schedule = replace(SCHEDULE, bm=SIZES[i % 4], split_k=split)
            yield _spec(layout, k=73, n=35, lhs=dtype, out=dtype), schedule, None
    for split in SIZES:
        schedule = replace(SCHEDULE, split_k=split)
        yield _spec(k=32, n=3), schedule, "signed"
        yield _spec(kind="argmax_partial", k=32, n=35), schedule, "signed"
        yield _spec(kind="argmax_partial", k=73, n=35), schedule, None
        yield _spec(kind="dual_swiglu", k=73, n=4), schedule, "extreme"
    yield _spec(m=1, n=1, k=32768), replace(SCHEDULE, bm=1, bn=1), None
    yield _spec(m=3, n=1, k=1, out="bf16"), SCHEDULE, "fence"
    yield _spec(CodecPackLayout("fp8", group_size=73), k=73), SCHEDULE, None
    yield _spec(UZ, k=73), SCHEDULE, "unscaled"


@pytest.mark.parametrize("target", ["cuda", "hip", "metal"])
def test_host_exact(target):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
        pytest.skip("requires a C++17 host compiler")
    cases = list(_cases())
    programs = [emit_contraction(spec, schedule, target) for spec, schedule, _ in cases]
    header = _HOST + ("#include <array>\n" + _METAL_HOST if target == "metal" else "")
    source = header + "".join(_host_source(p, i) for i, p in enumerate(programs))
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "host.so"
        build = subprocess.run([compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-shared",
                                "-fPIC", "-x", "c++", "-", "-o", str(path)],
                               text=True, input=source, capture_output=True,
                               env=dict(os.environ, TMPDIR=tmp))
        assert build.returncode == 0, build.stderr[:2000]
        lib = ctypes.CDLL(str(path))
        for i, (program, (spec, schedule, edge)) in enumerate(zip(programs, cases, strict=True)):
            arrays, y, idx = _inputs(spec, schedule, edge)
            if target == "metal" and edge == "unscaled":
                # Metal requires an actual unit-scale buffer for unscaled FP8.
                groups = (spec.k + spec.rhs_layout.group_size - 1) // spec.rhs_layout.group_size
                arrays["scales"] = np.ones((spec.n, groups), F)
            dtype = F if idx is not None or spec.epilogue.out_dtype == "f32" else np.uint16
            arrays["out"] = np.empty(y.shape, dtype)
            if idx is not None:
                arrays["indices"] = np.full(y.shape, -1, np.int32)
            if schedule.split_k > 1:
                shape = (program.launches[0].grid[2], spec.m, spec.n)
                arrays["partial"] = np.full(shape, np.nan, F)
                if spec.rhs_up_layout:
                    arrays["partial_up"] = np.full(shape, np.nan, F)
            for launch in program.launches:
                pointers = (ctypes.c_void_p * len(launch.bindings))(
                    *(arrays[name].ctypes.data if arrays[name] is not None else None
                      for name in launch.bindings))
                fn = getattr(lib, f"run{i}_{launch.stage}")
                fn.restype = None
                fn(pointers, spec.m, spec.n, spec.k)
            if spec.epilogue.kind == EpilogueKind.DUAL_SWIGLU:
                # The GPU exponential can round differently from NumPy.
                assert ordered_f32_ulp_diff(arrays["out"], y) <= 4
            else:
                _check(spec, arrays, y, idx)
