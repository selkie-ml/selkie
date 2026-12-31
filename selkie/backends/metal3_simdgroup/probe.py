"""Portable Metal 3.2 calibration with shared native GPU timestamps and checksums."""
import ctypes as ct
from dataclasses import replace
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from time import perf_counter

from selkie.probe import register_probe_driver
from selkie.target import DeviceKey, ProbeMeasurement, TargetProfile
from ..metal_common.probe_driver import (
    _HEADER, _NATIVE, _REDUCE, _STREAM, _TILES, _Trial, _measurements, _plan as _shared_plan,
    _producer, _profile, _query,
)


def _plan(cores):
    """Keep the common join domains even on a partial last wave of reducers."""
    if cores in (20, 40, 80):
        return _shared_plan(cores)
    # The shared plan assumes every reducer grid is divisible by the domain
    # count. The general striped reducer can also cover a partial wave.
    jobs, recipes = _shared_plan(80)
    for trial in jobs:
        if trial.name in (b"raw_wide", b"independent_wide"):
            trial.x = cores
        elif trial.name.startswith(b"ltw"):
            trial.z = min(4*cores, trial.z)
        elif trial.name == b"alu" or trial.name == b"stream" or trial.name.endswith(
                (b"_reload", b"_resident")):
            trial.groups = trial.groups // 80 * cores
    adjusted = []
    for fields, indices in recipes:
        kind, shape, tag, blocks, launches, passes, reads, writes, ops = fields
        if tag.endswith("_wide"):
            shape = (cores*256, 256)
        if tag.endswith("_wide") or kind in ("alu", "matrix"):
            reads, writes, ops = (n // 80 * cores for n in (reads, writes, ops))
        adjusted.append(((kind, shape, tag, blocks, launches, passes, reads, writes, ops), indices))
    return jobs, adjusted


def _native(cores):
    # Specialize a private copy of the shared timing translation unit.
    source = _NATIVE
    for token, value in (("static_cast<MTLLanguageVersion>((4u << 16) + minor)", "(MTLLanguageVersion)((3 << 16) + 2)"),
                         ("constexpr int cores = 80;", f"constexpr int cores = {cores};")):
        if source.count(token) != 1:
            raise RuntimeError("Shared native timing ABI changed")
        source = source.replace(token, value)
    return source


@lru_cache(maxsize=1)
def _helper(root: Path, cores: int):
    inc, lib = root / "include", root / "lib"
    with tempfile.TemporaryDirectory(prefix="selkie_metal_") as tmp:
        os.chmod(tmp, 0o700)
        source = Path(tmp, "probe.mm")
        selectors = Path(tmp, "selectors.cpp")
        dylib = Path(tmp, "probe.dylib")
        source.write_text(_native(cores))
        # Keep metal-cpp's C declarations out of the Metal.h translation unit.
        selectors.write_text("#define NS_PRIVATE_IMPLEMENTATION\n#define MTL_PRIVATE_IMPLEMENTATION\n"
                             "#include <Metal/Metal.hpp>\n")
        cmd = ["xcrun", "clang++", "-std=c++17", "-O3", "-DNDEBUG", "-dynamiclib",
               "-DMETALCPP_SYMBOL_VISIBILITY_HIDDEN", "-fobjc-arc", "-fobjc-arc-exceptions",
               "-fblocks", "-mmacosx-version-min=15.0", f"-I{inc}", f"-I{inc/'metal_cpp'}",
               str(source), str(selectors), f"-L{lib}", f"-Wl,-rpath,{lib}", "-lmlx",
               "-framework", "Metal", "-framework", "Foundation", "-o", str(dylib)]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                                env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
        if result.returncode:
            raise RuntimeError(result.stderr[-8000:])
        run = ct.CDLL(str(dylib)).run
        run.restype = ct.c_int
        run.argtypes = [ct.c_char_p, ct.POINTER(_Trial), ct.c_int, ct.POINTER(ct.c_float),
                        ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint64), ct.c_char_p, ct.c_size_t]
        return run


def _matrix(dtype, m, k, reload):
    """Eight SIMD groups span N. Resident tiles reuse a 32-wide panel."""
    scalar, storage = ("bfloat", "bfloat") if dtype == "bf16" else ("half", "char")
    stage = """
        for (uint i = t; i < Count; i += 256) tile[i] = Scalar(src[offset+i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    """
    return f"""
kernel void {dtype}_{m}x64x{k}_{'reload' if reload else 'resident'}(
    device const {storage} *src [[buffer(0)]], device float *dst [[buffer(1)]],
    constant uint4 &p [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
    uint g [[threadgroup_position_in_grid]]) {{
    constexpr uint M = {m}, Count = (M+64)*32;
    using Scalar = {scalar};
    threadgroup Scalar tile[Count];
    uint offset = 0, col = (t/32)*8;
    simdgroup_matrix<float,8,8> acc[M/8];
    for (uint i=0; i<M/8; ++i) acc[i] = make_filled_simdgroup_matrix<float,8,8>(0.f);
    {'' if reload else stage}
    #pragma clang loop unroll(disable)
    for (uint r=0; r<p.y*{k//32}u; ++r) {{
        {'offset = (r & 127u)*Count;' + stage if reload else ''}
        for (uint j=0; j<32; j+=8) {{
            simdgroup_matrix<Scalar,8,8> a, b;
            simdgroup_load(b, tile + M*32 + j*64 + col, 64);
            for (uint i=0; i<M/8; ++i) {{
                simdgroup_load(a, tile + i*8*32 + j, 32);
                simdgroup_multiply_accumulate(acc[i], a, b, acc[i]);
            }}
        }}
        {'threadgroup_barrier(mem_flags::mem_threadgroup);' if reload else ''}
    }}
    for (uint i=0; i<M/8; ++i)
        simdgroup_store(acc[i], dst + (g*M+i*8)*64 + col, 64);
}}
"""


def _producer_metal3(arm: str) -> str:
    return _producer(arm, metal3=True)


def _shaders():
    _, marker, scalar = _HEADER.partition("kernel void word(")
    if not marker:
        raise RuntimeError("Shared scalar probe ABI changed")
    return "".join([
        "#include <metal_stdlib>\n#include <metal_atomic>\n#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n", marker, scalar,
        _STREAM.replace("NAME", "stream").replace("QUALIFIER", ""),
        _STREAM.replace("NAME", "coherent_read").replace("QUALIFIER", "coherent(device)"),
        *(_matrix(*tile, reload) for tile in _TILES for reload in (False, True)),
        *(_producer_metal3(arm) for arm in "QXCAJ"), _REDUCE,
    ])


class Metal3ProbeDriver:
    """Explicit selection also forces the portable path on Studio."""
    compile_s = 0.
    probe_elapsed_s = 0.

    def device_key(self) -> DeviceKey:
        if sys.platform != "darwin":
            raise RuntimeError("Metal calibration requires macOS")
        import mlx.core as mx

        info = mx.device_info()
        match = re.fullmatch(r"Apple M([345]) (Pro|Max|Ultra)", info.get("device_name", ""))
        if not match or not mx.metal.is_available():
            raise RuntimeError("Expected an Apple M3, M4 or M5 GPU")
        registry = _query("/usr/sbin/ioreg", "-r", "-c", "AGXAccelerator", "-l")
        device = re.search(r"\bid (0x[0-9a-fA-F]+),", registry)
        count = re.search(r'"gpu-core-count"\s*=\s*(?:<([0-9a-fA-F]{8})>|(\d+))', registry)
        cores = info.get("gpu_core_count") or info.get("gpu_cores") or info.get("num_gpu_cores")
        if not cores and count:
            cores = int.from_bytes(bytes.fromhex(count[1]), "little") if count[1] else int(count[2])
        if not device or not cores:
            raise RuntimeError("Unverified GPU registry entry")
        generation, tier = match.groups()
        cores = int(cores)
        build = _query("/usr/bin/sw_vers", "-buildVersion")
        return DeviceKey("metal3_simdgroup", device[1], f"m{generation}_{tier.lower()}_{cores}c",
                         "apple10" if generation == "5" else "apple9", cores,
                         2 if tier == "Ultra" else 1, "full", build, "Metal-"+build,
                         "MLX-"+mx.__version__, _query("xcrun", "--show-sdk-version"),
                         _query("xcrun", "clang++", "--version").splitlines()[0],
                         ("metal3.2", "math-safe", "-O3"), 1, 2)

    def probe(self) -> tuple[TargetProfile, tuple[ProbeMeasurement, ...]]:
        key = self.device_key()
        import mlx.core as mx

        ram = int(_query("/usr/sbin/sysctl", "-n", "hw.memsize"))
        start = perf_counter()
        run = _helper(Path(mx.__file__).resolve().parent, key.cores)
        seed = (ct.c_float * (128*12))(*(
            .25 + (i % 127)/128 if i % 12 < 8 else .999 if i % 12 < 10 else .001
            for i in range(128*12)))
        self.compile_s = perf_counter()-start
        start = perf_counter()
        jobs, recipes = _plan(key.cores)
        compile_time, limits, error = ct.c_double(), (ct.c_uint64*2)(), ct.create_string_buffer(8192)
        if run(_shaders().encode(), jobs, len(jobs), seed, ct.byref(compile_time), limits, error, len(error)):
            raise RuntimeError(error.value.decode(errors="replace"))
        self.compile_s += compile_time.value
        # Resident signed bytes widen into half in SRAM, so device reads
        # cover 32 bytes per row instead of the common plan's 64.
        rows = tuple(replace(r, read_bytes=r.read_bytes//2)
                     if r.kind == "matrix" and r.variant == "resident" and r.shape[-1] == 8 else r
                     for r in _measurements(jobs, recipes))
        profile = _profile(key, limits, ram, rows)
        self.probe_elapsed_s = perf_counter()-start-compile_time.value
        return replace(profile, max_vgprs=80), rows


register_probe_driver("metal3_simdgroup", Metal3ProbeDriver)
