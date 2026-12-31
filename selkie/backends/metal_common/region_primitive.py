"""Lower trusted Metal kernel bodies to one lazy, multi-output MLX primitive.

The builder is platform independent. Only the execution and availability
entry points touch MLX. Warm the extension before tracing a decode graph.
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock

_METAL_TYPES = dict(bool_="bool", int8="char", uint8="uchar", uint32="uint",
                    int32="int", float32="float", bfloat16="bfloat")
_POSITIONS = ("thread_position_in_grid", "thread_position_in_threadgroup",
              "threadgroup_position_in_grid", "threads_per_threadgroup")
_BUILD_LOCK = Lock()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Launch:
    name: str
    header: str
    body: str
    inputs: dict[str, str]
    outputs: dict[str, str]
    grid: tuple[int, int, int]
    threads: int

    def emit(self, specs, indices, edges):
        args, bindings = [], []

        def bind(arg, key, writable=False, edge=False):
            dtype = "uchar" if edge else _METAL_TYPES[specs[key][1]]
            qualifier = "device" if writable else "device const"
            args.append(f"{qualifier} {dtype}* {arg} [[buffer({len(bindings)})]]")
            bindings.append(indices[key])

        for arg, key in self.inputs.items():
            bind(arg, key)
        dependencies = []
        for i, key in enumerate(edges):
            # Register the previous writer with MLX even if its value is not
            # used by the arithmetic. A byte is safe for short and offset views.
            arg = f"region_edge{i}"
            bind(arg, key, edge=True)
            dependencies.append(
                f"if (all(thread_position_in_grid == uint3(0))) "
                f"(void)reinterpret_cast<device const volatile uchar*>({arg})[0];\n"
            )
        nreads = len(bindings)
        for arg, key in self.outputs.items():
            bind(arg, key, writable=True)
        args.extend(f"uint3 {key} [[{key}]]" for key in _POSITIONS)
        name = "selkie_" + self.name
        source = (self.header + f"\nkernel void {name}(\n    " + ",\n    ".join(args)
                  + ") {\n" + "".join(dependencies) + self.body + "\n}\n")
        _check(len(bindings) <= 30 and re.findall(r"\[\[buffer\((\d+)\)\]\]", source)
               == list(map(str, range(len(bindings)))), f"invalid buffer ABI for {name}")
        return name, source, self.grid, (self.threads, 1, 1), tuple(bindings), nreads


class RegionBuilder:
    """Describe single-writer arrays and epochs of independent launches.

    Inputs map shader argument names to existing tensor names. Outputs map
    argument names to (new name, shape, dtype). Only kept outputs escape the
    primitive, in declaration order. Unkept arrays live on the MLX encoder.
    """

    def __init__(self):
        self.specs = {}
        self.external = []
        self.kept = set()
        self.ops = []
        self.epochs = []

    def _declare(self, name, shape, dtype):
        shape = tuple(shape)
        _check(isinstance(name, str) and name and name not in self.specs,
               f"invalid or duplicate tensor {name}")
        _check(dtype in _METAL_TYPES and all(type(n) is int and 0 < n < 2**31 for n in shape),
               f"invalid shape or dtype for {name}")
        self.specs[name] = shape, dtype

    def input(self, name, shape, dtype):
        self._declare(name, shape, dtype)
        self.external.append(name)
        return name

    def add(self, name, header, body, inputs, outputs, grid, threads, *, keep=True):
        """Return a launch index. Set keep=False or supply kept output argument names."""
        grid = tuple(grid)
        _check(len(grid) == 3 and all(type(n) is int and 0 < n < 2**31 for n in grid)
               and type(threads) is int and 0 < threads <= 1024 and grid[0] % threads == 0,
               f"invalid dispatch for {name}")
        args = inputs.keys() | outputs.keys()
        _check(re.fullmatch(r"\w+", name, re.ASCII) and outputs
               and not inputs.keys() & outputs.keys() and args.isdisjoint(_POSITIONS)
               and all(re.fullmatch(r"[A-Za-z_]\w*", arg, re.ASCII)
                       and not arg.startswith("region_edge") for arg in args)
               and set(inputs.values()) <= self.specs.keys(), f"invalid bindings for {name}")
        kept = outputs.keys() if keep is True else set(keep or ())
        _check(kept <= outputs.keys(), f"unknown kept output for {name}")
        mapped = {}
        for arg, (key, shape, dtype) in outputs.items():
            self._declare(key, shape, dtype)
            mapped[arg] = key
            if arg in kept:
                self.kept.add(key)
        self.ops.append(Launch(name, header, body, dict(inputs), mapped, grid, threads))
        return len(self.ops) - 1

    def epoch(self, *indices, scope=False):
        _check(indices and all(type(i) is int and 0 <= i < len(self.ops) for i in indices),
               "empty epoch or invalid launch index")
        self.epochs.append((scope or len(indices) > 1, indices))

    def lower(self, mode="concurrent"):
        """Return immutable descriptors. Both modes use identical shader sources."""
        _check(mode in ("serial", "concurrent") and self.external and self.kept,
               "invalid region mode or missing region I/O")
        _check(sorted(i for _, group in self.epochs for i in group) == list(range(len(self.ops))),
               "incomplete or duplicate launch schedule")
        ready = set(self.external)
        names = self.external + [k for k in self.specs if k not in ready]
        indices = {k: i for i, k in enumerate(names)}
        specs = tuple((k, *self.specs[k], k in self.kept) for k in names)
        launches, epochs, previous = [], [], []
        for scope, group in self.epochs:
            ids, produced = [], []
            for i in group:
                op = self.ops[i]
                reads = set(op.inputs.values())
                _check(reads <= ready, f"uninitialized or unordered sibling read in {op.name}")
                # The scope destructor alone does not join all previous writers.
                edges = [keys[0] for keys in previous if reads.isdisjoint(keys)]
                if produced:
                    # In serial mode consume the previous sibling. In concurrent
                    # mode use a read-only input so the launches remain independent.
                    edges.append(produced[-1][0] if mode == "serial" else self.external[0])
                ids.append(len(launches))
                launches.append(op.emit(self.specs, indices, edges))
                produced.append(tuple(op.outputs.values()))
            previous = produced
            ready.update(k for keys in produced for k in keys)
            if mode == "serial":
                epochs.extend((False, (i,)) for i in ids)
            else:
                epochs.append((scope, tuple(ids)))
        return specs, tuple(launches), tuple(epochs)


def _build_extension(mx):
    root = Path(mx.__file__).resolve().parent
    inc, lib = root / "include", root / "lib"
    src = Path(__file__).with_name("region_mlx.cpp")
    shm = Path("/dev/shm")
    with tempfile.TemporaryDirectory(prefix="selkie_region_", dir=shm if shm.is_dir() else None) as tmp:
        os.chmod(tmp, 0o700)
        # Isolate metal-cpp's C declarations from Objective-C Metal.h.
        selectors = Path(tmp, "selectors.cpp")
        selectors.write_text("#define NS_PRIVATE_IMPLEMENTATION\n#define MTL_PRIVATE_IMPLEMENTATION\n"
                             "#include <Metal/Metal.hpp>\n", encoding="utf-8")
        path = Path(tmp, "_selkie_region" + sysconfig.get_config_var("EXT_SUFFIX"))
        cmd = ["xcrun", "clang++", "-x", "objective-c++", "-std=c++17", "-O3", "-DNDEBUG",
               "-DMETALCPP_SYMBOL_VISIBILITY_HIDDEN", "-Wl,-exported_symbol,_PyInit__selkie_region",
               "-shared", "-undefined", "dynamic_lookup", "-fobjc-arc", "-fobjc-arc-exceptions",
               "-fblocks", "-mmacosx-version-min=26.0", f"-I{inc}", f"-I{inc / 'metal_cpp'}",
               f"-I{sysconfig.get_path('include')}", str(src), "-x", "c++", str(selectors),
               f"-L{lib}", f"-Wl,-rpath,{lib}", "-lmlx", "-framework", "Metal",
               "-framework", "Foundation", "-o", str(path)]
        compiled = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                                  env=dict(os.environ, TMPDIR=tmp, CLANG_MODULE_CACHE_PATH=tmp))
        if compiled.returncode:
            raise RuntimeError(compiled.stderr[-8000:])
        spec = importlib.util.spec_from_file_location("_selkie_region", path)
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        ext._shell = lambda: mx.array(0, dtype=mx.uint8)
        result = ext.verify_abi(mx.zeros((3, 5), dtype=mx.float32))
        if not (type(result) is mx.array and result.shape == () and result.dtype == mx.float32
                and math.isclose(result.item(), 7.25, rel_tol=1e-6)):
            raise RuntimeError("MLX array round-trip failed")
        return ext


@lru_cache(maxsize=1)
def _extension():
    # unwrap() uses the pinned nanobind inline array layout. Refuse any
    # other ABI before touching a Python array, including on the canary path.
    if (sys.platform != "darwin" or sys.implementation.name != "cpython"
            or sys.version_info[:2] != (3, 12) or not shutil.which("xcrun")):
        return None, "MLX regions require macOS, CPython 3.12 and xcrun"
    try:
        import mlx.core as mx

        if mx.__version__ != "0.32.5" or not mx.metal.is_available():
            return None, "MLX regions require MLX 0.32.5 with Metal"
        return _build_extension(mx), None
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, str(exc)


def _native(mx):
    if mx is None or mx is not sys.modules.get("mlx.core"):
        return None, "expected mlx.core"
    # functools.lru_cache alone can run two builds on simultaneous first use.
    with _BUILD_LOCK:
        return _extension()


def region_primitive_available(mx):
    """Check the installed compiler and the live MLX array ABI once."""
    return _native(mx)[0] is not None


def run_concurrent_region(mx, mode, inputs, specs, launches, epochs):
    """Build one lazy node, passing all dynamic arrays as explicit graph inputs."""
    ext, reason = _native(mx)
    if ext is None:
        raise RuntimeError(reason)
    return tuple(ext.run_region(mode, tuple(inputs), specs, launches, epochs))


def reset_cb_counts():
    """Start one sample of command buffer identities observed by region dispatches."""
    ext, _ = _native(sys.modules.get("mlx.core"))
    if ext is not None:
        ext.reset_counts()


def cb_counts():
    """Finish the sample after evaluation. Return zero on unsupported platforms."""
    ext, _ = _native(sys.modules.get("mlx.core"))
    return ext.counts() if ext is not None else 0
