"""HIP stream, allocation and executable graph ownership."""

from __future__ import annotations

import ctypes as ct
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from statistics import median
from typing import Self

import numpy as np

from . import _require_platform

_HERE = Path(__file__).resolve().parent
_MIB = 1 << 20
_SWEEP = (1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 512)
_P, _I, _S = ct.c_void_p, ct.c_int, ct.c_size_t


@lru_cache(maxsize=1)
def _build_dir() -> tempfile.TemporaryDirectory:
    if subprocess.check_output(["df", "-T", "/dev/shm"], text=True).splitlines()[-1].split()[1] != "tmpfs":
        raise RuntimeError("HIP builds require tmpfs")
    root = Path("/dev/shm/.selkie_cache")
    for key, leaf in (
        ("TMPDIR", "tmp"),
        ("ROCM_CACHE_DIR", "rocm"),
        ("MIOPEN_USER_DB_PATH", "miopen"),
        ("MIOPEN_CUSTOM_CACHE_DIR", "miopen"),
        ("HIP_CACHE_DIR", "hip"),
        ("XDG_CACHE_HOME", "xdg"),
    ):
        for path in (root, root / leaf):
            path.mkdir(mode=0o700, exist_ok=True)
            if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
                raise PermissionError(path)
        os.environ[key] = str(root / leaf)
    stage = _HERE.parents[2]
    if stage.parent == Path("/dev/shm") and stage.name.startswith("selkie_rocm_"):
        root = stage
    return tempfile.TemporaryDirectory(prefix="hip_build_", dir=root)


def _kernel_build_flags() -> tuple[str, ...]:
    return tuple(
        f"-D{option}=0"
        for option in ("GFX942_Q4_CACHED_LOAD", "GFX942_GQA_B4_T4")
        if os.getenv(option) == "0"
    )


def _patch_workload_query_source(source: str) -> str:
    """Apply the captured pointer layout to dummy operands before dispatch."""
    if "const unsigned null_ptr_mask = unsigned(dims[14]);" in source:
        return source
    # Upgrade older images without also interpreting bits 0/1 as offsets 3/6.
    source = re.sub(r"if \(\(?dims\[14\] & [12]\)?[^;]*?\) p\[[36]\] = (?:p\[6\] = )?nullptr;\s*",
                    "", source)
    marker = "selected_index = dims[15];"
    if source.count(marker) != 1 or "dims[14]" in source:
        raise ValueError("unrecognized workload query bridge")
    return source.replace(marker, """const unsigned null_ptr_mask = unsigned(dims[14]);
        for (int i = 0; i < 16; ++i)
            if (null_ptr_mask & (1u << i)) p[i] = nullptr;
        """ + marker)


def _workload_capabilities(source: str) -> frozenset[str]:
    """The shared library exposes internal dispatcher keys through launch()."""
    keys = set(re.findall(r'\bis\("([a-z0-9_]+)"\)', source))
    names = {key for key in keys if key.startswith(("q4_g64_", "moe_", "dequantize_q4_"))
             and ("_finite" in key or key.endswith(("_stream", "_cached")))
             or key in ("moe_router_topk_fused", "gqa_decode_attn_w71b_bf16", "hip_loop_attention_w71b")}
    if "gqa_decode_attn_w71b_bf16" in names:
        names.update(("attn_reduce_fast", "gqa_v2h4_s8", "gqa_cta_xcd", "gqa_decode_mfma_bf16"))
    if "moe_bf16_grouped_finite" in names and "s_wave_counts" in source:
        names.add("moe_group_build_warp_lds")
    return frozenset(names)


@lru_cache(maxsize=8)
def build(target: str, kernel_flags: tuple[str, ...] | None = None) -> Path:
    """Private process-local builds. Never load binaries from earlier runs."""
    _require_platform()
    source = {
        "libhip_graph.so": "hip_graph.cpp",
        "libgfx942_kernels.so": "gfx942_kernels.hip",
        "libhip_learn_probes.so": "learn_probes.hip",
        "libhip_learn_workload.so": "learn_workload.hip",
        "rocm_prof_bench": "gfx942_kernels.hip",
    }[target]
    frozen = _kernel_build_flags() if kernel_flags is None else tuple(kernel_flags)
    suffix = ""
    if (source == "gfx942_kernels.hip" or target == "libhip_learn_workload.so") and frozen:
        suffix = "_" + "_".join(f.removeprefix("-D").replace("=", "_") for f in frozen)
    stem, ext = os.path.splitext(target)
    dest = Path(_build_dir().name) / (f"{stem}{suffix}{ext}" if suffix else target)
    flags = ["-shared", "-fPIC"] if target.endswith(".so") else ["-DPROF_BENCH"]
    if source.startswith("learn_"):
        from .learn_probes import ROCM_LEARN_PROBES_SOURCE
        source = dest.with_suffix(".hip")
        body = ROCM_LEARN_PROBES_SOURCE
        if target == "libhip_learn_workload.so":
            body = _patch_workload_query_source(body)
            flags.extend(["-DSELKIE_QUERY_WORKLOAD", "-I", str(_HERE)])
        source.write_text(body)
    if source == "gfx942_kernels.hip" or target == "libhip_learn_workload.so":
        flags.extend(frozen)
    cmd = ["/usr/bin/hipcc", "--offload-arch=gfx942", "-O3", *flags, "-std=c++17",
           "-x", "hip", str(_HERE / source), "-o", str(dest)]
    try:
        subprocess.run(cmd, check=True, cwd=dest.parent, capture_output=True, text=True, timeout=120)
    except subprocess.SubprocessError as exc:
        diagnostics = "\n".join(str(output) for output in
                                (getattr(exc, "stderr", None), getattr(exc, "stdout", None)) if output)
        raise RuntimeError(f"hipcc failed building {target}: {exc}\n{diagnostics}") from exc
    return dest


class _Graph:
    def __init__(self, owner, handle):
        self.owner = owner
        self.handle = handle
        self.launches = 0

    def replay(self, count: int = 1) -> None:
        if not self.handle or count < 1:
            raise ValueError("expected a live graph and positive replay count")
        self.owner.call("replay", self.handle, self.owner.stream, count)
        self.launches += count

    def close(self) -> None:
        if self.handle:
            self.owner.call("hipGraphExecDestroy", self.handle)
            self.handle = _P()
            self.owner.graphs.remove(self)


@dataclass(frozen=True, slots=True)
class DagGraphSummary:
    """Streams count auxiliary workers, excluding the main stream.

    Each concurrent epoch records one fork. Each active worker records one join.
    Edges describe explicit incoming barriers between adjacent epochs.
    """

    epoch_count: int
    op_count: int
    concurrent_epochs: int
    streams_used: int
    fork_events: int
    join_events: int
    barrier_counts: dict[str, int]
    edges: tuple[tuple[int, int, str], ...]


@dataclass(frozen=True, slots=True)
class _DagGraph(DagGraphSummary):
    _graph: _Graph

    def replay(self, count: int = 1) -> None:
        self._graph.replay(count)

    def close(self) -> None:
        self._graph.close()

    @property
    def launches(self) -> int:
        return self._graph.launches


def emit_hip_subgraph(program, target=None, *, wave_size=None):
    """Emit HIP source for the requested wave geometry."""
    from ...codegen import emit_hip

    return emit_hip(program, target, wave_size=wave_size)


@dataclass(slots=True)
class GuardedLoop:
    graph: object
    k: int
    guarded: bool
    max_steps: int | None = None
    _steps_used: int = 0

    def replay(self):
        replay_guarded_loop(self)

    def close(self):
        self.graph.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def capture_guarded_loop(driver, forward, advance=None, *, k, enabled=False, supported=True,
                         fallback=None, max_steps=None):
    """Capture one fixed graph, using a normal one-step capture on fallback."""
    if type(k) is not int or not 1 <= k <= 16:
        raise ValueError("expected 1..16 repetitions")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 0):
        raise ValueError("expected nonnegative integer max_steps")
    if not enabled or not supported or advance is None:
        return GuardedLoop(driver.capture(fallback or forward), k, False, max_steps=max_steps)

    def record():
        for _ in range(k):
            forward()
            advance()

    return GuardedLoop(driver.capture(record), k, True, max_steps=max_steps)


def replay_guarded_loop(loop):
    if loop.guarded:
        loop.graph.replay()
    else:
        if loop.max_steps is not None:
            if loop._steps_used + loop.k > loop.max_steps:
                raise RuntimeError("fallback replay would exceed max_steps or capacity")
            loop._steps_used += loop.k
        loop.graph.replay(loop.k)


def validate_q4_arguments(launch, pointers, dims, *, workspace_bytes=0,
                          op=None, variant=2, batch=None, top=None, m4_policy=None):
    """Validate the HIP argument arrays before handing them to the native ABI."""
    from ...representation_contracts import (
        Q4_VEC_TILES, canonical_q4_launch, digest_json, q4_binding_digest, q4_default_hint,
    )
    q = launch
    expected = canonical_q4_launch(m=q.m, n=q.n, k=q.k, bindings_digest=q.bindings_digest,
                                   tile_hint=q.tile_hint, split_k=q.split_k, expert_count=q.expert_count,
                                   grouped=q.grouped)
    if (q != expected or type(workspace_bytes) is not int or workspace_bytes < q.workspace_bytes
            or any(type(d) is not int or not 0 <= d < 2**31 for d in dims)):
        raise ValueError("inconsistent Q4 manifest or workspace")
    split = q.split_k > 1
    if q.tile_hint in Q4_VEC_TILES:
        expected_digest = (None if op is None else
                           digest_json(("gfx942", variant, op, *m4_policy)) if m4_policy is not None
                           else q4_binding_digest(op, variant=variant, top=1))
        has_shape = (variant == 2 and not q.expert_count and len(pointers) == 6 + split
                     and len(dims) == 6 + split and all(pointers[i] for i in (0, 1, 2, 4))
                     and not pointers[3] and dims[4] in (0, 1) and dims[5] == int(bool(pointers[5])))
        out_align = 2 if has_shape and dims[4] else 4
        align_ok = (has_shape
                    and pointers[0] % 16 == 0 and pointers[1] % 16 == 0
                    and pointers[2] % 4 == 0
                    and pointers[4] % out_align == 0
                    and (not pointers[5] or pointers[5] % out_align == 0)
                    and (not split or (pointers[6] and pointers[6] % 16 == 0)))
        valid = (align_ok
                 and (batch is None or dims[0] == batch)
                 and (expected_digest is None or q.bindings_digest == expected_digest)
                 and tuple(dims[:4]) == (q.m, q.n, q.k, 1)
                 and (not split or (q.m == q.bm == 4 and q.n <= 4096 and q.split_k in (2, 4)
                                    and dims[6] == q.split_k and pointers[6])))
    elif q.grouped:
        valid = (len(pointers) == 14 and all(pointers) and len(dims) == 7
                 and 1 <= dims[2] <= min(8, q.expert_count) and dims[0]*dims[2] == q.m
                 and (batch is None or dims[0] == batch)
                 and (top is None or dims[2] == top)
                 and (op is None or q.bindings_digest == q4_binding_digest(op, variant=variant, top=dims[2]))
                 and dims[1] == q.expert_count and tuple(dims[3:6]) == (q.k, q.n, 2)
                 and dims[6] >= q.workspace_bytes and dims[6] == workspace_bytes)
    else:
        valid = (not q.expert_count and len(pointers) == 6 + split and len(dims) == 7 + split
                 and tuple(dims[:4]) == (q.m, q.n, q.k, 2) and dims[4] in (0, 1)
                 and dims[5] == int(bool(pointers[5]))
                 and (dims[6] or q4_default_hint(q.m, q.n)) == q.tile_hint
                 and all(pointers[i] for i in (0, 1, 2, 4)) and not pointers[3]
                 and (not split or dims[7] == q.split_k and pointers[6]))
    if not valid:
        raise ValueError("native arguments disagree with Q4 manifest")


class LiveHipGraphDriver:
    """Own the main stream, optional worker streams and captured resources."""

    def __init__(self, *, calibration_only=False):
        _require_platform()
        self.lib = ct.CDLL(str(build("libhip_graph.so")))
        self._kernel_flags = _kernel_build_flags()
        before = build.cache_info().misses
        self.kernels = None if calibration_only else ct.CDLL(
            str(build("libgfx942_kernels.so", self._kernel_flags)))
        if self.kernels is not None:
            self.kernels._kernel_flags = self._kernel_flags
            self.kernels._dispatch_keys = _workload_capabilities(
                (_HERE / "gfx942_kernels.hip").read_text() + (_HERE / "transformer.hip").read_text())
        self.compile_count = build.cache_info().misses - before
        self.lib.hipGetErrorString.argtypes = [_I]
        self.lib.hipGetErrorString.restype = ct.c_char_p
        signatures = {
            "device_info": (_P, _P, _P),
            "begin_capture": (_P,),
            "end_capture": (_P, _P),
            "replay": (_P, _P, _I),
            "tiny": (_P, _P, _I),
            "event_pair": (_P, _P, _P),
            "bandwidth": (_I, _P, _P, _P, _P, _I, _I, _P, _I),
            "serve_op": (ct.c_char_p, _P, _P, _P, _P, _I),
            "hipStreamCreateWithFlags": (_P, _I),
            "hipStreamDestroy": (_P,),
            "hipStreamSynchronize": (_P,),
            "hipStreamWaitEvent": (_P, _P, ct.c_uint),
            "hipGraphExecDestroy": (_P,),
            "hipMalloc": (_P, _S),
            "hipFree": (_P,),
            "hipMemsetAsync": (_P, _I, _S, _P),
            "hipMemcpyAsync": (_P, _P, _S, _I, _P),
            "hipEventCreate": (_P,),
            "hipEventRecord": (_P, _P),
            "hipEventDestroy": (_P,),
            "hipEventSynchronize": (_P,),
            "hipEventElapsedTime": (_P, _P, _P),
        }
        for name, args in signatures.items():
            getattr(self.lib, name).argtypes = list(args)
        if self.kernels is not None:
            self.kernels.launch.argtypes = [ct.c_char_p, _P, _P, _P, _P, _I]
        self.stream = _P()
        self.allocations: dict[int, int] = {}
        self.graphs: set[_Graph] = set()
        self.recaptures = 0
        self.captures = 0
        self._capturing = False
        self.call("hipStreamCreateWithFlags", ct.byref(self.stream), 1)

    def check(self, status: int, name: str) -> None:
        if status:
            raise RuntimeError(f"{name}: HIP {status} {self.lib.hipGetErrorString(status).decode()}")

    def call(self, name: str, *args) -> None:
        self.check(getattr(self.lib, name)(*args), name)

    def info(self) -> dict:
        name, arch = ct.create_string_buffer(256), ct.create_string_buffer(256)
        values = (ct.c_uint64 * 9)()
        self.call("device_info", name, arch, values)
        fields = (
            "multiProcessorCount",
            "totalGlobalMem",
            "l2CacheSize",
            "warpSize",
            "clockRate",
            "memoryClockRate",
            "memoryBusWidth",
            "regsPerBlock",
            "sharedMemPerBlock",
        )
        return dict(zip(fields, values), name=name.value.decode(), gcnArchName=arch.value.decode())

    @cached_property
    def _hipcc_version(self):
        try:
            output = subprocess.check_output(["/usr/bin/hipcc", "--version"], text=True, timeout=5)
        except subprocess.SubprocessError as exc:
            raise RuntimeError("cannot identify HIP compiler") from exc
        if not output.strip():
            raise RuntimeError("empty HIP compiler version")
        return "hipcc " + output.splitlines()[0].strip()

    def calibration_info(self):
        device, runtime, driver = _I(), _I(), _I()
        bus = ct.create_string_buffer(32)
        self.call("hipGetDevice", ct.byref(device))
        self.call("hipDeviceGetPCIBusId", bus, len(bus), device)
        self.call("hipRuntimeGetVersion", ct.byref(runtime))
        self.call("hipDriverGetVersion", ct.byref(driver))
        return dict(self.info(), pci_bus_id=bus.value.decode(), runtime_version=str(runtime.value),
                    driver_version=str(driver.value), compiler=self._hipcc_version)

    @cached_property
    def learn_probes(self):
        return ct.CDLL(str(build("libhip_learn_probes.so")))

    @cached_property
    def learn_workload(self):
        flags = getattr(self, "_kernel_flags", _kernel_build_flags())
        library = ct.CDLL(str(build("libhip_learn_workload.so", flags)))
        library._kernel_flags = flags
        return library

    def w71b_capabilities(self) -> frozenset[str]:
        library = getattr(self, "kernels", None)
        if library is None:
            return frozenset()
        names = ("mat_bf16_finite", "attn_reduce_fast", "gqa_v2h4_s8", "gqa_cta_xcd",
                 "gqa_decode_attn_w71b_bf16", "hip_loop_attention_w71b",
                 "gqa_decode_attn_cta_xcd_bf16", "gqa_decode_mfma_bf16",
                 "moe_group_build_warp_lds", "moe_router_topk_fused",
                 "q4_g64_gemv_bf16_finite", "q4_g64_gemv_m4_split_finite",
                 "q4_g64_gemv_dual_finite", "q4_g64_gemv_qkv_finite", "q4_g64_2col_finite",
                 "q4_g64_mfma_gemm_finite", "q4_g64_mfma_split_finite",
                 "q4_g64_mfma_dual_finite", "q4_g64_mfma_qkv_finite",
                 "q4_g64_mfma_finite_gemm", "q4_g64_mfma_finite_split",
                 "q4_g64_mfma_finite_dual", "q4_g64_mfma_finite_qkv",
                 "moe_bf16_grouped_finite", "moe_bf16_decode_finite")
        query = getattr(library, "selkie_w71b_has_capability", None)
        found = {name for name in names if getattr(library, name, None) is not None
                 or (query is not None and query(name.encode()) == 1)}
        found.update(getattr(library, "_dispatch_keys", ()))
        if "gqa_decode_attn_cta_xcd_bf16" in found:
            found.add("gqa_cta_xcd")
        return frozenset(found)

    def query_kernel_attrs(self, op, variant, dims, block_threads, dynamic_smem_bytes=0, *,
                           interleaved=None, null_ptr_mask=None, **options):
        from .learn_probes import _image_digest, query_hip_kernel_attrs
        if self._capturing:
            raise RuntimeError("query resources outside graph capture")
        if op.startswith("selkie_hip_"):
            library = self.learn_probes
        else:
            library = self.learn_workload
            flags = getattr(self, "_kernel_flags", None)
            if flags is not None and any(getattr(image, "_kernel_flags", flags) != flags
                                         for image in (library, self.kernels)):
                raise ValueError("workload and deployed kernel flags differ")
            if op.startswith("q4_g64_") or null_ptr_mask is not None:
                from ...lower.w71c_binding import normalize_q4_resource_query
                spec = normalize_q4_resource_query(
                    op, variant, dims, interleaved=interleaved, null_ptr_mask=null_ptr_mask,
                    m4_mode=("mfma" if os.getenv("GFX942_Q4_M4_MFMA") == "1"
                             else os.getenv("GFX942_Q4_M4_MODE", "2col")))
                dims = spec.dims
                if (provenance := options.get("provenance")) is not None:
                    provenance.update(specialization_id=spec.specialization_id,
                                      null_ptr_mask=spec.null_ptr_mask)
            if self.kernels is not None and flags is not None and "image_digest" not in options:
                options["image_digest"] = _image_digest(self.kernels._name)
        return query_hip_kernel_attrs(library, op, variant, dims, block_threads, dynamic_smem_bytes, **options)

    def sync(self) -> None:
        self.call("hipStreamSynchronize", self.stream)

    def alloc(self, nbytes: int) -> int:
        if self._capturing or not self.stream or nbytes <= 0:
            raise ValueError("allocate positive spans before capture")
        ptr = _P()
        self.call("hipMalloc", ct.byref(ptr), nbytes)
        if ptr.value is None:
            raise MemoryError(nbytes)
        self.allocations[ptr.value] = int(nbytes)
        return ptr.value

    def free(self, ptr: int) -> None:
        if ptr not in self.allocations or self._capturing:
            raise ValueError("invalid release")
        self.call("hipFree", ptr)
        del self.allocations[ptr]

    @property
    def _dispatch_stream(self):
        return getattr(self, "_capture_worker", self.stream)

    def fill(self, ptr: int, nbytes: int, byte: int = 0) -> None:
        self.call("hipMemsetAsync", ptr, byte, nbytes, self._dispatch_stream)

    def write(self, ptr: int, data) -> None:
        array = np.ascontiguousarray(data)
        if array.dtype.hasobject or array.nbytes > self.allocations.get(ptr, 0):
            raise ValueError("upload exceeds device storage or contains object references")
        self.call("hipMemcpyAsync", ptr, array.ctypes.data, array.nbytes, 1, self.stream)
        self.sync()

    def upload(self, data) -> int:
        array = np.ascontiguousarray(data)
        ptr = self.alloc(array.nbytes)
        self.write(ptr, array)
        return ptr

    def download(self, ptr: int, shape, dtype=np.float32) -> np.ndarray:
        array = np.empty(shape, dtype)
        if array.dtype.hasobject or not any(
            base <= ptr and ptr + array.nbytes <= base + size for base, size in self.allocations.items()
        ):
            raise ValueError("invalid device read span")
        self.call("hipMemcpyAsync", array.ctypes.data, ptr, array.nbytes, 2, self.stream)
        self.sync()
        return array

    def launch(self, op: str, pointers, dims=(), floats=(), variant: int = 0) -> None:
        if type(variant) is not int or variant not in (0, 1, 2):
            raise ValueError(variant)
        p = (_P * 16)(*pointers)
        d = (_I * 16)(*dims)
        f = (ct.c_float * 8)(*floats)
        self.check(self.kernels.launch(op.encode(), self._dispatch_stream, p, d, f, variant), op)

    def serve_op(self, op: str, count: int, pointers, dims, floats=()) -> None:
        self.call(
            "serve_op",
            op.encode(),
            self._dispatch_stream,
            (_P * 12)(*pointers),
            (_I * 8)(*dims),
            (ct.c_float * 4)(*floats),
            count,
        )

    def verify_zero_u64(self, ptr: int, nbytes: int) -> int:
        flag = self.alloc(4)
        try:
            self.fill(flag, 4)
            for offset in range(0, nbytes, 1 << 30):
                self.launch("verify_zero_u64", [ptr + offset, flag], [min(nbytes - offset, 1 << 30)])
            return int(self.download(flag, 1, np.uint32)[0])
        finally:
            self.free(flag)

    def capture_guarded_loop(self, forward, advance=None, **options):
        return capture_guarded_loop(self, forward, advance, **options)

    replay_guarded_loop = staticmethod(replay_guarded_loop)

    def capture(self, callback) -> _Graph:
        if self._capturing:
            raise RuntimeError("nested capture")
        self.call("begin_capture", self.stream)
        self._capturing = True
        handle = _P()
        try:
            callback()
        except BaseException:
            self.call("end_capture", self.stream, None)
            raise
        finally:
            self._capturing = False
        self.call("end_capture", self.stream, ct.byref(handle))
        graph = _Graph(self, handle)
        self.graphs.add(graph)
        self.captures += 1
        return graph

    @cached_property
    def _dag_pools(self) -> dict:
        # Keep handles paired with the runtime that created them.
        return {}

    def _launch_dag_op(self, op) -> None:
        """Dispatch a descriptor whose device pointers are already bound."""
        if hasattr(op, "ptr") and hasattr(op, "nbytes"):
            self.fill(op.ptr, op.nbytes, getattr(op, "byte", getattr(op, "value", 0)))
            return
        name = getattr(op, "op", getattr(op, "kernel_id", None))
        if not isinstance(name, str) or not hasattr(op, "pointers"):
            raise ValueError("unbound DAG op requires a launcher(op, stream)")
        dims, floats = getattr(op, "dims", ()), getattr(op, "floats", ())
        if hasattr(op, "count"):
            self.serve_op(name, op.count, op.pointers, dims, floats)
        else:
            self.launch(name, op.pointers, dims, floats, getattr(op, "variant", 0))

    def build_dag(self, plan_or_epochs, *, launcher=None, event_api=None,
                  preserve_pdl=True, max_streams=4, schedule_dag_opt: bool = False,
                  slots=None, eliminate_war_aliases: bool = True, cache_line_bytes: int | None = None,
                  dag_layout_map=None) -> _DagGraph:
        """Capture epoch-like objects with ops, concurrent and pre_barrier fields.

        A custom launcher(op, stream) can resolve symbolic bindings. The optional
        event_api implements call(name, *args) or is itself that callable, using
        the same HIP argument conventions as the driver for streams and events.
        Main-stream ordering and full joins cover RAW, WAR and blit fences.
        PDL stays serial on HIP. Disabling preservation reports it as DEVICE_RAW.
        """
        if self._capturing or not self.stream:
            raise RuntimeError("DAG capture requires an idle live driver")
        if type(max_streams) is not int or max_streams < 1:
            raise ValueError("max_streams must be a positive integer")
        if schedule_dag_opt:
            from ...lower.dag_scheduler import reschedule_execution_plan, schedule_annotated_epochs
            from ...lower.execution_plan import ExecutionPlan, verify_execution_plan

            line = 128 if cache_line_bytes is None else cache_line_bytes
            options = dict(layout_map=dag_layout_map, annotate_spans=True, cost_guided=False,
                           eliminate_war=eliminate_war_aliases, cache_line_bytes=line)
            if isinstance(plan_or_epochs, ExecutionPlan):
                verify_execution_plan(plan_or_epochs, cache_line_bytes=line)
                plan_or_epochs = reschedule_execution_plan(plan_or_epochs, **options)
            else:
                if slots is None:
                    raise ValueError("DAG scheduling requires an execution plan or epochs and slots")
                epochs = getattr(plan_or_epochs, "epochs", plan_or_epochs)
                plan_or_epochs, _ = schedule_annotated_epochs(epochs, slots, **options)
        schedule, edges, counts = [], [], {}
        previous = None
        for index, epoch in enumerate(getattr(plan_or_epochs, "epochs", plan_or_epochs)):
            ops = tuple(epoch.ops)
            concurrent = getattr(epoch, "concurrent", False)
            barrier = getattr(epoch, "pre_barrier", "NONE")
            barrier = getattr(barrier, "name", barrier)
            if barrier not in ("NONE", "DEVICE_RAW", "EXEC_WAR", "BLIT_TO_DISPATCH", "PDL_OVERLAP"):
                raise ValueError(f"unknown DAG barrier {barrier!r}")
            if barrier == "PDL_OVERLAP" or any(getattr(op, "pdl_overlap", False) for op in ops):
                if concurrent or len(ops) != 1:
                    raise ValueError("PDL_OVERLAP requires a singleton nonconcurrent epoch")
                if not preserve_pdl and barrier == "PDL_OVERLAP":
                    barrier = "DEVICE_RAW"
            current = getattr(epoch, "epoch_id", index)
            if barrier != "NONE":
                counts[barrier] = counts.get(barrier, 0) + 1
                if previous is not None:
                    edges.append((previous, current, barrier))
            previous = current
            width = min(len(ops), max_streams) if concurrent and len(ops) > 1 else 0
            schedule.append((ops, width))

        def launch(op, stream):
            # The driver admits one capture at a time. Keep its main stream
            # fixed for event edges and route only dispatches to the worker.
            self._capture_worker = stream
            try:
                if launcher is None:
                    self._launch_dag_op(op)
                else:
                    launcher(op, stream)
            finally:
                del self._capture_worker

        call = self.call if event_api is None else getattr(event_api, "call", event_api)
        widths = [width for _, width in schedule if width]
        workers = max(widths, default=0)
        forks, joins = len(widths), sum(widths)
        streams, events = [], []
        if workers:
            streams, events = self._dag_pools.setdefault(call, ([], []))
            while len(streams) < workers:
                stream = _P()
                call("hipStreamCreateWithFlags", ct.byref(stream), 1)
                streams.append(stream)
            while len(events) < forks + joins:
                event = _P()
                call("hipEventCreate", ct.byref(event))
                events.append(event)

        def record():
            pending = iter(events)
            for ops, width in schedule:
                if not width:
                    for op in ops:
                        launch(op, self.stream)
                    continue
                fork = next(pending)
                call("hipEventRecord", fork, self.stream)
                active = []
                try:
                    for stream in streams[:width]:
                        call("hipStreamWaitEvent", stream, fork, 0)
                        active.append(stream)
                    for index, op in enumerate(ops):
                        launch(op, active[index % width])
                finally:
                    # Even an aborted capture must rejoin every forked stream.
                    for stream in active:
                        done = next(pending)
                        call("hipEventRecord", done, stream)
                        call("hipStreamWaitEvent", self.stream, done, 0)

        return _DagGraph(
            epoch_count=len(schedule), op_count=sum(len(ops) for ops, _ in schedule),
            concurrent_epochs=forks, streams_used=workers, fork_events=forks,
            join_events=joins, barrier_counts=counts, edges=tuple(edges),
            _graph=self.capture(record),
        )

    def time_ms(self, callback, iters: int = 10) -> float:
        if iters < 1:
            raise ValueError(iters)
        start, stop, ms = _P(), _P(), ct.c_float()
        try:
            for ev in (start, stop):
                self.call("hipEventCreate", ct.byref(ev))
            if callback is None:
                self.call("event_pair", self.stream, start, stop)
            else:
                self.call("hipEventRecord", start, self.stream)
                for _ in range(iters):
                    callback()
                self.call("hipEventRecord", stop, self.stream)
            self.call("hipEventSynchronize", stop)
            self.call("hipEventElapsedTime", ct.byref(ms), start, stop)
            return ms.value / iters
        finally:
            for ev in (start, stop):
                if ev:
                    self.call("hipEventDestroy", ev)

    @property
    def leaked_bytes(self) -> int:
        return sum(self.allocations.values())

    @property
    def residency_detached(self) -> bool:
        return not (self.stream or self.graphs or self.allocations or self._dag_pools)

    def close(self) -> None:
        if not self.stream:
            return
        errors = []

        def release(fn, *args):
            try:
                fn(*args)
            except RuntimeError as exc:
                errors.append(exc)

        release(self.sync)
        for graph in tuple(self.graphs):
            release(graph.close)
        for call, (streams, events) in self._dag_pools.items():
            for event in events:
                release(call, "hipEventDestroy", event)
            for stream in streams:
                release(call, "hipStreamDestroy", stream)
        self._dag_pools.clear()
        for ptr, n in self.allocations.items():
            release(self.fill, ptr, n)
        release(self.sync)
        for ptr in tuple(self.allocations):
            release(self.free, ptr)
        self.call("hipStreamDestroy", self.stream)
        self.stream = _P()
        if errors:
            raise errors[0]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def soak(rounds: int = 200) -> dict:
    with LiveHipGraphDriver() as driver:
        size = 8 * _MIB
        data, flag, count = driver.alloc(size), driver.alloc(4), driver.alloc(4)
        driver.fill(flag, 4)
        driver.fill(count, 4)
        driver.fill(data, size, 0xA5)
        poison_detected = driver.verify_zero_u64(data, size)

        def step():
            driver.fill(data, size, 0xA5)
            driver.fill(data, size)
            driver.launch("verify_zero_u64", [data, flag], [size])
            driver.call("tiny", driver.stream, count, 1)

        graph = driver.capture(step)
        ms = driver.time_ms(lambda: graph.replay(rounds), 1) / rounds
        completed = int(driver.download(count, 1, np.uint32)[0])
        dirty = int(driver.download(flag, 1, np.uint32)[0])
    return {
        "rounds": completed,
        "ms_per_round": ms,
        "recaptures": driver.captures - 1,
        "residency_detached": driver.residency_detached,
        "leaked_bytes": driver.leaked_bytes,
        "verify_zero_u64": dirty,
        "poison_detected": poison_detected,
        "ok": completed == rounds
        and not dirty
        and poison_detected == 1
        and driver.captures == 1
        and driver.residency_detached,
    }


def calibrate(*, read_only: bool = False) -> dict:
    with LiveHipGraphDriver() as driver:
        info = driver.info()
        capacity = max(_SWEEP) * _MIB
        a, b, out = (driver.alloc(capacity) for _ in range(3))
        errors = driver.alloc(4)
        driver.fill(errors, 4)
        grid = info["multiProcessorCount"] * 8

        def bw(mode, mib=512, blocks=grid):
            size = mib * _MIB
            blocks = min(blocks, size // 4096)

            def run(count):
                driver.call("bandwidth", mode, driver.stream, a, b, out, size // 16, blocks, errors, count)

            run(1)
            if not mode:
                return None
            iters = max(4, min(256, 2048 // mib)) if blocks > 1 else 8
            elapsed = median(driver.time_ms(lambda: run(iters), 1) for _ in range(7))
            run(0)
            return size * (0, 1, 1, 2, 3)[mode] * iters / (elapsed * 1e6)

        bw(0)
        data = {"device": info, "dram_read_gbs": bw(1)}
        if not read_only:
            sweep = {str(mib): bw(1, mib) for mib in _SWEEP}
            data.update(
                dram_write_gbs=bw(2),
                dram_rw_gbs=bw(3),
                dram_triad_gbs=bw(4),
                bw_coh_1tg_gbs=bw(1, 1, 1),
                mall_sweep_mib_gbs=sweep,
                l2_gbs=max(sweep[str(mib)] for mib in _SWEEP if mib <= 32),
            )
            token = driver.alloc(4)
            driver.fill(token, 4)

            def tiny(n):
                driver.call("tiny", driver.stream, token, n)

            def latency(fn):
                fn()
                return median(driver.time_ms(fn, 1) for _ in range(7)) * 1000 / 128

            def graph_us(nodes):
                graph = driver.capture(lambda: tiny(nodes))
                return latency(lambda: graph.replay(128))

            one, many = graph_us(1), graph_us(64)
            data.update(
                graph_us=one,
                graph64_us=many,
                serial_drain_us=(many - one) / 63,
                issue_us=latency(lambda: tiny(128)),
                event_us=median(driver.time_ms(None, 1) * 1000 for _ in range(51)),
            )
        data["xor_errors"] = int(driver.download(errors, 1, np.uint32)[0])
        data["ok"] = not data["xor_errors"] and info["gcnArchName"].split(":")[0] == "gfx942"
        return data
