"""CPU checks for the shared physical design, device bindings and launch ABI."""
import ctypes as ct
from hashlib import sha256
import inspect
import json
import sys
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.backends.cuda_cute import learn as cuda
from selkie.backends.metal4 import learn as metal
from selkie.backends.tpu_pallas import learn as tpu
from selkie.lower import learn_verify
from selkie.runtime import learn_artifacts, learn_monitor, learn_voi
from selkie.runtime.learn_contracts import CandidateRef, LearningBackend, MatchedBlock, SafetyProof
from selkie.runtime.learn_contracts import CompileRequest, Experiment, LiveIdentity
from selkie.target import LearnKey, SkuFingerprint, SYNTHETIC_M5U_PROFILE


SYMBOLS = ("selkie_roof_launch_noop", "selkie_roof_raw_barrier", "selkie_roof_stream_rw", "selkie_roof_flush")
D = "1"*64


@pytest.mark.parametrize("plan", [cuda.build_cuda_roof_plan, metal.build_metal_roof_plan, tpu.build_tpu_roof_plan])
def test_roof_design(plan):
    l2 = 2**20 + 1
    q = 8*2**20 + 16384
    rows = plan(l2)
    assert tuple(r.name for r in rows) == tuple(f"P{i}" for i in range(7))
    assert tuple(r.validation for r in rows) == (False,)*5 + (True,)*2
    assert [(r.launches, r.barriers, r.read_bytes, r.write_bytes) for r in rows] == [
        (8, 0, 0, 0), (32, 0, 0, 0), (32, 31, 0, 0), (2, 0, 3*q//4, q//4),
        (2, 0, q//4, 3*q//4), (2, 0, q//2, q//2), (2, 0, q, q)]
    assert (rows[4].write_bytes/rows[4].read_bytes)/(rows[3].write_bytes/rows[3].read_bytes) == 9


@pytest.mark.parametrize("module", [cuda, metal])
def test_source_and_digest(module, monkeypatch):
    source = module.load_roof_probe_source()
    assert all(sym in source for sym in SYMBOLS)
    digest = module.roof_probe_source_digest()
    if module is cuda:
        assert digest == sha256(source.encode()).hexdigest()
        assert "#include" not in source and "__threadfence_block()" in source
        assert source.count('extern "C" __global__') == 4
    else:
        assert "threadgroup_barrier(mem_flags::mem_threadgroup)" in source
        bundle = metal.Metal4LibraryBundle.roof()
        assert bundle.functions == SYMBOLS and bundle.source_digest == digest
        for name, changed in (("load_roof_probe_source", lambda: source + "\n"),
                              ("_HOST_SRC", metal._HOST_SRC + "\n"),
                              ("_REPEATS", metal._REPEATS + 1)):
            with monkeypatch.context() as patch:
                patch.setattr(metal, name, changed)
                assert metal.roof_probe_source_digest() != digest


def test_batch_compilation_parallel_and_ordered():
    rendezvous = Barrier(3, timeout=3)
    def compile_one(source, arch, *, name, options):
        assert options == ("-O2",) and arch == "sm_90"
        rendezvous.wait()
        return source.encode(), name
    pairs = [(f"{i}.cu", str(i)) for i in range(3)]
    results = cuda.compile_batch_nvrtc(pairs, "sm_90", options=("-O2",), compile_fn=compile_one)
    assert results == [(src.encode(), name) for name, src in pairs]


@pytest.mark.parametrize("backend", [cuda.CudaLearningBackend, metal.Metal4LearningBackend,
                                     tpu.TpuPallasLearningBackend])
def test_backend_protocol_and_unaggregated_slots(backend):
    # Pkg A's Protocol is structural and not runtime_checkable.
    for name, method in inspect.getmembers(LearningBackend, inspect.isfunction):
        if not name.startswith("_"):
            assert inspect.signature(getattr(backend, name)).parameters.keys() == inspect.signature(method).parameters.keys()
    a = CandidateRef(D, "a"*64, D, True)
    b = CandidateRef(D, "b"*64, D, True)
    proof = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, D)
    slots = iter([801, 1002, 1003, 804])
    refs = []
    def measure(ref, *, deadline_ns):
        refs.append(ref)
        return next(slots), True, True
    live = backend(measure_fn=measure, verify_fn=lambda ref: proof, clock_ns=iter(range(5)).__next__)
    block = live.measure_block(a, b, order="BAAB", deadline_ns=10)
    assert block == MatchedBlock("BAAB", (801, 1002, 1003, 804), (0, 1, 2, 3), D, True, True, (proof,)*4)
    assert refs == [b, a, a, b]
    live.close()
    with pytest.raises(RuntimeError):
        live.verify(a)


def test_tpu_executable_and_fail_closed_trace():
    spec = tpu.TpuParameterizedProbeSpec(1024)
    assert spec.buffer_shape == (1024, 4) and not spec.static_argnums and spec.checksum_output
    with pytest.raises(ValueError):
        spec.validate(7, 1, 1)
    trace = [dict(compile_count=1, retrace_count=0, probe_selector=i, checksum=i+1) for i in spec.selectors]
    assert tpu.verify_single_executable_contract(trace) == (True, ())
    assert not tpu.verify_single_executable_contract(trace[:-1])[0]
    for change in (dict(retrace_count=1), dict(compile_count=2), dict(static_args_changed=True),
                   dict(static_args=(7,)), dict(buffer_shape=(4, 8)),
                   dict(checksum=""), dict(probe_selector=8)):
        assert not tpu.verify_single_executable_contract([*trace[:-1], trace[-1] | change])[0]
    if sys.platform != "darwin":
        with pytest.raises(RuntimeError, match="Metal"):
            metal.Metal4LearningBackend().compile_roof_library()


def test_tpu_fixed_signature_dispatch():
    backend = tpu.TpuPallasLearningBackend()
    spec = tpu.TpuParameterizedProbeSpec(8)
    buf = np.ones(spec.buffer_shape, np.uint32)
    def executable(src, dst, selector, repeat, length):
        assert all(type(x) is np.int32 for x in (selector, repeat, length))
        return dst, selector + 1
    backend._spec, backend._executable = spec, executable
    backend.single_executable_compile_count = 1
    for selector in spec.selectors:
        _, _, metadata = backend.run_probe(spec, buf, buf, probe_selector=selector, repeat_count=2,
                                           active_vec_len=selector)
        assert metadata == backend.trace_events[-1]
        assert metadata["diagnostic_only"] is True
        assert metadata["provenance"] == "diagnostic_only_synthetic_sync"
    assert tpu.verify_single_executable_contract(backend.trace_events)[0]
    assert tpu.verify_single_executable_contract(backend.trace_events, physical=True) == (False, ("diagnostic_only",))
    with pytest.raises(ValueError):
        tpu.TpuParameterizedProbeSpec(diagnostic_only=False)
    with pytest.raises(RuntimeError):
        backend.compile_probe(tpu.TpuParameterizedProbeSpec(16))
    assert backend.retrace_count == 1


def test_imports_are_sdk_free():
    assert all((learn_verify, learn_monitor, learn_artifacts, learn_voi))
    assert not {"torch", "mlx", "jax"} & sys.modules.keys()


class FakeCollector:
    """Use real ctypes argument storage, emulate only the visible kernel effects."""
    def __init__(self, ordinal):
        self.identity = dict(arch_target="sm_90", l2_bytes=2048, sm_count=1)
        self.cu = self
        self.stream = None
        self.buffers = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        assert all(not any(buf.raw) for buf in self.buffers)

    def alloc(self, n):
        self.buffers.append(ct.create_string_buffer(n))
        return ct.addressof(self.buffers[-1])

    memset_d8_async = staticmethod(ct.memset)
    memcpy_dtoh = staticmethod(ct.string_at)

    def memcpy_htod(self, ptr, data):
        ct.memmove(ptr, data, len(data))

    def load_module_data(self, data):
        return data

    def query_kernel_resources(self, module, symbol, threads):
        assert threads == 256 and symbol in SYMBOLS
        return dict(fn=symbol, local_bytes=0, occupancy_blocks_per_sm=1)

    def cuLaunchKernel(self, fn, *args):
        params = args[-2]
        def arg(i, dtype=ct.c_uint64):
            return dtype.from_address(params[i]).value
        if fn == SYMBOLS[0]:
            ct.c_uint.from_address(arg(0)).value ^= arg(1, ct.c_uint)
        elif fn == SYMBOLS[1]:
            v = 1 + (32 * arg(1, ct.c_uint)) % 256
            for _ in range(arg(1, ct.c_uint)):
                v = (v*1664525+1013904223) % 2**32
            ct.c_uint.from_address(arg(0)).value ^= v
        elif fn == SYMBOLS[2]:
            seed = arg(5, ct.c_uint)
            ct.c_uint.from_address(arg(4)).value ^= seed ^ ct.c_uint.from_address(arg(0)).value
            for i in (0, arg(3)-1):
                ct.c_uint.from_address(arg(1)+i*16).value = seed ^ i
        else:
            ct.c_uint.from_address(arg(2)).value ^= ct.c_uint.from_address(arg(0)).value
        return 0

    def _time(self, launch, warmups, repeats):
        launch()
        return dict(median_us=5.)

    def build_tier0_sample(self, **kwargs):
        return kwargs


def test_smoke_host_abi(monkeypatch):
    monkeypatch.setattr(cuda.driver, "CudaTier0Collector", FakeCollector)
    monkeypatch.setattr(cuda.driver, "compile_cubin_nvrtc", lambda *args, **kwargs: (b"cubin", "12"))
    summary = cuda.run_live_roof_smoke(repeats=2, warmups=1)
    assert len(summary["rows"]) == 5 and len(summary["validation"]) == 2
    assert not summary["torch_loaded"] and summary["max_local_bytes"] == 0
    assert all(row["checksum"] and len(row["raw_us"]) == 2 for row in summary["rows"] + summary["validation"])
    json.dumps(summary, allow_nan=False)


def test_cuda_source_binds_exact_compiler_input(tmp_path, monkeypatch):
    from selkie.target import REFERENCE_TARGET_PROFILES

    profile = REFERENCE_TARGET_PROFILES["b200_sm100"]
    key = LearnKey("0.3", D, "12", D)
    identity = LiveIdentity(key, profile, SkuFingerprint.from_target_profile(profile))
    monkeypatch.setattr(cuda.driver, "cuda_driver_available", lambda: True)
    monkeypatch.setattr(cuda.driver, "query_device_identity", lambda ordinal: {"arch_target": "sm_100a"})
    sources, compiled = [], []
    def generate(request):
        sources.append(request)
        return "exact source"
    def compile_source(source, arch, **kwargs):
        compiled.append(source)
        return b"cubin", "12"
    monkeypatch.setattr(cuda.driver, "compile_cubin_nvrtc", compile_source)
    backend = cuda.open_learning_backend(identity=identity, source_fn=generate, clock_ns=lambda: 0,
                                         cache=learn_artifacts.ArtifactCache(tmp_path))
    ref = CandidateRef(D, D, D, True)
    e = Experiment(D, D, D, "dense", 1, (D,), (1.,), 1., 1., .01, 0., True)
    digest = backend.source_digest_for(ref, e)
    assert digest == sha256(b"exact source").hexdigest()
    request = CompileRequest(key, D, digest, D, "cuda_cute", (e,))
    group = backend.compile_group(request, deadline_ns=1)
    assert group.candidates and not group.cached
    assert backend.compile_group(request, deadline_ns=1).candidates == group.candidates
    assert len(sources) == 1 and compiled == ["exact source"]
    with pytest.raises(RuntimeError, match="source generator"):
        cuda.CudaLearningBackend().source_digest_for(ref, e)


def test_metal_factory_and_wipe_errors(monkeypatch, tmp_path):
    from selkie.backends.metal4 import build_ext

    info = dict(supports_metal4=True, supports_apple10=True, name="Apple M5 Ultra",
                registry_id=123, gpu_core_count=80, ram_bytes=256 << 30)
    monkeypatch.setattr(build_ext, "metal4_ext_available", lambda: True)
    monkeypatch.setattr(build_ext, "load_metal4_ext", lambda: SimpleNamespace(device_info=lambda: info))
    monkeypatch.setattr(metal.subprocess, "check_output", lambda *a, **kw: "26.0")
    monkeypatch.setattr(sys, "platform", "darwin")
    cache = learn_artifacts.ArtifactCache(tmp_path)
    backend = metal.open_learning_backend(cache=cache)
    assert backend.identity().profile.key.sku == SYNTHETIC_M5U_PROFILE.key.sku and backend.cache is cache
    info["gpu_core_count"] = 79
    assert metal.open_learning_backend() is None
    assert metal.open_learning_backend(identity=backend.identity()).identity() == backend.identity()
    def fail():
        raise OSError("readback")
    for wipe, message in ((fail, "wipe readback failed"), (lambda: 1, "byte-exact wipe failed")):
        monkeypatch.setattr(metal, "_QUARANTINE", [])
        lib = SimpleNamespace(selkie_metal_roof_init=lambda *a: -1, selkie_metal_roof_wipe_and_verify=wipe)
        monkeypatch.setattr(metal, "_build_metal_roof_lib", lambda tmpdir, timeout: lib)
        with pytest.raises(metal.TeardownWipeError, match=message):
            metal.run_live_roof_smoke(identity=backend.identity())
        assert metal._QUARANTINE == [lib]


def test_cuda_wipe_readback_supersedes_measurement_error(monkeypatch):
    class Failure(FakeCollector):
        def _time(self, *args):
            raise RuntimeError("measurement failed")

        def memcpy_dtoh(self, ptr, n):
            if n > 4:
                raise OSError("readback failed")
            return super().memcpy_dtoh(ptr, n)
    monkeypatch.setattr(cuda.driver, "CudaTier0Collector", Failure)
    monkeypatch.setattr(cuda.driver, "compile_cubin_nvrtc", lambda *args, **kwargs: (b"cubin", "12"))
    with pytest.raises(cuda.TeardownWipeError, match="readback"):
        cuda.run_live_roof_smoke()
