"""CPU-only CUDA certification contracts, with optional in-memory NVRTC checks."""
import ctypes as ct
from contextlib import nullcontext
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from selkie.backends.cuda_cute import (
    causal_slice_lower as causal,
    cert_probe,
    counter_capture as capture,
    graph_runner as graph,
    live_cert,
    nvcc_probe as nvcc,
    probe_driver as probe,
    stage_remote as stage,
)
from selkie.dsl import WorkWindow
from selkie.lower.execution_plan import make_rcb
from .test_cuda_cute import ARCHES, PDL_ARCHES, _check_cuda_source, _check_pdl, _compile_ptx, nvrtc


ROOT = Path(__file__).resolve().parents[2]
CERT_MODULE = "selkie.backends.cuda_cute.live_cert"
CACHE_VARS = ("TMPDIR", "TMP", "TEMP", "CUDA_CACHE_PATH", "TRITON_CACHE_DIR",
              "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "CUPTI_CACHE_DIR")


def test_ram_cache_private_tree_and_symlink_rejection(monkeypatch, tmp_path):
    # Redirect only the initial directory descriptor. All relative mkdir, open,
    # ownership and permission checks run against actual private test files.
    real_open = os.open

    def open_cache(path, flags, **kwargs):
        if "dir_fd" not in kwargs:
            assert Path(path) == Path("/dev/shm")
            path = tmp_path
        return real_open(path, flags, **kwargs)

    root = Path("/dev/shm/cert_cache")
    monkeypatch.setenv("SELKIE_CUDA_CACHE_ROOT", str(root))
    local = tmp_path / root.name
    local.mkdir()
    local.chmod(0o755)
    (local / "alias").symlink_to(tmp_path, target_is_directory=True)
    with monkeypatch.context() as patch:
        patch.setattr(nvcc.os, "open", open_cache)
        assert nvcc.ram_cache_root() == root
        assert nvcc.ram_cache_root("cuda/build") == root / "cuda/build"
        with pytest.raises(PermissionError):
            nvcc.ram_cache_root("alias")
        for child in ("/absolute", "../outside", "cuda/../../outside"):
            with pytest.raises(ValueError):
                nvcc.ram_cache_root(child)
    for path in (local, local / "cuda", local / "cuda/build"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700


@pytest.mark.parametrize("root", ["/tmp/cache", "/dev/shm", "/dev/shm2/cache",
                                  "/dev/shm/../escape", "relative/cache"])
def test_ram_cache_rejects_non_private_root(monkeypatch, root):
    monkeypatch.setenv("SELKIE_CUDA_CACHE_ROOT", root)
    with pytest.raises(ValueError):
        nvcc.ram_cache_root()


def test_cuda_subprocess_environment_overrides_disk_caches(monkeypatch):
    tmp = Path("/dev/shm/cert_cache/build")
    for key in CACHE_VARS:
        monkeypatch.setenv(key, "/tmp/untrusted")
    before = dict(os.environ)
    env = nvcc.ram_cuda_env(tmp)
    assert all(env[key] == str(tmp) for key in CACHE_VARS)
    assert env["TORCHINDUCTOR_FX_GRAPH_CACHE"] == env["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "0"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert dict(os.environ) == before


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("version", [None, (12, 2), (12, 3), (12, 4), (12, 7), (12, 8)])
def test_architecture_and_toolkit_capabilities(arch, version):
    caps = nvcc.arch_capabilities(arch, toolkit_version=version)
    fp8 = arch in ("sm89", "sm90", "sm100")
    assert caps["fp8_hw"] is fp8
    assert caps["fp8_mma"] is (fp8 and (version is None or version >= (12, 4)))
    assert caps["pdl"] is (arch in PDL_ARCHES and (version is None or version >= (12, 3)))
    assert caps["fp4"] is (arch == "sm100" and (version is None or version >= (12, 8)))
    assert caps["cp_async"] is (arch != "sm75")
    assert caps["tma"] is (arch in PDL_ARCHES)


@pytest.mark.parametrize("arch,minimum,older", [
    ("sm80", (11, 0), None), ("sm89", (11, 8), (11, 7)),
    ("sm90", (12, 0), (11, 8)), ("sm100", (12, 8), (12, 7)),
])
def test_toolkit_floor(arch, minimum, older):
    nvcc._check_toolkit(arch, minimum)
    with pytest.raises(RuntimeError):
        nvcc._check_toolkit(arch, older)


@pytest.mark.parametrize("mode", ["attributes", "missing", "failed_minor"])
def test_device_arch_attributes_and_legacy_fallback(monkeypatch, mode):
    def write(pointer, value):
        ct.cast(pointer, ct.POINTER(ct.c_int))[0] = value
        return 0

    def attribute(out, key, device):
        assert device.value == 5
        if mode == "failed_minor" and key == 76:
            return 1
        return write(out, {75: 10, 76: 0}[key])

    def legacy(major, minor, device):
        assert device.value == 5
        write(major, 8)
        return write(minor, 9)

    cuda = SimpleNamespace(cuInit=Mock(return_value=0),
                           cuDeviceGet=Mock(side_effect=lambda out, ordinal: write(out, 5)),
                           cuDeviceComputeCapability=Mock(side_effect=legacy))
    if mode != "missing":
        cuda.cuDeviceGetAttribute = Mock(side_effect=attribute)
    monkeypatch.setattr(nvcc.ct, "CDLL", Mock(return_value=cuda))
    assert nvcc._device_arch() == ("sm100" if mode == "attributes" else "sm89")
    cuda.cuInit.assert_called_once_with(0)
    assert cuda.cuDeviceGet.call_args.args[1] == 0
    if mode != "missing":
        assert [call.args[1] for call in cuda.cuDeviceGetAttribute.call_args_list] == [75, 76]
    assert cuda.cuDeviceComputeCapability.call_count == int(mode != "attributes")


class _Tensor:
    """Dtype-only matrix stand-in. No device allocation or large CPU matrices."""
    def __init__(self, dtype):
        self.dtype = dtype

    def to(self, dtype):
        return _Tensor(dtype)

    def float(self):
        return self.to("float32")

    def t(self):
        return self

    def contiguous(self):
        return self

    def __getitem__(self, index):
        return self

    def __sub__(self, other):
        assert self.dtype == other.dtype == "float32"
        return SimpleNamespace(abs=lambda: np.zeros(1))


@pytest.mark.parametrize("sm,required_scale,required_dtype", [
    ((8, 0), None, None), ((8, 9), (1,), "float16"), ((8, 9), (), "bfloat16"),
    ((8, 9), (1,), "bfloat16"),
])
def test_precision_cliff_arch_skip_and_fp8_api_fallbacks(monkeypatch, sm, required_scale, required_dtype):
    attempts = []

    def scaled_mm(left, right, *, scale_a, scale_b, out_dtype):
        assert left.dtype == right.dtype == "float8_e4m3fn"
        assert scale_a.shape == scale_b.shape
        attempts.append((scale_a.shape, out_dtype))
        if scale_a.shape != required_scale:
            raise RuntimeError("expected a one-element vector")
        if out_dtype != required_dtype:
            raise TypeError("unsupported output type")
        value = _Tensor(out_dtype)
        return (value, None) if required_scale else value

    def samples(bench, calls, rows, output, refs):
        for key, call in calls.items():
            previous = len(attempts)
            actual = call()
            assert actual.dtype == refs[key].dtype
            if rows[key]["dtype"] == "fp8":
                assert actual.dtype == required_dtype
                assert attempts[previous:] == [(required_scale, required_dtype)]
            rows[key]["teraops_s"] = 5.0

    def require(ok, message):
        assert ok, message

    dtypes = ("float32", "float16", "bfloat16", "int8", "int32", "float8_e4m3fn")
    torch = SimpleNamespace(
        **{name: name for name in dtypes}, cuda=SimpleNamespace(is_bf16_supported=lambda: True),
        mm=lambda a, b: _Tensor(a.dtype), _int_mm=lambda a, b: _Tensor("int32"),
        ones=Mock(side_effect=lambda shape, **kwargs: SimpleNamespace(shape=shape)),
        _scaled_mm=Mock(side_effect=scaled_mm),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(probe, "_matrix_input", lambda shape, kind: _Tensor("int8"))
    monkeypatch.setattr(probe, "_matrix_samples", samples)
    report = dict(device=dict(sm=sm), alu_f32=dict(tops=1.0))
    bench = SimpleNamespace(unsupported={}, report=report, require=require)
    rows = [row for row in probe._precision_cliff(bench)["rows"] if row["dtype"] == "fp8"]
    assert len(rows) == 4
    if sm == (8, 0):
        assert all(not row["supported"] and row["skip_reason"] == "arch_unsupported" for row in rows)
        torch._scaled_mm.assert_not_called()
        torch.ones.assert_not_called()
    else:
        assert all(row["supported"] for row in rows)
        assert attempts[0] == ((), "float16")
        assert attempts[-1] == (required_scale, required_dtype)


@pytest.mark.parametrize("failure", [subprocess.CalledProcessError(1, "nvidia-smi"), "malformed"])
def test_clocks_retry_ordinal_after_pci_failure(monkeypatch, failure):
    output = Mock(side_effect=[failure, "1420, 5000, 70.5, 54, P0\n"])
    monkeypatch.setattr(subprocess, "check_output", output)
    pci = "0000:41:00.0"
    assert probe.clocks({"device": {"pci_bus_id": pci}}) == dict(
        sm_mhz="1420", memory_mhz="5000", power_w="70.5", temp_c="54", pstate="P0")
    assert [call.args[0][:3] for call in output.call_args_list] == [
        ["nvidia-smi", "-i", pci], ["nvidia-smi", "-i", "0"],
    ]


CHECKED = "checked_zero_fill"
ASYNC = "cp_async_zero_fill"
TMA = "tma_zero_fill"
CONTIGUOUS = WorkWindow("rows", 2, 7, 0b01111100)
SPARSE = WorkWindow("rows", 2, 7, 0b01010100)
EMPTY = WorkWindow("rows", 4, 4, 0)


def test_execution_plan_guard_override_preserves_original_stride():
    from selkie.lower.execution_plan import BufferBinding
    from .test_execution_plan import READ, STATE, _build, _epoch, _launch

    binding = BufferBinding(0, STATE, 64, READ, 160)
    op = replace(_launch("rows", binding), work_window=CONTIGUOUS)
    tape = _build(_epoch(0, op))
    base = graph.build_cuda_graph_plan(tape, arch="sm90")
    override = graph.build_cuda_graph_plan(tape, arch="sm90", causal_windows={"rows": SPARSE})
    assert base.nodes[-1].causal_guard.copy_kind == TMA
    assert base.nodes[-1].causal_guard.row_bytes == 32
    assert override.nodes[-1].causal_guard.copy_kind == ASYNC
    assert override.nodes[-1].causal_guard.active_rows() == (2, 4, 6)
    assert base.plan_digest != override.plan_digest
    assert base == graph.build_cuda_graph_plan(tape, arch="sm90", causal_windows={})


def test_guard_byte_views_and_high_mask_bit():
    window = WorkWindow("rows", 63, 64, 1 << 63)
    guard = causal.lower_cuda_causal_guard(window, arch="sm89", bucket_m=64, row_bytes=16)
    src = np.arange(256, dtype=np.uint32).reshape(64, 4)
    out = guard.zero_fill_reference(src)
    assert out.shape == (64, 16) and not np.shares_memory(src, out)
    assert not out[:-1].any() and out[-1].tobytes() == src[-1].tobytes()
    for invalid in (src.T, src[1:], np.empty(128, dtype=object)):
        with pytest.raises(ValueError):
            guard.zero_fill_reference(invalid)
    with pytest.raises(ValueError):
        causal.lower_cuda_causal_guard(window, arch="sm89", bucket_m=65, row_bytes=16)


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("window,width,base,rows", [
    (CONTIGUOUS, 32, 4096, (2, 3, 4, 5, 6)),
    (SPARSE, 32, 4096, (2, 4, 6)),
    (EMPTY, 32, 4096, ()),
    (CONTIGUOUS, 17, 4096, (2, 3, 4, 5, 6)),
    (CONTIGUOUS, 32, 4097, (2, 3, 4, 5, 6)),
])
def test_guarded_graph_dispatch_mask_and_wipe(arch, window, width, base, rows):
    plan = graph.build_causal_zero_fill_plan(window, arch=arch, bucket_m=8, row_bytes=width,
                                             base_ptr=base, expert_mask=0b101)
    node = plan.nodes[1]
    guard = node.causal_guard
    if arch == "sm75" or width == 17 or base == 4097:
        kind = CHECKED
    elif arch in PDL_ARCHES and window == CONTIGUOUS:
        kind = TMA
    else:
        kind = ASYNC
    assert guard.copy_kind == kind
    assert guard.kernel_name == node.kernel_name == f"selkie_causal_{kind}"
    assert guard.tensor_map_range == ((2, 5) if kind == TMA else None)
    assert guard.active_rows() == rows
    assert guard.row_mask_u64 == window.mask and guard.expert_mask == 0b101
    assert node.grid == guard.grid == (8, 1, 1)

    driver = graph.MockCudaGraphDriver()
    rcb = make_rcb(bucket_M=8, active_M=8, flash_splits=plan.flash_splits).pack()
    with graph.CudaGraphSession(plan, driver=driver) as session:
        buffers = dict(session.episode_buffers)
        session.write_canary()
        assert all(np.all(data == 0xA5) for data in buffers.values())
        src = buffers[node.src_slot].reshape(8, width)
        src[:] = np.arange(src.size, dtype=np.uint8).reshape(src.shape)
        expected = np.zeros_like(src)
        expected[list(rows)] = src[list(rows)]
        session.launch_round(rcb)
        assert driver.executed_causal_guards == [(window.op_id, kind, guard.kernel_name)]
        snapshot = session.read_slot(node.dst_slot)
        np.testing.assert_array_equal(snapshot.reshape(src.shape), expected)
        # Changing only inactive bytes must never change the next replay.
        src[[r for r in range(8) if r not in rows]] ^= 0xFF
        buffers[node.dst_slot].fill(0xA5)
        replay = session.launch_round(rcb, staging_offset=256)
        assert replay.recaptures == 0 and replay.exec_updates == 1
        np.testing.assert_array_equal(buffers[node.dst_slot].reshape(src.shape), expected)
        session.write_canary(0x5A)
        assert all(np.all(data == 0x5A) for data in buffers.values())
    wipe = session.wipe_receipt
    assert wipe.passed and wipe.verify_zero_status == wipe.leaked_bytes == 0
    assert wipe.wiped_bytes == sum(data.nbytes for data in buffers.values())
    assert wipe.graph_destroyed and wipe.stream_destroyed
    assert not session.episode_buffers and not driver.buffers
    assert not snapshot.any() and not any(data.any() for data in buffers.values())


@pytest.mark.parametrize("arch,kind", [("sm75", ASYNC), ("sm80", TMA), ("sm89", TMA)])
def test_graph_rejects_illegal_copy_even_with_matching_compiled_geometry(arch, kind):
    plan = graph.build_causal_zero_fill_plan(CONTIGUOUS, arch=arch, bucket_m=8, row_bytes=32)
    upload, node = plan.nodes
    guard = replace(node.causal_guard, copy_kind=kind, kernel_name=f"selkie_causal_{kind}")
    nodes = (upload, replace(node, causal_guard=guard, kernel_name=guard.kernel_name))
    geometry = (arch, 8, plan.flash_splits, plan.max_ctx, nodes, plan.wipe_spans)
    with pytest.raises(ValueError, match="copy_kind"):
        replace(plan, nodes=nodes, _compiled_geometry=geometry)


@pytest.mark.parametrize("copy_kind", [None, ASYNC])
def test_live_binding_copy_kind_mismatch_precedes_native_calls(copy_kind):
    plan = graph.build_causal_zero_fill_plan(CONTIGUOUS, arch="sm90", bucket_m=8, row_bytes=32)
    node = plan.nodes[1]
    assert node.causal_guard.copy_kind == TMA
    factory = Mock(side_effect=AssertionError("unexpected native binding"))
    binding = graph.CudaKernelBinding(node.grid, node.threads, node.shared_bytes, factory,
                                      reference_check=Mock(), copy_kind=copy_kind)
    driver = object.__new__(graph.LiveCudaGraphDriver)
    driver._call = Mock(side_effect=AssertionError("unexpected native API call"))
    with pytest.raises(ValueError, match="copy_kind"):
        driver.add_kernel_node(node, binding)
    factory.assert_not_called()
    driver._call.assert_not_called()


def test_guarded_graph_quarantines_failed_wipe():
    plan = graph.build_causal_zero_fill_plan(SPARSE, arch="sm89", bucket_m=8, row_bytes=32)
    driver = graph.MockCudaGraphDriver(inject_wipe_fault=True)
    session = graph.CudaGraphSession(plan, driver=driver)
    with pytest.raises(RuntimeError, match="wipe failure"):
        with session:
            session.write_canary()
    assert not session.wipe_receipt.passed and session.wipe_receipt.verify_zero_status != 0
    assert session.quarantined and driver.quarantined
    assert not driver.buffers and not session.episode_buffers
    with pytest.raises(RuntimeError, match="quarantined"):
        graph.CudaGraphSession(plan, driver=driver).open_episode()


@pytest.mark.parametrize("arch", ARCHES)
@pytest.mark.parametrize("pdl", [False, True])
def test_causal_source_and_graph_pdl_contract(arch, pdl):
    if pdl and arch not in PDL_ARCHES:
        with pytest.raises(ValueError, match="PDL"):
            causal.emit_causal_zero_fill_kernels(arch, pdl_overlap=True)
        with pytest.raises(ValueError, match="PDL"):
            graph.build_causal_zero_fill_plan(SPARSE, arch=arch, bucket_m=8, row_bytes=32,
                                              pdl_overlap=True)
        return
    source = causal.emit_causal_zero_fill_kernels(arch, pdl_overlap=pdl)
    _check_cuda_source(source)
    _check_pdl(source, pdl)
    for kind in (CHECKED, ASYNC, TMA):
        assert f"void selkie_causal_{kind}(" in source
    assert "selkie_cert_causal_zero_fill(" in source
    assert 'extern "C" void* selkie_causal_kernel_address(int copy_kind_id)' in source
    assert f"constexpr int sm = {arch[2:]};" in source
    plan = graph.build_causal_zero_fill_plan(SPARSE, arch=arch, bucket_m=8, row_bytes=32,
                                             pdl_overlap=pdl)
    assert plan.has_pdl is pdl


@pytest.mark.parametrize("arch", ARCHES)
def test_causal_nvrtc_without_device(nvrtc, arch):
    minimum = {"sm89": (11, 8), "sm90": (12, 0), "sm100": (12, 8)}
    if nvrtc[1] < minimum.get(arch, (11, 0)):
        pytest.skip(f"NVRTC {nvrtc[1]} predates {arch} support")
    pdl = arch in PDL_ARCHES and nvrtc[1] >= (12, 3)
    source = causal.emit_causal_zero_fill_kernels(arch, pdl_overlap=pdl)
    ptx = _compile_ptx(nvrtc, arch, source)
    for kind in (CHECKED, ASYNC, TMA):
        assert f".entry selkie_causal_{kind}(" in ptx
    assert ("cp.async.cg.shared.global" in ptx) is (arch != "sm75")


def test_cert_failure_still_writes_finite_receipt(tmp_path, monkeypatch):
    from selkie.backends.cuda_cute import live_cert

    monkeypatch.setattr(live_cert, "_hardware", lambda *args: dict(bad=float("inf")))
    out = tmp_path / "summary.json"
    out.write_text("old")
    assert live_cert.main(["--mode", "dry_run", "--out", str(out)]) == 1
    receipt = json.loads(out.read_text(), parse_constant=pytest.fail)
    assert receipt["verdict"] == receipt["sections"]["hardware_probe"]["verdict"] == "✗"
    assert receipt["sections"]["staging_audit"]["verdict"] == "✓"
    assert list(tmp_path.iterdir()) == [out]


def test_cert_dry_run_receipt(tmp_path):
    out = tmp_path / "cert.json"
    result = subprocess.run(
        ["python3", "-B", "-m", CERT_MODULE, "--mode", "dry_run", "--out", str(out)],
        cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True,
        text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    receipt = json.loads(out.read_text())
    assert receipt["verdict"] == "✓", receipt
    assert receipt["mode"] == "dry_run"
    sections = receipt["sections"]
    for name in ("hardware_probe", "compile_and_parity", "static_isolation_wipe",
                 "abba_and_counters", "staging_audit"):
        assert sections[name]["verdict"] == "✓", sections[name]
    wipe = sections["static_isolation_wipe"]
    assert wipe["scope"] == "mock_graph_episodes"
    dispatch = sections["compile_and_parity"]["causal_slice_lower"]["targets"]
    assert dispatch["sm90"]["contiguous"] == dict(
        copy_kind=TMA, tensor_map_eligible=True, executed_copy_mechanism="cp_async_staged_contiguous",
        wipe_passed=True)
    assert dispatch["sm89"]["holey"]["executed_copy_mechanism"] == "cp_async_staged"
    assert dispatch["sm80"]["unaligned"]["executed_copy_mechanism"] == "checked_scalar"
    assert not dispatch["sm100"]["holey"]["tensor_map_eligible"]
    assert wipe["residency_detached"] is True
    for field in ("verify_zero_u64", "allocation_count", "leaked_bytes"):
        assert type(wipe[field]) is int and wipe[field] == 0, wipe


METADATA = dict(
    compulsory_read_bytes=2048, compulsory_write_bytes=512, expected_ops=8192,
    partials_bytes=128, dispatch_count=3, launch_limiter_pct=12.5,
    mmu_limiter_pct=7.25, empty_tg_fraction=0.375, has_loop_carried_accum=True,
)


@pytest.mark.parametrize("parse,payload", [
    (capture.parse_ncu_csv, "Kernel Name,gpu_us\nproj,2\nprojection,3\n"),
    (capture.parse_ncu_json, {"kernels": [dict(name="proj", gpu_us=2), dict(name="projection", gpu_us=3)]}),
    (capture.parse_cupti_records, [dict(name="proj", start_ns=500, end_ns=2500),
                                   dict(name="projection", duration_ns=3000)]),
])
def test_counter_manifest_matches_only_exact_kernel_names(parse, payload):
    row, other = parse(payload, manifest={"proj": dict(METADATA)})
    assert (row.gpu_us, other.gpu_us) == (2, 3)
    expected = dict(METADATA)
    if parse is capture.parse_cupti_records:
        expected.update(launch_limiter_pct=None, mmu_limiter_pct=None)
    assert {key: getattr(row, key) for key in METADATA} == expected
    assert row.has_loop_carried_accum is True
    assert other.compulsory_read_bytes == other.compulsory_write_bytes == other.expected_ops == 0
    assert other.dispatch_count == 1 and other.has_loop_carried_accum is False
    assert other.partials_bytes is other.empty_tg_fraction is None
    assert other.launch_limiter_pct is other.mmu_limiter_pct is None
    assert row.dram_read_gbs is row.dram_write_gbs is row.tensor_unit_pct is None


@pytest.mark.parametrize("source", ["row", "metrics", "vertical_csv"])
def test_counter_capture_fields_override_manifest(source):
    fields = {**METADATA, "compulsory_read_bytes": "2,048", "launch_limiter_pct": "12.5%",
              "has_loop_carried_accum": "true"}
    manifest = {"proj": {k: False if type(v) is bool else 1 for k, v in METADATA.items()}}
    if source == "vertical_csv":
        csv = "ID,Kernel Name,Metric Name,Metric Value\n1,proj,gpu_us,2\n"
        csv += "".join(f'1,proj,{key},"{value}"\n' for key, value in fields.items())
        row, = capture.parse_ncu_csv(csv, manifest=manifest)
    else:
        record = dict(name="proj", gpu_us=2)
        if source == "row":
            record.update(fields)
        else:
            record["metrics"] = [dict(name=k, value=v) for k, v in fields.items()]
        row, = capture.parse_ncu_json(record, manifest=manifest)
    assert {key: getattr(row, key) for key in METADATA} == METADATA
    assert row.has_loop_carried_accum is True


@pytest.mark.parametrize("parse", [capture.parse_cupti_records, capture.parse_ncu_json])
def test_passive_capture_never_fabricates_flush_or_hardware_evidence(parse):
    payload = {"activities": [dict(name="proj", start_ns=0, end_ns=8000,
                                   has_loop_carried_accum=False, partials_bytes=0)]}
    row, = parse(payload, capture_mode="cold_flushed_micro", cache_control_all=True,
                 manifest={"proj": dict(METADATA)})
    assert row.capture_mode == "hot_isolated_invalid"
    assert not row.per_iter_flush and row.flush_bytes == 0
    assert row.has_loop_carried_accum is False and row.partials_bytes == 0
    assert row.expected_ops == METADATA["expected_ops"]
    assert row.cache_hit_pct is row.occupancy_pct is row.scratchpad_bw_gbs is None


@pytest.mark.parametrize("key,value", [
    ("compulsory_read_bytes", -1), ("compulsory_write_bytes", -1), ("expected_ops", -1),
    ("partials_bytes", -1), ("dispatch_count", 0), ("launch_limiter_pct", 100.01),
    ("mmu_limiter_pct", -0.01), ("empty_tg_fraction", 1.01), ("empty_tg_fraction", -0.01),
    ("has_loop_carried_accum", "maybe"),
])
@pytest.mark.parametrize("source", ["manifest", "row"])
def test_invalid_counter_fields_fail_closed(key, value, source):
    row = dict(name="proj", gpu_us=2)
    fields = {key: value}
    if source == "row":
        row.update(fields)
    with pytest.raises(ValueError):
        capture.parse_ncu_json(row, manifest={"proj": fields} if source == "manifest" else None)


CUDA_DIR = "selkie/backends/cuda_cute"
SOURCES = (
    "selkie/tables/apple10_cpu_ane.json", "selkie/tables/apple9.json",
    "selkie/__init__.py", "selkie/lower/plan.py", "selkie/backends/__init__.py",
    f"{CUDA_DIR}/live_cert.py", f"{CUDA_DIR}/probe.cu", f"{CUDA_DIR}/ops.cuh",
    *(f"selkie/tables/nvidia_{arch}.json" for arch in ARCHES),
)
DENIED_FILES = (
    "selkie/tests/test_probe.py", "docs/THEORY.md", f"{CUDA_DIR}/notes.md",
    f"{CUDA_DIR}/old_results.json", "selkie/tables/apple10.json", "reviews/check.py",
    "workers/job.py", "results/cache.json", f"{CUDA_DIR}/__pycache__/cached.pyc",
)
DENIED = (*DENIED_FILES,
    "outside.py", "other/config.json", "extra.h", "selkie/.hidden.h",
    "selkie/../outside.py", "../outside.py", "/absolute.py", "a//b.py", "a\\b.py", ".hidden.py",
)


@pytest.fixture
def source_tree(tmp_path):
    for name in (*SOURCES, *DENIED_FILES, "selkie/backends/other/kernel.py",
                 "selkie/tables/nvidia_sm70.json", "selkie/extra.h", "outside.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"source {name}\n")
    return tmp_path


@pytest.mark.parametrize("name", DENIED)
def test_stage_rejects_unsafe_names_even_as_extras(name, source_tree):
    with pytest.raises(ValueError):
        stage.assert_allowlist_safe([SOURCES[0], name])
    with pytest.raises(ValueError):
        stage.collect_selkie_cuda_allowlist(repo_root=source_tree, extras=[name])


def test_stage_rejects_symlink_extras(source_tree):
    (source_tree / "selkie/alias.py").symlink_to(source_tree / "workers/job.py")
    (source_tree / "selkie/alias").symlink_to(source_tree / "workers", target_is_directory=True)
    for name in ("selkie/alias.py", "selkie/alias/job.py"):
        with pytest.raises(ValueError):
            stage.pack_tarball_bytes(repo_root=source_tree, extras=[name])


def test_stage_default_deny_and_reproducible_archive(source_tree):
    files = stage.collect_selkie_cuda_allowlist(repo_root=source_tree)
    assert files == sorted(SOURCES)
    stage.assert_allowlist_safe(files)
    options = dict(repo_root=source_tree, extras=("selkie/extra.h", SOURCES[0]), prefix="payload")
    manifest, data = stage.pack_tarball_bytes(**options)
    assert manifest == sorted((*SOURCES, "selkie/extra.h"))
    os.utime(source_tree / SOURCES[0], (123, 123))
    assert stage.pack_tarball_bytes(**options) == (manifest, data)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        assert archive.getnames() == [f"payload/{name}" for name in manifest]
        for name, member in zip(manifest, archive.getmembers(), strict=True):
            assert member.isfile() and member.mode == 0o600
            assert member.mtime == member.uid == member.gid == 0
            assert archive.extractfile(member).read() == (source_tree / name).read_bytes()
    with pytest.raises(ValueError):
        stage.pack_tarball_bytes(repo_root=source_tree, prefix="../outside")


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="standalone staging requires Linux tmpfs")
def test_standalone_cert_import_from_default_archive():
    files, data = stage.pack_tarball_bytes()
    assert "selkie/tables/apple9.json" in files
    assert "selkie/tables/apple10_cpu_ane.json" in files
    assert "selkie/tables/apple10.json" not in files
    with tempfile.TemporaryDirectory(dir=nvcc.ram_cache_root("test_archive")) as stage_dir:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            archive.extractall(stage_dir, filter="data")
        subprocess.run([sys.executable, "-B", "-m", CERT_MODULE, "--help"], cwd=stage_dir,
                       env=dict(os.environ, PYTHONPATH=stage_dir), check=True, timeout=30)


@pytest.mark.parametrize("tag", ["", "../bad", "a/b", "two words", "bad;exit", "bad\n"])
def test_remote_tag_rejects_unsafe_input(tag):
    with pytest.raises(ValueError):
        stage.remote_dest_for_tag(tag)


@pytest.mark.parametrize("path", ["/tmp/stage", "/dev/shm", "/dev/shm/../escape", "/dev/shm_fake/x"])
def test_stage_and_output_must_stay_in_ram(path):
    with pytest.raises(ValueError):
        stage.build_remote_exec_script(path)
    with pytest.raises(ValueError):
        stage.build_remote_exec_script(stage.remote_dest_for_tag("check"), out_path=path)


def test_remote_script_keeps_private_caches_and_cleans_only_the_stage():
    dest = stage.remote_dest_for_tag("check")
    assert Path(dest).parent == Path("/dev/shm") and dest.endswith("check")
    out = "/dev/shm/receipt.json"
    args = ("--label", "a b; literal")
    script = stage.build_remote_exec_script(dest, mode="dry_run", out_path=out,
                                            extra_args=args, cleanup_stage=True)
    assert "umask 077" in script and "tmpfs" in script
    assert "trap cleanup EXIT" in script and f"rm -rf -- {dest}" in script
    default = stage.build_remote_exec_script(dest)
    assert "rm -rf" not in default and "--mode live" in default
    lines = script.splitlines()
    exports = dict(line.removeprefix("export ").split("=", 1) for line in lines if line.startswith("export "))
    assert exports["PYTHONDONTWRITEBYTECODE"] == "1"
    assert exports["TORCHINDUCTOR_FX_GRAPH_CACHE"] == exports["TORCHINDUCTOR_AUTOGRAD_CACHE"] == "0"
    cache = Path("/dev/shm/.selkie_cache")
    assert Path(exports["SELKIE_CUDA_CACHE_ROOT"]) == cache
    private = shlex.split(next(line for line in lines if line.startswith("chmod 700 ")))[2:]
    assert str(cache) in private
    for key in CACHE_VARS:
        assert cache in Path(exports[key]).parents and exports[key] in private
    assert shlex.split(lines[-1]) == [
        "python3", "-B", "-m", CERT_MODULE, "--mode", "dry_run", "--out", out, *args,
    ]


@pytest.fixture
def transport(monkeypatch):
    # Intercept the process boundary even if a transport switches subprocess helpers.
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    return run


@pytest.mark.parametrize("stream", [stage.stream_remote, stage.stream_colab])
@pytest.mark.parametrize("options", [dict(dest="/tmp/stage"), dict(require_tmpfs=False),
                                     dict(dest="/dev/shm/custom"), dict(clean=False),
                                     dict(extras=("workers/job.py",))])
def test_stage_refuses_unsafe_stream_before_transport(stream, options, source_tree, transport):
    with pytest.raises(ValueError):
        stream("offline", tag="check", repo_root=source_tree, **options)
    transport.assert_not_called()


def test_mock_remote_stream_carries_only_archive_on_stdin(source_tree, transport, monkeypatch):
    monkeypatch.setenv("SELKIE_REMOTE_SHELL", "remote")
    manifest, data = stage.pack_tarball_bytes(source_tree, extras=["selkie/extra.h"])
    assert stage.stream_remote("offline", tag="check", repo_root=source_tree,
                            extras=["selkie/extra.h"]) == (manifest, len(data))
    transport.assert_called_once()
    args, kwargs = transport.call_args
    command, = args
    assert command[0] == "remote" and command[-2] == "offline"
    assert kwargs["input"] == data and kwargs["check"] is True
    dest, expected = shlex.split(command[-1])[-2:]
    assert dest == stage.remote_dest_for_tag("check") and json.loads(expected) == manifest
    assert "tmpfs" in command[-1] and "0o700" in command[-1]


@pytest.mark.parametrize("fail_upload", [False, True])
def test_mock_colab_stream_cleans_up_even_on_failure(source_tree, transport, fail_upload, monkeypatch):
    manifest, data = stage.pack_tarball_bytes(source_tree)
    archive = io.BytesIO()
    archive.name = "/dev/shm/mock_upload.tgz"
    monkeypatch.setattr(stage.tempfile, "NamedTemporaryFile", Mock(return_value=archive))
    remote = []
    scripts = []

    def record(command, **kwargs):
        assert kwargs["check"] is True
        assert command[0] == "colab" and command[2:4] == ["-s", "offline"]
        if command[1] == "upload":
            assert command[-2] == archive.name and archive.getvalue() == data
            assert Path(command[-1]).parent == Path("/dev/shm")
            remote.append(command[-1])
            if fail_upload:
                raise subprocess.CalledProcessError(1, command)
        else:
            assert command[1] == "exec"
            scripts.append(kwargs["input"])
            assert "source selkie" not in scripts[-1] and CERT_MODULE not in scripts[-1]

    transport.side_effect = record
    options = dict(tag="check", repo_root=source_tree)
    if fail_upload:
        with pytest.raises(subprocess.CalledProcessError):
            stage.stream_colab("offline", **options)
    else:
        assert stage.stream_colab("offline", **options) == (manifest, len(data))
        assert stage.remote_dest_for_tag("check") in scripts[1] and "overlay" not in scripts[1]
    assert archive.closed and len(remote) == 1 and "tmpfs" in scripts[0]
    assert remote[0] in scripts[-1] and "unlink" in scripts[-1]


@pytest.mark.parametrize("overrides", [
    {"missing": WorkWindow("missing", 0, 1, 1)}, {"rows": None}, {"rows": object()},
    {"rows": replace(SPARSE, op_id="other")}, {"rows": replace(SPARSE, lo=1)},
    {"rows": replace(SPARSE, hi=8)}, {"rows": CONTIGUOUS},
])
def test_invalid_override_rejected_before_node_creation(monkeypatch, overrides):
    from .test_execution_plan import _build, _epoch, _launch

    plan = _build(_epoch(0, replace(_launch("rows"), work_window=SPARSE)))
    monkeypatch.setattr(graph, "CudaGraphNode", Mock(side_effect=AssertionError("premature lowering")))
    with pytest.raises(ValueError):
        graph.build_cuda_graph_plan(plan, causal_windows=overrides)


@pytest.mark.parametrize("override", [False, True])
def test_fill_guard_fails_closed(override):
    from selkie.lower.execution_plan import FillNode
    from .test_execution_plan import STATE, _build, _epoch

    fill = FillNode("rows", STATE, 0, 256, work_window=None if override else SPARSE)
    tape = _build(_epoch(0, fill))
    with pytest.raises(ValueError, match="MEMSET/FillNode"):
        graph.build_cuda_graph_plan(tape, causal_windows={"rows": SPARSE} if override else None)


@pytest.mark.parametrize("arch,width,expected", [("sm75", 16, 0), ("sm80", 16, 4096),
                                                ("sm90", 16, 4096), ("sm90", 33, 0)])
def test_static_only_guard_memory(arch, width, expected):
    node = graph.build_causal_zero_fill_plan(CONTIGUOUS, arch=arch, bucket_m=8, row_bytes=width).nodes[1]
    assert node.shared_bytes == node.causal_guard.shared_bytes == expected
    driver = object.__new__(graph.LiveCudaGraphDriver)
    driver._handle, driver._call = None, Mock()
    binding = graph.CudaKernelBinding(node.grid, node.threads, expected, lambda *_: (1, ()), Mock(),
                                      copy_kind=node.causal_guard.copy_kind)
    driver.add_kernel_node(node, binding)
    assert driver._call.call_args.args[-2] == 0


@pytest.mark.parametrize("fault", [None, "missing", "corrupt", "wipe"])
def test_live_causal_graph_bindings_with_mock_device(monkeypatch, fault):
    # Exercise the real graph session and bindings, replacing only native calls.
    from unittest.mock import MagicMock

    address = Mock(side_effect=lambda i: 0 if fault == "missing" else 100 + i)
    lib = SimpleNamespace(selkie_causal_kernel_address=address)
    monkeypatch.setattr(live_cert, "compile_cuda_library", lambda *_: lib)
    monkeypatch.setattr(graph, "compile_cuda_library", lambda *_: MagicMock())
    monkeypatch.setattr(probe, "cuda_available", lambda: True)
    calls = []
    memory = {}

    def native(driver, method, *args):
        calls.append(method)
        if method == "session_create":
            driver._handle = ct.c_void_p(42)
        elif method == "transfer":
            _, slot, ptr, size, upload = args
            if upload:
                memory[slot] = np.frombuffer(ct.string_at(ptr, size), np.uint8).copy()
            else:
                ct.memmove(ptr, memory[slot].ctypes.data, size)
        elif method == "slot_pointer":
            args[-1]._obj.value = 1000 + args[1]
        elif method == "add_bound_kernel":
            _, fn, params, *dims = args
            assert dims[-2] == 0
            assert [ct.c_void_p.from_address(p).value for p in params[:2]] == [1000, 1001]
            m, width, lo, hi = [ct.c_uint32.from_address(p).value for p in params[2:6]]
            mask = ct.c_uint64.from_address(params[6]).value
            assert fn == {4112: 102, 64: 101, 37: 100}[width]
            for row in range(m):
                part = slice(row * width, (row + 1) * width)
                memory[1][part] = memory[0][part] if lo <= row < hi and mask >> row & 1 else 0
            if fault == "corrupt":
                memory[1][0] ^= 1

    def wipe(driver):
        calls.append("wipe")
        memory.clear()
        return int(fault == "wipe"), 0

    monkeypatch.setattr(graph.LiveCudaGraphDriver, "_call", native)
    monkeypatch.setattr(graph.LiveCudaGraphDriver, "wipe_and_verify", wipe)
    if fault:
        with pytest.raises(RuntimeError, match="missing kernel|wrong device bytes|wipe failure"):
            live_cert._causal("sm90", True)
        assert calls.count("wipe") == int(fault != "missing")
    else:
        rows = live_cert._causal("sm90", True)["targets"]["sm90"]
        assert all(r["wipe_passed"] for r in rows.values())
        assert calls.count("launch") == calls.count("add_bound_kernel") == calls.count("wipe") == 3
    assert not memory


@pytest.mark.parametrize("where", ["row", "container"])
@pytest.mark.parametrize("flush", [None, 0, 2048])
def test_passive_cupti_after_evidence_merge(where, flush):
    activity = dict(name="proj", gpu_us=1, launch_limiter_pct=45)
    payload = {"activities": [activity]}
    evidence = activity if where == "row" else payload
    evidence.update(capture_mode="cold_flushed_micro", cache_control="all", per_iter_flush=True)
    if flush is not None:
        evidence["flush_bytes"] = flush
    row, = capture.parse_cupti_records(payload, manifest={"proj": METADATA})
    assert row.capture_mode == ("cold_flushed_micro" if flush else "hot_isolated_invalid")
    assert row.per_iter_flush is bool(flush)
    assert row.flush_bytes == (flush or 0)
    assert row.launch_limiter_pct is row.mmu_limiter_pct is None
    assert row.expected_ops == METADATA["expected_ops"]


@pytest.mark.parametrize("where", ["row", "metrics"])
@pytest.mark.parametrize("bad", [None, "", {"oops": 4}, {"value": None}, 1.2, True, [], -1])
def test_malformed_explicit_metadata_never_uses_manifest(bad, where):
    row = dict(name="proj", gpu_us=1, metrics={})
    (row if where == "row" else row["metrics"])["expected_ops"] = bad
    with pytest.raises(ValueError):
        capture.parse_cupti_records([row], manifest={"proj": METADATA})


@pytest.mark.parametrize("message", [
    "illegal memory access sm89", "illegal instruction not supported", "device-side assert sm90",
    "out of memory for scale tensor", "unspecified launch failure", "misaligned address",
    "CUDA driver error sm_89", "CUBLAS_STATUS_INVALID_VALUE", "scaled_mm failed", "Ada", "Hopper",
])
def test_fp8_runtime_errors_are_never_capability_skips(message):
    error = RuntimeError(message)
    assert not probe._unsupported_precision(error)
    torch = SimpleNamespace(ones=Mock(), float32=1, float16=2, bfloat16=3,
                            _scaled_mm=Mock(side_effect=error))
    with pytest.raises(RuntimeError) as caught:
        probe._make_fp8_op(torch)(1, 2)
    assert caught.value is error
    assert torch._scaled_mm.call_count == 1


def test_fp8_all_skipped_fails_on_ada():
    rows = [dict(dtype="fp8", supported=False, m=16, n=16, k=32, reason="not supported")]
    with pytest.raises(RuntimeError, match="fp8_unavailable"):
        cert_probe._fp8_summary(dict(device=dict(sm=[8, 9]), precision_cliff=dict(rows=rows)))


@pytest.mark.parametrize("dest", ["/dev/shm/other", "/dev/shm/selkie_cuda_", "/dev/shm/.selkie_cache",
                                  "/dev/shm/selkie_cuda_nested/more", "/dev/shm/selkie_cuda_" + "a"*65])
def test_refuse_nonstage_cleanup(dest):
    with pytest.raises(ValueError):
        stage.build_remote_exec_script(dest, cleanup_stage=True)


def test_cleanup_requires_marker_and_external_output():
    dest = stage.remote_dest_for_tag("guard")
    for path in (dest, dest + "/sub/summary.json"):
        with pytest.raises(ValueError):
            stage.build_remote_exec_script(dest, cleanup_stage=True, out_path=path)
    script = stage.build_remote_exec_script(dest, cleanup_stage=True)
    check = "[[ -f .selkie_cuda_stage_marker && -O .selkie_cuda_stage_marker && ! -L .selkie_cuda_stage_marker ]]"
    assert script.index(check) < script.index("trap cleanup EXIT")


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires Linux tmpfs")
def test_local_atomic_extraction_refuses_unmarked_stages_and_manifest_drift(source_tree):
    files, data = stage.pack_tarball_bytes(source_tree)
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="selkie_cuda_unit_") as directory:
        dest = Path(directory)
        marker = dest / ".selkie_cuda_stage_marker"
        command = stage._stage_command("unit", directory, True, True)

        def extract(manifest):
            return subprocess.run([*command, json.dumps(manifest)], input=data, capture_output=True)

        assert b"unmarked" in extract(files).stderr
        sentinel = dest / "sentinel"
        sentinel.write_text("selkie_cuda_cute_stage_v1\n")
        marker.symlink_to(sentinel)
        assert b"unmarked" in extract(files).stderr
        script = stage.build_remote_exec_script(directory, cleanup_stage=True)
        assert subprocess.run(["bash"], input=script, text=True).returncode != 0
        assert sentinel.is_file()
        marker.unlink()
        sentinel.unlink()
        dest.rmdir()
        assert extract(files).returncode == 0
        assert stat.S_IMODE(marker.stat().st_mode) == 0o600
        assert marker.read_bytes() == b"selkie_cuda_cute_stage_v1\n"
        sentinel.touch()
        assert b"Invalid archive member" in extract(files[1:]).stderr
        assert b"expected manifest" in extract(files + ["selkie/missing.py"]).stderr
        assert sentinel.exists()
        assert extract(files).returncode == 0
        assert {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} == {
            *files, marker.name}


def test_live_receipts_require_tmpfs_before_hardware_or_writes(tmp_path, monkeypatch):
    assert live_cert._receipt_path(None, False) == Path("summary.json")
    monkeypatch.setattr(live_cert, "_hardware", Mock(side_effect=AssertionError("unexpected hardware")))
    with pytest.raises(ValueError):
        live_cert.main(["--mode", "live", "--out", str(tmp_path / "nested/file")])
    assert not (tmp_path / "nested").exists()
    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        root = Path(directory)
        monkeypatch.setenv("SELKIE_CUDA_CACHE_ROOT", directory)
        out = live_cert._receipt_path(None, True)
        assert out == root / "receipts/summary.json"
        live_cert._write(out, {"mode": "live"})
        assert json.loads(out.read_text()) == {"mode": "live"}
        (root / "link").symlink_to(out.parent)
        (root / "file").symlink_to(out)
        for path in (root / "link/log.json", root / "file", root / "../x"):
            with pytest.raises(ValueError):
                live_cert._receipt_path(path, True)
        monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "device ext4 123")
        with pytest.raises(ValueError, match="tmpfs"):
            live_cert._write(root / "nested/file", {"mode": "live"})
        assert not (root / "nested").exists()


@pytest.mark.parametrize("delta", [0, 4096])
def test_native_vram_baseline(monkeypatch, delta):
    def info(free, total):
        total._obj.value = 16384
        free._obj.value = next(readings)
        return 0

    readings = iter([8192, 8192 - delta])
    query = Mock(side_effect=info)
    monkeypatch.setattr(live_cert.ct, "CDLL", lambda *_: SimpleNamespace(cuMemGetInfo_v2=query))
    cuda = SimpleNamespace(synchronize=Mock(), memory_allocated=lambda: 1024)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    driver = graph.MockCudaGraphDriver()
    driver.indices = {}
    monkeypatch.setattr(live_cert, "LiveCudaGraphDriver", lambda arch: driver)
    result = live_cert._capture(live_cert._wipe, "sm89", True)
    assert result["scope"] == "graph_episodes_and_vram_delta", result
    assert result["native_vram_delta_bytes"] == delta and result["torch_memory_delta_bytes"] == 0
    assert query.call_count == 2
    assert result["verdict"] == ("✗" if delta else "✓")


@pytest.mark.parametrize("path", ["fast", "scaled"])
def test_precision_probe_failure_wipes_storage_and_synchronizes(monkeypatch, path):
    # Model dispatch outputs, including an alias and an allocation made just
    # before a failure. The registry must retain both distinct storages.
    modes = []

    class Mode:
        def __enter__(self):
            modes.append(self)

        def __exit__(self, *args):
            modes.pop()

    class Tensor:
        is_cuda = True

        def __init__(self, ptr):
            self.ptr = ptr

        def untyped_storage(self):
            return SimpleNamespace(data_ptr=lambda: self.ptr)

        def to(self, dtype):
            return allocate(2)

        def t(self):
            return self

    def leaves(obj):
        if isinstance(obj, (list, tuple)):
            return [item for child in obj for item in leaves(child)]
        return [obj]

    def allocate(ptr):
        return modes[-1].__torch_dispatch__(lambda: Tensor(ptr), ())

    def fail(*args, **kwargs):
        allocate(2)
        raise RuntimeError("illegal memory access")

    cuda = SimpleNamespace(Stream=Mock(), stream=Mock(return_value=nullcontext()), manual_seed=Mock(),
                           synchronize=Mock())
    torch = SimpleNamespace(Tensor=Tensor, inference_mode=nullcontext, float8_e4m3fn=8,
                            float16=16, bfloat16=17, float32=32, _scaled_mm=fail,
                            ones=lambda *a, **kw: allocate(1), cuda=cuda, autocast=lambda *a, **kw: nullcontext(),
                            random=SimpleNamespace(fork_rng=lambda **kw: nullcontext()))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.utils._python_dispatch", SimpleNamespace(TorchDispatchMode=Mode))
    monkeypatch.setitem(sys.modules, "torch.utils._pytree", SimpleNamespace(tree_leaves=leaves))
    wipe = Mock()
    monkeypatch.setattr(probe, "wipe_cuda_buffers", wipe)
    monkeypatch.setattr(probe, "_toolchain", lambda _: (0, ("nvcc", "sm89", (12, 4), "output")))
    monkeypatch.setattr(probe, "_identity", lambda *_: {})
    monkeypatch.setattr(probe, "Bench", Mock())
    monkeypatch.setattr(probe, "compile_cuda", lambda *_: ())
    monkeypatch.setattr(probe, "alu_probe", lambda *_: allocate(1))
    monkeypatch.setattr(probe, "_precision_cliff", fail)
    with pytest.raises(RuntimeError, match="illegal memory"):
        if path == "fast":
            cert_probe._fast_precision("sm89")
        else:
            cert_probe._scaled_mm_check(dict(device=dict(sm=[8, 9])))
    assert sorted(x.ptr for x in wipe.call_args.args) == [1, 2]
    cuda.synchronize.assert_called_once_with()


def test_counter_capture_preserves_device_id_in_extra_vendor_metrics():
    cupti_rows = capture.parse_cupti_records([
        dict(name="k0", gpu_us=12.0, deviceId=0),
        dict(name="k1", gpu_us=15.0, device_id="2"),
    ])
    assert dict(cupti_rows[0].extra_vendor_metrics) == {"device_id": 0.0}
    assert dict(cupti_rows[1].extra_vendor_metrics) == {"device_id": 2.0}
    ncu_csv = (
        "Device,ID,Kernel Name,Metric Name,Metric Value\n"
        "0,1,gemm,gpu__time_duration.sum,1000\n"
        "1,1,gemm,gpu__time_duration.sum,2000\n"
    )
    ncu_rows = capture.parse_ncu_csv(ncu_csv)
    assert [dict(r.extra_vendor_metrics) for r in ncu_rows] == [{"device_id": 0.0}, {"device_id": 1.0}]
    named_dev, = capture.parse_ncu_csv("Device,Kernel Name,gpu_us\nNVIDIA L4,gemm,10\n")
    assert named_dev.extra_vendor_metrics == ()
    with pytest.raises(ValueError, match="deviceId"):
        capture.parse_cupti_records([dict(name="k", gpu_us=10.0, deviceId="bad")])
