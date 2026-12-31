"""CPU interpretation, offline Mosaic export and isolated TPU certification."""
import io
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from selkie.backends.tpu_pallas import counter_capture as capture
from selkie.backends.tpu_pallas import stage_remote as stage
from selkie.backends.tpu_pallas.causal_slice_lower import guarded_copy, lower_pallas_work_window
from selkie.backends.tpu_pallas.emit import KERNELS, emit
from selkie.backends.tpu_pallas.kernels.primitives import audit_mosaic_jaxpr, lower_to_tpu_mlir
from selkie.backends.tpu_pallas.kernels.w8a8_dense import w8a8_dense
from selkie.contracts import OrderPolicy
from selkie.dsl import AttentionTileContract, BatchTopology, MoeRoutingContract, SyncContract, WorkWindow
from selkie.lower.physical_ir import LaunchPolicy
from selkie.lower.tpu_ir import TpuKernelLaunch
from selkie.lower.tpu_schedule import TpuSchedule


def _launch(family="w8a8_dense", split_k=1, policy=LaunchPolicy()):
    schedule = TpuSchedule(family, 8, 128, 256, 2, split_k, 16 << 20, "int32",
                           "two_stage" if split_k > 1 else "ordered", ("compute",))
    return TpuKernelLaunch(family, ("projection",), (1,), ("parallel",), schedule, 1 << 20,
                           (), OrderPolicy.EXACT, policy)


@pytest.mark.parametrize("arch,split_k", (("v5e", 1), ("v5e", 2), ("v6e", 1), ("v6e", 2), ("v6e", 4)))
@pytest.mark.parametrize("mode", ("codes", "scaled", "fused"))
@pytest.mark.parametrize("rows,tn,tk", ((8, 128, 256), (24, 256, 128)))
def test_dense_tiles_and_split_reduction(arch, split_k, mode, rows, tn, tk):
    # Non-square panels and partial K tiles exercise both K padding and reduction.
    m, n, k = 9, 139, 1153
    rng = np.random.default_rng(72)
    x = rng.integers(-128, 128, (m, k), np.int8)
    w = rng.integers(-128, 128, (n, k), np.int8)
    x[0] = w[0] = -128
    x[0, -1] = w[0, -1] = -127
    sx = rng.uniform(.01, .2, m).astype(np.float32)
    sw = rng.uniform(.01, .2, n).astype(np.float32)
    args = (x, w)
    if mode == "fused":
        # Only the last partition has the row maximum. Per-split scales differ.
        x = (x // 4).astype(np.float32)
        x[:, -1] = 127.
        sx = np.ones(m, np.float32)
        args = (x, w, None, sw)
    elif mode == "scaled":
        args = (x, w, sx, sw)
    expected = x.astype(np.int32) @ w.astype(np.int32).T
    call = partial(w8a8_dense, arch=arch, tile_m=rows, tile_n=tn, tile_k=tk, split_k=split_k)
    report = audit_mosaic_jaxpr(call, *args)
    assert report["launches"] == 1
    footprint = 2*(rows*tk + tk*tn + 4*rows*tn) + 4*rows*tn
    if split_k == 1 and mode != "codes":
        footprint += 2*4*8*tn
        if mode == "scaled":
            footprint += 2*4*rows*128
        else:
            kp = k + (-k % tk)
            footprint += 2*rows*(4*kp - tk) + rows*(kp + 4*128)
    assert report["vmem_bytes"] == footprint
    assert "@tpu_custom_call" in lower_to_tpu_mlir(call, *args, tpu_arch=arch)
    with pytest.raises(ValueError, match="VMEM"):
        call(*args, interpret=True, vmem_budget=footprint - 1)
    actual = call(*args, interpret=True, vmem_budget=footprint)
    if mode == "codes":
        assert actual.dtype == np.int32 and expected[0, 0] > 2**24 and expected[0, 0] % 2
        np.testing.assert_array_equal(actual, expected)
    else:
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected.astype(np.float32) * (sx[:, None] * sw),
                                   rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("key,value", (
    ("tile_m", 0), ("tile_m", 4), ("tile_m", 8.), ("tile_n", 129), ("tile_n", True),
    ("tile_n", -128), ("tile_k", 128.), ("tile_k", 8), ("tile_k", 0),
    ("split_k", False), ("split_k", -1), ("split_k", 0), ("split_k", 2.),
))
def test_dense_rejects_invalid_tiles(key, value):
    x = np.ones((3, 9), np.int8)
    with pytest.raises(ValueError):
        w8a8_dense(x, x, interpret=True, **{key: value})


@pytest.mark.parametrize("arch,split_k", (("v5e", 2), ("v6e", 4)))
def test_emit_dense_options(arch, split_k):
    launch = _launch(split_k=split_k, policy=LaunchPolicy(batch=BatchTopology(2)))
    options = dict(tile_m=8, tile_n=128, tile_k=256, split_k=split_k, vmem_budget=1 << 20)
    call = emit(launch, arch=arch, interpret=True)
    assert call.keywords == dict(arch=arch, interpret=True, **options)
    assert emit(launch, arch=arch, **options).keywords["split_k"] == split_k
    # The other partitions consist entirely of padding.
    x = np.ones((2, 5), np.int8)
    np.testing.assert_array_equal(call(x, x), np.full((2, 2), 5, np.int32))
    for key, value in options.items():
        with pytest.raises(ValueError, match=key):
            emit(launch, arch=arch, **{key: value*2})


_TREE = (-1, 0, 0, 2)
_BATCH = BatchTopology(2, 4, parents_per_stream=(_TREE, _TREE))
_FLASH = AttentionTileContract("attend", 8, 1)
_ROUTE = MoeRoutingContract("route", 8, 2)


@pytest.mark.parametrize("family", ("verify_delta", "commit_delta"))
def test_emit_uniform_trees(family):
    launch = _launch(family, policy=LaunchPolicy(batch=_BATCH))
    assert emit(launch).keywords["parents"] == _TREE
    assert emit(launch, parents=_TREE).keywords["parents"] == _TREE
    with pytest.raises(ValueError, match="parents"):
        emit(launch, parents=(-1, 0, 1, 2))


def test_emit_compatible_policies():
    assert emit(_launch("flash_attn_fp8_kv", policy=LaunchPolicy(attention=_FLASH)))
    assert emit(_launch("ragged_gmm_moe", policy=LaunchPolicy(routing=_ROUTE)))


@pytest.mark.parametrize("launch", (
    _launch(split_k=8),
    _launch("flash_attn_fp8_kv", split_k=2),
    replace(_launch(), family="verify_delta"),
    replace(_launch(), vmem_bytes=0),
    replace(_launch(), vmem_bytes=16 << 20),
    _launch(policy=LaunchPolicy(waits=(SyncContract("wait", "barrier_device", ("a",), ("b",)),))),
    _launch(policy=LaunchPolicy(pdl_trigger=True)),
    _launch(policy=LaunchPolicy(batch=BatchTopology(prefix_mode="shared_prefix_ro"))),
    _launch(policy=LaunchPolicy(batch=BatchTopology(heterogeneous_pos=True))),
    _launch(policy=LaunchPolicy(batch=_BATCH)),
    _launch("verify_delta", policy=LaunchPolicy(batch=replace(
        _BATCH, parents_per_stream=(_TREE, (-1, 0, 1, 2))))),
    _launch(policy=LaunchPolicy(attention=_FLASH)),
    _launch("flash_attn_fp8_kv", policy=LaunchPolicy(attention=replace(_FLASH, kv_splits=2))),
    _launch("flash_attn_fp8_kv", policy=LaunchPolicy(attention=replace(
        _FLASH, sram_alias_kv=True, sram_bytes=128))),
    _launch(policy=LaunchPolicy(routing=_ROUTE)),
))
def test_emit_rejects_unsupported_launches(launch):
    with pytest.raises(ValueError):
        emit(launch)


def test_emit_rejects_architecture_specific_split():
    with pytest.raises(ValueError, match="split_k"):
        emit(_launch(split_k=4), arch="v5e")


@pytest.mark.parametrize("arch", ("v5e", "v6e"))
@pytest.mark.parametrize("tile_m", (8, 16, 24, 32, 40, 64, 128, 256))
def test_guarded_dma_holes_and_inactive_scratch(arch, tile_m):
    bucket = 3*tile_m - 1
    visible = (1, tile_m - 1, 2*tile_m, bucket - 1)
    mask = sum(1 << row for row in visible)
    experts = (0, 31, 32)
    window = lower_pallas_work_window(WorkWindow("copy", 1, bucket, mask),
                                      arch=arch, bucket_m=bucket, tile_m=tile_m,
                                      experts=34, expert_mask=sum(1 << e for e in experts))
    meta = window.scalar_operand()
    src = np.full((*window.grid, tile_m, 128), -7, np.int32)
    expected = np.zeros_like(src)
    for row in visible:
        for expert in experts:
            owner = row // tile_m, expert, row % tile_m
            src[owner] = expected[owner] = 1 + 100*row + expert
    fn = partial(guarded_copy, window)
    report = audit_mosaic_jaxpr(fn, meta, src)
    assert report["launches"] == 1 and report["vmem_bytes"] > 0
    assert "@tpu_custom_call" in lower_to_tpu_mlir(fn, meta, src, tpu_arch=arch)
    run = jax.jit(partial(fn, interpret=True))
    np.testing.assert_array_equal(run(meta, src), expected)
    # Reuse the same executable with all expert bits cleared at runtime.
    meta[2:4] = 0
    np.testing.assert_array_equal(run(meta, src), np.zeros_like(src))
    rows = np.arange(3*tile_m, dtype=np.int32)
    expected_rows = np.isin(rows, visible)
    np.testing.assert_array_equal(jax.jit(jax.vmap(window.row_active, (None, 0)))(meta, rows),
                                  expected_rows)
    np.testing.assert_array_equal([window.row_active(meta, row) for row in rows], expected_rows)


def test_guarded_dma_requires_aligned_tiles():
    with pytest.raises(ValueError):
        lower_pallas_work_window(WorkWindow("copy", 0, 1, 1), arch="v6e", bucket_m=128, tile_m=12)


@pytest.mark.parametrize("enabled", [False, True])
def test_verify_zero_u64_unsigned_bits(enabled):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.wipe import verify_zero_u64

    with jax.enable_x64(enabled):
        types = [np.bool_, np.int8, np.uint8, jax.numpy.bfloat16, np.float32]
        if enabled:
            types.append(np.float64)
        for dtype in types:
            words = np.dtype(f"u{np.dtype(dtype).itemsize}")
            cases = [[], [0], [1, 2]]
            if dtype in (jax.numpy.bfloat16, np.float32, np.float64):
                cases.extend([[-0.], [np.nan], [-0., np.inf]])
            for values in cases:
                array = np.array(values, dtype=dtype)
                expected = int(np.bitwise_or.reduce(array.view(words), initial=0))
                assert verify_zero_u64(array) == expected
                assert verify_zero_u64(jax.device_put(array)) == expected
    for data in (bytearray(), bytearray([1, 4, 64])):
        assert verify_zero_u64(data) == verify_zero_u64(memoryview(data)) == sum(data)


def test_wipe_receipt_alias_and_failure(monkeypatch):
    jax = pytest.importorskip("jax")
    from selkie.backends.tpu_pallas import wipe

    with jax.enable_x64():
        array = jax.numpy.array([-0., np.nan], dtype=np.float64)
    assert wipe.verify_zero_u64(array) & (1 << 63)
    host = bytearray([255] * 3)
    executor = wipe.TpuEpisodeWiper([array, array], host_buffers=(host, host))
    assert executor.last_wipe_receipt is None
    executor.wipe()
    assert executor.last_wipe_receipt == dict(
        passed=True, pointer_verified=True, verify_zero_u64=0, buffers_wiped=1, bytes_wiped=16,
        host_buffers_wiped=1, host_bytes_wiped=3)
    assert array.is_deleted() and not any(host)
    executor.own(jax.numpy.ones(4))
    monkeypatch.setattr(wipe, "verify_zero_u64", lambda value: 8)
    with pytest.raises(RuntimeError, match="nonzero bytes"):
        executor.wipe()
    assert executor.last_wipe_receipt["verify_zero_u64"] == 8
    assert executor.quarantined and not executor.last_wipe_receipt["passed"]
    with pytest.raises(RuntimeError, match="quarantined"):
        executor.wipe()

    def fault():
        raise RuntimeError("fence")

    failed = wipe.TpuEpisodeWiper(fence=fault)
    with pytest.raises(RuntimeError, match="fence"):
        failed.wipe()
    assert failed.last_wipe_receipt == dict(
        passed=False, pointer_verified=False, verify_zero_u64=0, buffers_wiped=0, bytes_wiped=0,
        host_buffers_wiped=0, host_bytes_wiped=0)
    assert failed.quarantined


def _varint(n):
    return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + _varint(n >> 7)


def _field(n, value):
    if isinstance(value, int):
        return _varint(8*n) + _varint(value)
    if isinstance(value, float):
        return _varint(8*n + 1) + struct.pack("<d", value)
    if isinstance(value, str):
        value = value.encode()
    return _varint(8*n + 2) + _varint(len(value)) + value


def _synthetic_xspace():
    def meta(key, name, extra=b""):
        return _field(1, key) + _field(2, _field(1, key) + _field(2, name) + extra)

    stats = (("hbm_bytes_read", 3, 123), ("mxu_utilization_pct", 2, 48.5),
             ("category", 7, 10), ("hbm_bytes_written", 4, 45), ("label", 5, "abc"),
             ("payload", 6, b"xyz"))
    entries = b"".join(_field(5, meta(i, name)) for i, (name, _, _) in enumerate(stats, 1))
    values = b"".join(_field(4, _field(1, i) + _field(wire, value))
                      for i, (_, wire, value) in enumerate(stats, 1))
    event = _field(1, 311) + _field(3, 2_500_000) + _field(5, 3) + values
    line = _field(2, "XLA") + _field(4, event)
    metadata = _field(4, meta(311, "multiply")) + entries + _field(5, meta(10, "mxu"))
    body = _field(3, line) + metadata
    return b"".join(_field(1, _field(2, name) + body)
                    for name in ("/host:CPU", "/device:TPU:0"))


def test_decode_xspace_metadata_numbers_and_wire_validation():
    payload = capture.decode_xspace_pb(_synthetic_xspace())
    record, = capture.parse_xprof_trace(payload)
    assert record.op_name == "multiply" and record.kernel_family == "mxu"
    assert record.gpu_us == 2.5 and record.tensor_unit_pct == 48.5
    assert record.compulsory_read_bytes == 123 and record.compulsory_write_bytes == 45
    assert record.dispatch_count == 3
    with pytest.raises(ValueError, match="truncated"):
        capture.decode_xspace_pb(_synthetic_xspace()[:-1])
    with pytest.raises(ValueError, match="varint"):
        capture.decode_xspace_pb(b"\x80"*12)


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_capture_cpu_trace_and_failure_cleanup(monkeypatch):
    jax = pytest.importorskip("jax")
    if jax.default_backend() != "cpu":
        pytest.skip("CPU profiler only")
    with pytest.raises(ValueError, match="/dev/shm"):
        capture.capture_live_xprof_trace(lambda: None, trace_root="/tmp")

    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        calls = []
        inc = jax.jit(lambda x: x + 1)

        def call(x):
            calls.append(1)
            return inc(x)

        receipt = capture.capture_live_xprof_trace(call, jax.numpy.ones(8), trace_root=root)
        assert len(calls) == 4 and receipt["trace_dir_wiped"]
        assert receipt["xplane_bytes"] > 0 and receipt["xplane_files"] > 0
        assert receipt["planes"] and not receipt["tpu_plane_found"] and not receipt["records"]
        assert not list(Path(root).iterdir())

        def start_trace(directory):
            path = Path(directory)
            assert stat.S_IMODE(path.stat().st_mode) == 0o700
            (path / "synthetic.xplane.pb").write_bytes(_synthetic_xspace())

        stopped = []
        monkeypatch.setattr(jax.profiler, "start_trace", start_trace)
        monkeypatch.setattr(jax.profiler, "stop_trace", lambda: stopped.append(1))
        receipt = capture.capture_live_xprof_trace(lambda: None, trace_root=root)
        assert receipt["tpu_plane_found"] and len(receipt["records"]) == 1
        assert not list(Path(root).iterdir())

        def fail():
            raise RuntimeError("injected failure")

        with pytest.raises(RuntimeError, match="injected"):
            capture.capture_live_xprof_trace(fail, trace_root=root, warmup_iters=0)
        assert not list(Path(root).iterdir()) and len(stopped) == 2


def test_staging_allowlist_and_deterministic_archive(tmp_path, monkeypatch, capsys):
    package = tmp_path / "selkie"
    allowed = ["main.py", "src/sub.py", "tables/tpu_v5e.json", "tables/tpu_v6e.json"]
    rejected = ["new.py", "src/new.py", "tests/case.py", "src/tests/inner.py", ".hidden.py", ".private/model.py",
                "reviews/a.py", "docs/THEORY.md", "workers/a.py", "results/x.py",
                "Theory.py", "reviews.py", "workers.py", "results.py", "old_results.py",
                "past_reviews/a.py", "private_theory.py", "docs.md/model.py",
                "__pycache__/cached.py", "tables/cpu.json", "x_results.json", "README.md"]
    for rel in allowed + rejected:
        path = package / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel)
    (package / "link.py").symlink_to(package / "main.py")
    (package / "outside").symlink_to(tmp_path, target_is_directory=True)
    (tmp_path / "elsewhere.py").write_text("forbidden")
    (package / "borrowed.py").hardlink_to(tmp_path / "elsewhere.py")
    expected = ["selkie/" + name for name in allowed]
    monkeypatch.setattr(stage, "_EXPLICIT_ALLOWLIST", tuple(expected))
    assert stage.collect_selkie_allowlist(tmp_path) == expected
    files, data = stage.pack_selkie_tarball_bytes(tmp_path)
    assert files == expected and (files, data) == stage.pack_selkie_tarball_bytes(tmp_path)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        assert archive.getnames() == expected
        for member in archive:
            assert member.isreg() and member.uid == member.gid == member.mtime == 0
            assert archive.extractfile(member).read().decode() == member.name.removeprefix("selkie/")
    monkeypatch.setattr(stage, "_ROOT", tmp_path)
    stage.main(["list"])
    listing = capsys.readouterr().out
    assert all(name in listing for name in expected) and "files=4 bytes=" in listing
    out = tmp_path / "archive.tgz"
    stage.main(["pack", "--out", str(out)])
    assert out.read_bytes() == data
    for invalid in ("missing.py", "link.py", "borrowed.py", "src", "outside/elsewhere.py"):
        monkeypatch.setattr(stage, "_EXPLICIT_ALLOWLIST", ("selkie/" + invalid,))
        with pytest.raises(ValueError):
            stage.pack_selkie_tarball_bytes(tmp_path)


@pytest.mark.parametrize("transport", ["remote", "colab"])
def test_stage_dry_run_never_invokes_transport(transport, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected subprocess")

    monkeypatch.setattr(stage.subprocess, "run", forbidden)
    target = tmp_path / "summary.json"
    stage.main(["run", "example", "--tag", "probe", "--transport", transport,
                "--out-local", str(target), "--dry-run", "--quick", "--abba-iters", "7"])
    commands = capsys.readouterr().out
    for token in ("files=", "archive_bytes=", "0700", "tmpfs", "/dev/shm/.selkie_upload_",
                  "/selkie.tgz", "unlink ", "mv -Tn", "source /dev/shm/.colab_tpu.env",
                  "JAX_COMPILATION_CACHE_DIR=/dev/shm/.selkie_cache/jax", "PYTHONDONTWRITEBYTECODE=1",
                  "TPU_LOG_DIR=disabled", "XLA_FLAGS", "ram_paths.py", "trap abort INT TERM HUP",
                  "timeout --signal=TERM --kill-after=30 5400",
                  "python3 -B -m selkie.backends.tpu_pallas.live_cert --mode live --arch auto",
                  "/dev/shm/selkie_tpu_probe/summary.json", "--quick --abba-iters 7", "trap "):
        assert token in commands
    assert not target.exists()
    if transport == "colab":
        assert all(f"colab {op}" in commands for op in ("upload", "download", "exec"))
    else:
        assert "remote " in commands and "scp " in commands


@pytest.mark.parametrize("host,tag", [("-o", "probe"), ("host", "../../bad"), ("host", "bad;cmd")])
def test_stage_rejects_unsafe_target(host, tag):
    with pytest.raises(SystemExit):
        stage.main(["run", host, "--tag", tag, "--dry-run"])


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
@pytest.mark.parametrize("owned", [False, True])
def test_stage_failure_fetches_only_owned_receipt_before_cleanup(owned, tmp_path, monkeypatch):
    package = tmp_path / "selkie"
    package.mkdir()
    (package / "__init__.py").write_bytes(b"")
    monkeypatch.setattr(stage, "_ROOT", tmp_path)
    monkeypatch.setattr(stage, "_EXPLICIT_ALLOWLIST", ("selkie/__init__.py",))
    steps = []

    def record(command, *, input, **kwargs):
        if command[1] == "upload":
            archive = Path(command[-2])
            assert archive.is_file()
            steps.append(archive)
        elif command[1] == "download":
            steps.append("download")
        elif "live_cert" in input:
            steps.append("runner")
            raise RuntimeError("failed cert")
        elif "test -f " in input and "summary.json" in input:
            steps.append("verify")
            if not owned:
                raise RuntimeError("foreign run")
        elif "rm -rf" in input:
            steps.append("cleanup")

    monkeypatch.setattr(stage.subprocess, "run", record)
    with pytest.raises(RuntimeError, match="failed cert" if owned else "foreign run"):
        stage.main(["run", "example", "--tag", "probe", "--out-local", str(tmp_path / "receipt")])
    assert not steps[0].parent.exists()
    assert steps[1:] == ["runner", "verify"] + (["download"] if owned else []) + ["cleanup"]


@pytest.mark.parametrize("shape,weight", [
    ((0, 16), (12, 16)), ((8, 9), (4, 8)), ((8, 9), (0, 9)), ((8, 0), (1, 0)),
    ((1, 131072), (1, 131072)), ((8,), (4, 8)), ((8, 2), (4, 8, 2)),
])
def test_dense_split_invalid_shapes(shape, weight):
    with pytest.raises(ValueError):
        w8a8_dense(np.ones(shape, np.int8), np.ones(weight, np.int8), split_k=2, interpret=True)


def test_live_arch_and_fail_closed(monkeypatch):
    from selkie.backends.tpu_pallas.live_cert import _target
    from selkie.backends.tpu_pallas.probe_driver import _profile_for
    from types import SimpleNamespace

    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    for arch in ("v5e", "v6e"):
        device = SimpleNamespace(device_kind=f"TPU {arch[:2]} lite")
        monkeypatch.setattr(jax, "devices", lambda platform: [device])
        target = _target("auto", False)
        assert target["arch"] == arch and _profile_for(target).key.arch == arch
        assert target["native_fp8_mxu"] == (arch == "v6e")
        assert target["kernel_fp8_mode"] == "swar_e4m3fn_vpu"
        assert target["measured_hbm_mib"] is None and target["hbm_mib"] == target["nominal_hbm_mib"]
        device.memory_stats = lambda: dict(bytes_limit=15001 << 20)
        measured = _target("auto", False)
        assert measured["measured_hbm_mib"] == measured["hbm_mib"] == 15001
        assert measured["nominal_hbm_mib"] == target["hbm_mib"]
        with pytest.raises(ValueError, match="mismatched"):
            _target("v5e" if arch == "v6e" else "v6e", False)
    monkeypatch.setattr(jax, "devices", lambda platform: [])
    with pytest.raises(RuntimeError, match="single"):
        _target("auto", False)


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
@pytest.mark.parametrize("name", ("JAX_COMPILATION_CACHE_DIR", "XLA_CACHE_DIR", "TMPDIR", "TPU_LOG_DIR"))
def test_bad_cache_still_writes_failure_summary(name, monkeypatch):
    from selkie.backends.tpu_pallas.live_cert import main
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        out = Path(root) / "summary.json"
        monkeypatch.setenv(name, "/tmp")
        assert main(["--mode", "interpret", "--out", str(out)]) == 1
        report = json.loads(out.read_text())
        assert report["verdict"] == "✗" and name in report["failure_reasons"][0]


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
@pytest.mark.parametrize("arch", ("v5e", "v6e"))
def test_archive_end_to_end_cpu_certification(arch):
    from selkie.backends.tpu_pallas.probe_driver import ingest_stage1_receipt

    manifest, data = stage.pack_selkie_tarball_bytes(stage._ROOT)
    assert manifest == sorted(set(stage._EXPLICIT_ALLOWLIST))
    assert "selkie/backends/tpu_pallas/standalone/selkie/__init__.py" in manifest
    assert "selkie/backends/tpu_pallas/stage_remote.py" not in manifest
    assert all(p == "selkie/backends/__init__.py" or p.startswith("selkie/backends/tpu_pallas/")
               for p in manifest if p.startswith("selkie/backends/"))
    assert {p for p in manifest if p.startswith("selkie/tables/tpu_")} == {
        "selkie/tables/tpu_v5e.json", "selkie/tables/tpu_v6e.json"}
    assert not any("/tests/" in p or "/." in p for p in manifest)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        dest = Path(root)
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(dest, filter="data")
        cwd = dest / "selkie/backends/tpu_pallas/standalone"
        out = dest / "summary.json"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", JAX_PLATFORMS="cpu", JAX_ENABLE_X64="true",
                   PYTHONPATH="", TMPDIR=root, OPENBLAS_NUM_THREADS="1")
        before = set(Path("/tmp").iterdir())
        run = subprocess.run([sys.executable, "-B", "-m", "selkie.backends.tpu_pallas.live_cert",
                              "--mode", "interpret", "--quick", "--arch", arch, "--out", str(out),
                              "--abba-iters", "2", "--abba-warmup", "1"],
                             cwd=cwd, env=env, capture_output=True, text=True, timeout=240)
        assert not set(Path("/tmp").iterdir()) - before
        assert out.is_file(), run.stderr
        report = json.loads(out.read_text())
        assert run.returncode == 0 and "✓ Overall" in run.stdout, (run.stderr, report)
        assert report["verdict"] == "✓" and report["synthetic"]
        assert report["target"]["platform"] == "synthetic"
        assert report["target"]["arch"] == arch
        assert not report["x64_enabled"] and not report["partial_certification"]
        assert {"unpacked_q4_w4a8", "unpacked_nvfp4_w4a16", "unpacked_nvfp4_w4a8",
                "packed_nvfp4_swiglu"} <= report["kernels"]["ragged_gmm_moe"]["cases"].keys()
        assert set(report["kernels"]) == set(KERNELS)
        assert len(report["train_emit"]["cases"]) == 6
        assert len(report["kernels"]["w8a8_dense"]["cases"]) == 4
        for row in (*report["kernels"].values(), report["causal_slice_lower"], report["train_emit"]):
            assert row["verdict"] == "✓"
            for name, case in row["cases"].items():
                assert case["verdict"] == "✓" and case["mlir"] == "pass"
                assert case["max_abs_err"] <= case["tol_abs"] and case["max_ulp"] >= 0
                assert case["compile_ms"] > 0
                if name != "gated_deltanet_vjp":
                    assert case["vmem_bytes"] > 0 and case["tpu_custom_calls"] >= 1
        safety = report["static_isolation"]
        assert safety["verdict"] == "✓" and safety["wipe"]["verify_zero_u64"] == 0
        assert safety["canary"]["leak_bytes"] == 0 and safety["fault_quarantined"]
        assert safety["host_ple"]["round_wiped"] and safety["host_ple"]["gather_gbs"] > 0
        perf = report["abba_perf"]
        assert perf["verdict"] == "✓" and perf["platform"] == "cpu" and len(perf["pairs"]) == 4
        for pair in perf["pairs"].values():
            assert np.shape(pair["abba_ms"]) == (2, 4)
            assert pair["ratio_a_over_b"] > 0 and pair["drift_pct"] >= 0
            assert pair["a"]["ms"] > 0 and pair["b"]["hbm_gbs"] > 0
        capture = report["xprof_capture"]
        assert capture["verdict"] == "✓" and capture["trace_dir_wiped"] and capture["round_trip"]
        assert capture["xplane_bytes"] > 0 and not capture["tpu_plane_found"]
        receipt = dest / "stage1.json"
        receipt.write_text(json.dumps(report["stage1_receipt"]))
        assert ingest_stage1_receipt(receipt).key.backend == "synthetic"
        for name in ("jax", "xla", "tmp"):
            assert stat.S_IMODE((Path("/dev/shm/.selkie_cache") / name).stat().st_mode) == 0o700


@pytest.mark.parametrize("fault_at, fault", [(1, RuntimeError), (2, NotImplementedError)])
def test_wipe_unavailable_pointer_is_reported(monkeypatch, fault_at, fault):
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper

    arrays = [jax.numpy.arange(8), jax.numpy.arange(16)]
    calls = []
    original = type(arrays[0]).unsafe_buffer_pointer

    def pointer(value):
        calls.append(value.size)
        if len(calls) == fault_at:
            raise fault("unsupported address")
        return original(value)

    monkeypatch.setattr(type(arrays[0]), "unsafe_buffer_pointer", pointer)
    owner = TpuEpisodeWiper(arrays)
    owner.wipe()
    assert calls == [8, 8, 16, 16] and all(x.is_deleted() for x in arrays)
    assert owner.last_wipe_receipt["passed"] and not owner.last_wipe_receipt["pointer_verified"]


def test_wipe_copied_storage_quarantines_and_scrubs_remaining_buffers(monkeypatch):
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper

    arrays = [jax.numpy.arange(8), jax.numpy.arange(16)]
    host = bytearray(b"private")
    addresses = iter((100, 200, 300, 300))
    monkeypatch.setattr(type(arrays[0]), "unsafe_buffer_pointer", lambda self: next(addresses))
    owner = TpuEpisodeWiper(arrays, host_buffers=host)
    with pytest.raises(RuntimeError, match="exclusive storage"):
        owner.wipe()
    receipt = owner.last_wipe_receipt
    assert owner.quarantined and not receipt["passed"] and not receipt["pointer_verified"]
    assert receipt["buffers_wiped"] == 1 and all(x.is_deleted() for x in arrays)
    assert not any(host)


def test_wipe_without_device_data_does_not_claim_pointer_evidence():
    from selkie.backends.tpu_pallas.wipe import TpuEpisodeWiper

    owner = TpuEpisodeWiper()
    owner.wipe()
    assert owner.last_wipe_receipt["passed"] and not owner.last_wipe_receipt["pointer_verified"]
    owner.own_host(bytearray(b"private"))
    owner.wipe()
    assert owner.last_wipe_receipt["passed"] and not owner.last_wipe_receipt["pointer_verified"]


@pytest.mark.skipif(not Path("/dev/shm").is_dir(), reason="requires shared memory")
def test_live_xspace_defaults_and_profiler_errors(monkeypatch):
    data = _synthetic_xspace() + _field(3, "warning")

    def start_trace(directory):
        (Path(directory) / "fixture.xplane.pb").write_bytes(data)

    monkeypatch.setattr(jax.profiler, "start_trace", start_trace)
    monkeypatch.setattr(jax.profiler, "stop_trace", lambda: None)
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        result = capture.capture_live_xprof_trace(lambda: None, trace_root=root)
        assert result["errors"] == []
        record, = result["records"]
        assert record.capture_mode == "hot_isolated_invalid"
        data += _field(2, "partial trace") + _field(2, "dropped events")
        space = capture.decode_xspace_pb(data)
        assert space["errors"] == ["partial trace", "dropped events"]
        assert len(capture.parse_xprof_trace(space)) == 1
        with pytest.raises(RuntimeError, match="XSpace.*partial trace.*dropped events"):
            capture.capture_live_xprof_trace(lambda: None, trace_root=root)
        assert not list(Path(root).iterdir())


@pytest.mark.parametrize("arch", ("v5e", "v6e"))
def test_delta_and_packed_moe_export_with_x64(arch):
    from selkie.backends.tpu_pallas.cert_cases import kernel_cases

    required = {"tree", "rejected_nan", "packed_q4_swiglu", "packed_nvfp4_swiglu"}
    with jax.enable_x64(True):
        cases = {case.variant: case for case in kernel_cases(arch, False)}
        for name in sorted(required):
            case = cases[name]
            module = lower_to_tpu_mlir(case.fn, *case.args, tpu_arch=arch)
            assert "@tpu_custom_call" in module


@pytest.mark.parametrize("x64", (False, True))
@pytest.mark.parametrize("dtype", (np.int64, np.uint64))
def test_commit_delta_rejects_wide_indices_before_narrowing(x64, dtype):
    from selkie.backends.tpu_pallas.kernels.chunked_gated_deltanet import commit_delta

    state = np.zeros((1, 1, 1, 1), np.float32)
    key = np.ones_like(state)
    journal = key, key, key[..., 0]
    path = np.array([2**32], dtype)

    def commit(s, p):
        return commit_delta(s, journal, p, interpret=True)

    with jax.enable_x64(x64):
        np.testing.assert_allclose(commit(state, [0]), key, atol=1e-5)
        np.testing.assert_allclose(commit(state, path), state, atol=1e-5)
        # A closure retains the original host dtype even with x64 disabled.
        np.testing.assert_allclose(jax.jit(lambda s: commit(s, path))(state), state, atol=1e-5)
        if x64:
            wide = jax.device_put(path)
            assert wide.dtype == dtype
            np.testing.assert_allclose(jax.jit(commit)(state, wide), state, atol=1e-5)


@pytest.mark.parametrize("arch", ("v5e", "v6e"))
def test_fused_dense_nonfinite_rows_with_empty_final_split(arch):
    x = np.zeros((5, 128), np.float32)
    x[:, -1] = [np.nan, np.inf, -np.inf, -0., 127.]
    w = np.full((3, 128), -2, np.int8)
    sw = np.array([.5, 1., 2.], np.float32)
    call = partial(w8a8_dense, arch=arch, tile_k=128, split_k=2)
    assert "@tpu_custom_call" in lower_to_tpu_mlir(call, x, w, None, sw, tpu_arch=arch)
    result = np.asarray(call(x, w, None, sw, interpret=True))
    assert np.isnan(result[:3]).all()
    np.testing.assert_allclose(result[3:], np.stack([np.zeros_like(sw), -254 * sw]),
                               rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("arch,split_k", (("v5e", 4), ("v6e", 3), ("v6e", 8)))
def test_direct_dense_rejects_unsupported_split(arch, split_k):
    x = np.ones((1, 128), np.int8)
    with pytest.raises(ValueError, match="split_k"):
        w8a8_dense(x, x, arch=arch, split_k=split_k, interpret=True)


@pytest.mark.parametrize("key,value", (
    ("arch", "v5e"), ("interpret", False), ("tile_m", 16), ("tile_n", 256),
    ("tile_k", 128), ("split_k", 2), ("split_k", True), ("vmem_budget", 2 << 20),
    ("parents", (-1, 0, 1, 2)), ("budget", 32),
))
def test_emit_rejects_invocation_overrides(key, value):
    launch = _launch()
    if key == "parents":
        launch = _launch("verify_delta", policy=LaunchPolicy(batch=_BATCH))
    elif key == "budget":
        launch = replace(_launch("sparse_indexer_attn"), budget=16)
    call = emit(launch, interpret=True)
    with pytest.raises(TypeError):
        call.keywords[key] = value
    with pytest.raises(ValueError, match=key):
        call(**{key: value})


@pytest.mark.parametrize("limit", (32, 48))
def test_emit_respects_architecture_vmem_limit(limit):
    launch = _launch()
    launch = replace(launch, schedule=replace(launch.schedule, vmem_limit_bytes=limit << 20))
    with pytest.raises(ValueError, match="VMEM"):
        emit(launch, arch="v5e")
    assert emit(launch, arch="v6e")


@pytest.mark.parametrize("split_k,reduction", ((1, "two_stage"), (2, "ordered"), (4, "vmem_fuse")))
def test_emit_requires_matching_dense_reduction(split_k, reduction):
    launch = _launch(split_k=split_k)
    with pytest.raises(ValueError, match="reduction"):
        emit(replace(launch, schedule=replace(launch.schedule, reduction=reduction)))


def test_emit_requires_shared_attention_kv():
    policy = LaunchPolicy(attention=replace(_FLASH, shared_kv_across_m=False))
    with pytest.raises(ValueError, match="attention"):
        emit(_launch("flash_attn_fp8_kv", policy=policy))


@pytest.mark.parametrize("layout", ("bf16", "q4_g64", "packed"))
def test_emit_routing_dimensions(layout):
    from selkie.backends.tpu_pallas.kernels.ragged_gmm_moe import pack_moe_weights_tpu

    x = np.zeros((0, 64), np.float32)
    ids = np.zeros((0, _ROUTE.top_k), np.int32)
    probabilities = np.zeros(ids.shape, np.float32)
    weights = np.zeros((_ROUTE.experts, 4, 64), np.float32)
    options = {}
    if layout == "packed":
        weights = pack_moe_weights_tpu(weights, codec="bf16", arch="v6e")
    elif layout == "bf16":
        options["codec"] = "bf16"
    else:
        scales = np.ones((_ROUTE.experts, 4, 1), np.float16)
        weights = (np.zeros((_ROUTE.experts, 4, 8), np.uint32), scales, scales)

    def routed(policy):
        launch = _launch("ragged_gmm_moe", policy=LaunchPolicy(routing=policy))
        return emit(launch, interpret=True, **options)

    assert routed(_ROUTE)(x, weights, ids, probabilities).shape == (0, 4)
    with pytest.raises(ValueError, match="top_k"):
        routed(replace(_ROUTE, top_k=1))(x, weights, ids, probabilities)
    with pytest.raises(ValueError, match="expert count"):
        routed(replace(_ROUTE, experts=4))(x, weights=weights, ids=ids, probabilities=probabilities)


@pytest.mark.parametrize("arch,tile_m", (("v5e", 8), ("v5e", 24), ("v6e", 24), ("v6e", 40)))
def test_guarded_copy_broadcasts_integer_rows_before_predicate(arch, tile_m):
    import base64
    from jax.experimental.mosaic.dialects import tpu
    from jaxlib.mlir import ir

    window = lower_pallas_work_window(WorkWindow("copy", 0, tile_m, 3), arch=arch,
                                      bucket_m=tile_m, tile_m=tile_m)
    meta = window.scalar_operand()
    rows = window.row_mask(meta, 0)
    assert rows.dtype == np.bool_ and rows.shape == (tile_m,)
    np.testing.assert_array_equal(rows, np.arange(tile_m) < 2)
    src = np.zeros((*window.grid, tile_m, 128), np.int32)
    module = lower_to_tpu_mlir(partial(guarded_copy, window), meta, src, tpu_arch=arch)
    # StableHLO stores the actual Mosaic kernel as base64-encoded MLIR bytecode.
    config = module.split('backend_config = "', 1)[1].split('"', 1)[0].replace(r'\22', '"')
    body = base64.b64decode(json.loads(config)["custom_call_config"]["body"])
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        tpu.register_dialect(ctx)
        kernel = str(ir.Module.parse(body))
    assert f"vector<{tile_m}x128xi1>" in kernel
    assert f"vector<{tile_m}x1xi1>" not in kernel


@pytest.mark.parametrize("flags", [
    "--xla_dump_to=/tmp/xla", "--xla_dump_to /tmp/xla", "--xla_dump_to='/tmp/my trace'",
    "--xla_dump_to=/dev/shm/../../tmp", "--xla_dump_hlo_as_text=/var/log/xla",
    "--xla_dump_to=/dev/shm/trace --xla_dump_to=/tmp/unsafe", "/tmp/flags",
])
def test_ram_preflight_blocks_xla_disk_writes(flags, monkeypatch):
    from selkie.backends.tpu_pallas.live_cert import _ram_environment

    monkeypatch.setenv("XLA_FLAGS", flags)
    monkeypatch.setenv("TPU_LOG_DIR", "disabled")
    with pytest.raises(ValueError, match="XLA_FLAGS"):
        _ram_environment()


def test_ram_preflight_disables_tpu_logging_and_accepts_ram_flags(monkeypatch):
    from selkie.backends.tpu_pallas.live_cert import _ram_environment

    monkeypatch.setenv("TPU_LOG_DIR", "/dev/shm/logs")
    monkeypatch.setenv("XLA_FLAGS", "--xla_dump_to=/dev/shm/xla --xla_dump_hlo_as_text")
    for key in ("XLA_CACHE_DIR", "JAX_COMPILATION_CACHE_DIR", "TMPDIR",
                "TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_AUTOGRAD_CACHE",
                "PYTHONDONTWRITEBYTECODE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)
    _ram_environment()
    assert os.environ["TPU_LOG_DIR"] == "disabled"
    assert Path(tempfile.tempdir).is_relative_to("/dev/shm")


def test_receipt_destination_precedes_preflight_and_interpret_opt_in(tmp_path, monkeypatch):
    from selkie.backends.tpu_pallas import live_cert

    calls = []
    def fail(*args):
        calls.append(True)
        raise RuntimeError("simulated preflight failure")

    monkeypatch.setattr(live_cert, "_run", fail)
    outside = Path("/tmp") / "forbidden-selkie-output"
    for options in (["--mode", "live"], ["--mode", "live", "--allow-non-ram-out"],
                    ["--mode", "interpret"]):
        with pytest.raises(SystemExit):
            live_cert.main([*options, "--out", str(outside)])
    with tempfile.TemporaryDirectory(dir="/dev/shm") as root:
        link = Path(root)/"link"
        link.symlink_to("/tmp", target_is_directory=True)
        with pytest.raises(SystemExit):
            live_cert.main(["--mode", "interpret", "--out", str(link/outside.name)])
    assert not calls and not outside.exists()
    out = tmp_path / "summary.json"
    assert live_cert.main(["--mode", "interpret", "--allow-non-ram-out", "--out", str(out),
                           "--skip-xprof"]) == 1
    report = json.loads(out.read_text())
    assert calls == [True] and report["verdict"] == "✗" and report["partial_certification"]


def test_wall_timeout_and_traps(monkeypatch, capsys):
    monkeypatch.setattr(stage.subprocess, "run", lambda *a, **k: pytest.fail("unexpected transport"))
    cmd = ["run", "example", "--tag", "probe", "--transport", "remote", "--dry-run", "--wall-timeout"]
    with pytest.raises(SystemExit):
        stage.main(cmd + ["0"])
    stage.main(cmd + ["120"])
    runner = capsys.readouterr().out
    assert "timeout --signal=TERM --kill-after=30 120 python3 -B" in runner
    assert "trap abort INT TERM HUP" in runner and "trap cleanup EXIT" in runner
    assert "preserve=0" in runner and ".owner_" in runner


@pytest.mark.parametrize("name,family,ok", [
    ("unrelated", "other", False), ("jit(w8a8_dense)", "other", True),
    ("compute", "tpu_custom_call", True), ("selkie_profile", "other", True),
])
def test_capture_demands_matching_event(name, family, ok, monkeypatch):
    from selkie.backends.tpu_pallas.live_cert import _capture

    def fixture(*args, **kwargs):
        row = capture.normalize_xprof_op(dict(name=name, category=family, duration_ps=123))
        return dict(records=[row], trace_dir_wiped=True, xplane_files=1, xplane_bytes=100,
                    planes=["/device:TPU:0"], tpu_plane_found=True, errors=[])

    monkeypatch.setattr(capture, "capture_live_xprof_trace", fixture)
    if ok:
        assert _capture("v6e", False, True)["round_trip"]
    else:
        with pytest.raises(RuntimeError, match="matching TPU events"):
            _capture("v6e", False, True)


def test_xprof_preserves_device_and_tpu_core_ids():
    row_explicit = capture.normalize_xprof_op(
        dict(name="w8a8_dense", duration_us=12.5, device_id=1, tpu_core_id=3)
    )
    assert dict(row_explicit.extra_vendor_metrics) == {"device_id": 1.0, "tpu_core_id": 3.0}
    payload = capture.decode_xspace_pb(_synthetic_xspace())
    row_xspace, = capture.parse_xprof_trace(payload)
    assert dict(row_xspace.extra_vendor_metrics) == {"tpu_core_id": 0.0}
