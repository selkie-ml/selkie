"""Offline constraints on the B300 slice and its private allowlist."""

import io
import json
import subprocess
import sys
import tarfile
from unittest.mock import MagicMock

import pytest

import selkie
from selkie.backends.cuda_cute import (
    cert_probe,
    emit,
    nvcc_probe,
    probe_driver,
    sm103_kernels,
    stage_open,
)
from selkie.schedule import load_v4
from selkie.target import TargetProfile


def test_sm103():
    profile = cert_probe.sku_profile("sm103", "NVIDIA B300 SXM6 AC MIG 1g.34gb")
    assert (profile.key.cores, profile.key.partition) == (18, "1g.34gb")
    assert profile.ram_bytes == 32749125632
    assert profile.cache_bytes == 15859712
    assert profile.has_pdl
    assert profile == TargetProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
    assert profile == selkie.resolve_profile("sm_103")
    assert load_v4(profile, "llama3_8b").ram_gib == 30.5
    with pytest.raises(ValueError):
        cert_probe.sku_profile("sm103", "NVIDIA B300 SXM6 AC")
    caps = nvcc_probe.arch_capabilities("sm103", (13, 2))
    assert all(caps[k] for k in ("pdl", "fp4", "fp8_mma", "bf16", "tma", "cp_async"))
    with pytest.raises(RuntimeError):
        nvcc_probe._check_toolkit("sm103", (12, 8))
    nvcc_probe._check_toolkit("sm103", (13, 2))
    assert "-arch=sm_103" in probe_driver._compiler_flags({"sm": [10, 3]})
    assert "-arch=sm_103a" in probe_driver._compiler_flags(
        {"sm": [10, 3]}, "tcgen05.alloc"
    )
    assert not caps["wgmma"]
    src = emit.emit_dense_fp8_kernel("sm103", 16, 8, 32, pdl_overlap=True)
    assert "mma.sync" in src and "griddepcontrol.wait" in src


def test_open_manifest(tmp_path):
    stage = tmp_path / "stage_open"
    receipt, data = stage_open.build(stage)
    assert receipt == {k: {"rc": 1, "hits": 0} for k in ("contents", "paths")}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert set(tar.getnames()) == set(stage_open.manifest())
        for member in tar:
            assert member.isfile() and member.mode == 0o600
            assert tar.extractfile(member).read() == (stage / member.name).read_bytes()
    assert sorted(p.stem for p in (stage / "selkie/models").iterdir()) == [
        "__init__",
        "llama",
        "qwen3",
        "qwen4",
        "spec",
    ]
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from selkie.backends.cuda_cute import open_decode, open_causal, cert_parity, b300_open_cert
from selkie.models import llama3_8b, qwen4_mtp, qwen4_35b_a3b, qwen3_30b_a3b
assert open_decode.graph_plan(4).arch == 'sm103'
assert len({open_decode.flash_source(32,k,128) for k in (4,8)}) == 2
for model in (llama3_8b(codec='q4_g64'), qwen4_mtp(), qwen4_35b_a3b(), qwen3_30b_a3b()):
    assert 0 < open_decode.inventory(model)['weight_bytes_full_native'] < 28 << 30
""",
        ],
        cwd=stage,
        check=True,
    )


@pytest.mark.parametrize(
    "path,text",
    [
        ("clean.py", "InkLing"),
        ("DsPaRk", ""),
        ("inkling.py", "dspark"),
        ("notes.py", "calcs"),
    ],
)
def test_gate_allows_public_models(tmp_path, path, text):
    (tmp_path / path).write_text(text)
    assert stage_open.gate(tmp_path) == {k: {"rc": 1, "hits": 0} for k in ("contents", "paths")}


@pytest.mark.parametrize(
    "path,text",
    [
        ("clean.py", "ReservedProbe"),
        ("reservedprobe", ""),
    ],
)
def test_gate_rejects_hits(tmp_path, path, text, monkeypatch):
    monkeypatch.setattr(stage_open, "reserved_identifier", lambda data: b"reservedprobe" in data.lower())
    (tmp_path / path).write_text(text)
    with pytest.raises(ValueError, match="unsafe stage"):
        stage_open.gate(tmp_path)


def test_gate_refuses_extra_files_and_symlinks(tmp_path):
    p = tmp_path / "stage"
    p.mkdir()
    (p / "extra.py").symlink_to(__file__)
    with pytest.raises(ValueError):
        stage_open.build(p)
    with pytest.raises(ValueError):
        stage_open.script("../escape", "all")
    script = stage_open.script("test", "all")
    assert (
        script.index("df -T")
        < script.index("trap 'rm")
        < script.index("echo READY")
        < script.index("tar -x")
    )
    assert (
        "ls -la /dev/shm" in script
        and "find /workspace" in script
        and "find /workspace /root" in script
    )


@pytest.mark.parametrize("ready", [False, True])
def test_transport_requires_ready_and_cleanup(tmp_path, monkeypatch, ready):
    monkeypatch.setattr(stage_open, "build", lambda stage: ({}, b"archive"))
    remote = MagicMock()
    child = remote.return_value.__enter__.return_value
    child.stdout.readline.return_value = b"READY\n" if ready else b""
    child.communicate.return_value = (json.dumps({"verdict": "✓"}).encode(), None)
    child.returncode = 0
    monkeypatch.setattr(stage_open.subprocess, "Popen", remote)
    with pytest.raises(SystemExit):
        stage_open.run("all", tmp_path, transport=["remote"])
    child.communicate.assert_called_once_with(input=b"archive" if ready else b"")
    receipt = json.loads((tmp_path / "pass1_summary.json").read_text())
    assert receipt["verdict"] == "✗"
    assert not receipt["cleanup_verified"]


def test_fail_closed_on_read_error(tmp_path, monkeypatch):
    (tmp_path / "file").touch()
    def fail(path):
        raise OSError("read failed")
    monkeypatch.setattr(type(tmp_path), "read_bytes", fail)
    with pytest.raises(OSError, match="read failed"):
        stage_open.gate(tmp_path)


def _pin_local_base(monkeypatch):
    check = subprocess.run(
        ["git", "cat-file", "-e", f"{stage_open.BASE_REVISION}^{{commit}}"],
        cwd=stage_open.ROOT,
        capture_output=True,
    )
    if check.returncode != 0:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=stage_open.ROOT, text=True
        ).strip()
        monkeypatch.setattr(stage_open, "BASE_REVISION", head)


def test_frozen_gate(tmp_path, monkeypatch):
    _pin_local_base(monkeypatch)
    stage_open.snapshot(tmp_path)
    receipt, data = stage_open.build(tmp_path / "paired_open", paired=True)
    assert (
        receipt["combined"]
        == receipt["base"]
        == {k: {"rc": 1, "hits": 0} for k in ("contents", "paths")}
    )
    path = "selkie/backends/cuda_cute/emit.py"
    src = tmp_path / "base_open" / path
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        assert (
            tar.extractfile(path.replace("cuda_cute", "baseline")).read()
            == src.read_bytes()
        )
    with pytest.raises(FileExistsError):
        stage_open.snapshot(tmp_path)
    src.write_text("# changed")
    with pytest.raises(ValueError, match="baseline changed"):
        stage_open.build(tmp_path / "paired_open", paired=True)
    # Even changing both a frozen file and the local hash cannot substitute
    # a different revision for the pinned baseline.
    import hashlib

    manifest = tmp_path / "base_manifest.json"
    hashes = json.loads(manifest.read_text())
    hashes[path] = hashlib.sha256(src.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(hashes))
    with pytest.raises(ValueError, match="baseline manifest mismatch"):
        stage_open.build(tmp_path / "paired_open", paired=True)
    monkeypatch.setattr(stage_open, "reserved_identifier", lambda data: b"reservedprobe" in data)
    src.write_text("# reservedprobe")
    with pytest.raises(ValueError, match="unsafe stage"):
        stage_open.build(tmp_path / "paired_open", paired=True)


def test_sm103_tile_dispatch():
    for n in (31, 64, 128, 2048, 128256):
        for sms in (18, 148, 160):
            cols, warps = emit.q4_decode_tile(4, n, sms)
            assert n % cols == 0 and warps in (1, 4)
    assert emit.q4_decode_tile(1, 1024, 18) != emit.q4_decode_tile(1, 1024, 148)
    assert "float4" in emit.emit_q4_decode_tile("sm103", 4, 2)
    assert 9 in emit.kv_split_options(4096, 8, 18, 15859712, 2048)
    for code, instr in (("bf16", "f32.bf16"), ("fp8", "f32.e4m3"), ("w8a8", "s32.s8")):
        src = emit.emit_tiled_gemm("sm103", code)
        assert (
            instr in src
            and "cp.async" in src
            and "ldmatrix" in src
            and "@mma" not in src
        )
        with pytest.raises(ValueError):
            emit.emit_tiled_gemm("sm100", code)
    assert "kind::mxf4nvf4" in emit.emit_tcgen05_nvfp4("sm103")
    with pytest.raises(ValueError):
        emit.emit_tcgen05_nvfp4("sm100")
    for arch in ("sm80", "sm89", "sm90", "sm100", "sm103"):
        src = emit.emit_grouped_moe_kernel(arch, 16, 4, 512, 512, codec="q4_g64")
        assert ("uint4 v=*reinterpret_cast" in src) == (arch == "sm103")


def test_sm103a_nvrtc_cubin(monkeypatch):
    import ctypes

    from selkie.backends.cuda_cute import b300_open_cert as cert
    from selkie.backends.cuda_cute import real_decode

    try:
        lib = ctypes.CDLL("libnvrtc.so.13")
    except OSError:
        pytest.skip("NVRTC 13 unavailable")
    major, minor = ctypes.c_int(), ctypes.c_int()
    assert not lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    if (major.value, minor.value) < (13, 2):
        pytest.skip("requires CUDA 13.2")
    monkeypatch.setattr(real_decode, "compile_kernels", lambda src, names: src)
    for src in (
        *(real_decode._router_projection.__wrapped__(n) for n in (128, 256)),
        *(
            real_decode._split_projection.__wrapped__(chunk, k)
            for (_, k), chunk in real_decode._VERIFY_SPLITS.items()
        ),
        sm103_kernels.CLUSTER_PROBE,
        sm103_kernels.POINTWISE,
        *(
            sm103_kernels.tma_source(
                codec,
                *sm103_kernels.tma_config(codec, n, 18)[:3],
                *sm103_kernels.tma_variant(codec, n),
            )
            for codec in ("bf16", "fp8", "nvfp4")
            for n in (512, 2048, 4096)
        ),
        sm103_kernels.tma_source("nvfp4", 3, 256, 2, 2, True, True),
        sm103_kernels.q4_expert_source(256, 8, 2048, 512, 0.0, 0.0, columns=16),
        sm103_kernels.factored_panel_source(4, 1, "cs", 16, True, True),
        sm103_kernels.factored_panel_source(1, 2, "evict", 8),
        sm103_kernels.factored_panel_source(4, 1, "plain", 2, True),
        *(
            sm103_kernels.tensor_source(
                codec, *sm103_kernels.tensor_config(codec, n)[:3]
            )
            for codec in ("bf16", "fp8", "nvfp4")
            for n in (512, 4096)
        ),
        sm103_kernels.tensor_micro_source("nvfp4"),
        sm103_kernels.q4_dense_source(1, 8, 2, "plain", split=True),
        sm103_kernels.q4_dense_source(4, 32, 4, "evict", aligned=True),
        sm103_kernels.q4_dense_source(4, 16, 2, "cs"),
        *(
            sm103_kernels.panel_source(m, i, h)
            for m, i, h in ((1, 4, "evict"), (4, 4, "cs"), (8, 1, "plain"))
        ),
        *(
            sm103_kernels.q4_expert_source(
                128, 8, 2048, 768, 1.0, 2.0, lanes=l, hint="cs"
            )
            for l in (16, 32)
        ),
        *(sm103_kernels.q4_dense_source(m) for m in (1, 4, 8)),
        *(
            sm103_kernels.q4_expert_source(e, 8, 2048, f, 1.0, 2.0)
            for e, f in ((128, 768), (256, 512))
        ),
        emit.emit_tcgen05_nvfp4("sm103"),
        emit.emit_q4_decode_tile("sm103", 4, 2),
        emit.emit_tiled_gemm("sm103", "bf16"),
        emit.emit_tiled_gemm("sm103", "fp8"),
        emit.emit_tiled_gemm("sm103", "w8a8"),
        emit.emit_grouped_moe_kernel("sm103", 16, 4, 512, 512, codec="q4_g64"),
    ):
        assert cert.nvrtc(src, "sm_103a").startswith(b"\x7fELF")


def test_tma_contracts():
    import ctypes as ct

    from selkie.backends.cuda_cute.b300_open_cert import TensorMap

    device = MagicMock()
    operand = MagicMock(ndim=2)
    operand.size.side_effect = (4096, 4096, 4096)
    operand.element_size.return_value = 2
    operand.data_ptr.return_value = 4096
    desc = TensorMap.tiled(device, operand, 128, 256)
    assert ct.sizeof(desc) == 128 and ct.addressof(desc) % 128 == 0
    args = device.cuTensorMapEncodeTiled.call_args.args
    assert list(args[4]) == [8192, 4096] and list(args[5]) == [8192]
    assert list(args[6]) == [128, 256] and list(args[7]) == [1, 1]
    assert args[8:] == (0, 3, 0, 0)
    for codec in ("bf16", "fp8", "nvfp4"):
        for n in (512, 2048, 4096):
            s, w, d, blocks = sm103_kernels.tma_config(codec, n, 18)
            assert 0 < blocks <= min(18, (n // 128) * (n // w))
            variant = sm103_kernels.tma_variant(codec, n)
            assert blocks % variant[0] == 0
            assert sm103_kernels.tma_smem(codec, s, w, d, *variant) + 1024 <= 232448
            src = sm103_kernels.tma_source(codec, s, w, d, *variant)
            assert "cp.async.bulk.tensor.2d" in src
            assert "mbarrier.arrive.expect_tx" in src
            assert f"tcgen05.commit.cta_group::{variant[0]}" in src
            if codec == "nvfp4":
                assert "tcgen05.cp." in src and "32x128b.warpx4" in src
            assert "tcgen05.wait::st" not in src


def test_split_projection(monkeypatch):
    torch = pytest.importorskip("torch")
    from selkie.backends.cuda_cute import real_decode

    compile_kernel = MagicMock()
    monkeypatch.setattr(real_decode, "compile_kernels", compile_kernel)
    try:
        for (n, k), chunk in real_decode._VERIFY_SPLITS.items():
            assert (k + chunk - 1) // chunk <= 64
            assert k % 4 == chunk % 4 == 0
            x, w = torch.randn(4, k), torch.randn(n, k).bfloat16()
            assert real_decode.pack_router(w) is w
            torch.testing.assert_close(
                real_decode._small_projection(x, w), x @ w.float().T
            )
            real_decode._split_projection(chunk, k)
            source = compile_kernel.call_args.args[0]
            assert "fmaf(" in source and "total+=sums[j]" in source
        with pytest.raises(ValueError, match="invalid packed router"):
            real_decode._small_projection(x, torch.empty(512, 128, 4))
    finally:
        real_decode._split_projection.cache_clear()


def test_tensor_contracts():
    for codec in ("bf16", "fp8", "nvfp4"):
        source = sm103_kernels.tensor_source(codec)
        assert "cp.async.wait_group" in source
        assert "mma_done[STAGES]" in source
        assert "retire(mba, refill, phases)" in source
        assert "extern __shared__" in source
        for n in (512, 2048, 4096):
            stages, width, depth, blocks = sm103_kernels.tensor_config(codec, n)
            assert blocks <= n // 128 * (n // width)
            assert (
                49152
                <= sm103_kernels.tensor_smem(codec, stages, width, depth)
                <= 232448 - 48
            )
        assert "tile += gridDim.x" in source
    for m in range(1, 9):
        assert f"constexpr int R={m}" in sm103_kernels.q4_dense_source(m)
    with pytest.raises(ValueError):
        sm103_kernels.tensor_source("fp16")
    with pytest.raises(ValueError):
        sm103_kernels.q4_dense_source(9)
    with pytest.raises(ValueError):
        sm103_kernels.tensor_smem("nvfp4", 4, 512, 2)


def test_streaming_geometry_and_layout():
    torch = pytest.importorskip("torch")
    for n, k in (
        (256, 8192),
        (2048, 2048),
        (14336, 4096),
        (4096, 14336),
        (128256, 4096),
        (8192, 256),
    ):
        for rows in range(1, 9):
            ilp, hint, warps = sm103_kernels.panel_config(rows, n, k)
            assert k % (256 * ilp) == 0 and warps in (2, 4, 8)
            src = sm103_kernels.panel_source(rows, ilp, hint)
            assert (
                "selkie_q4_panel" in src
                and "__syncwarp()" not in src.split("selkie_q4_panel")[1]
            )
            l, i, h, w, s = sm103_kernels.q4_config(rows, n, k)
            assert i in (2, 4) and h in ("plain", "cs", "evict")
            assert s in (1, w) and w in (2, 4, 8)
            gx, gy = sm103_kernels.q4_grid(2 * rows, n, rows, l, w, s)
            assert gx * (w // s) * (32 // l) == n and gy == 2
    assert sm103_kernels.panel_config(4, 3, 512) is None
    codes = torch.arange(12 * 256, dtype=torch.int32).to(torch.uint8).reshape(12, 256)
    scale = torch.randn(12, 8, dtype=torch.float16)
    bias = torch.randn_like(scale)
    p, s = sm103_kernels.pack_panel((codes, scale, bias))
    assert torch.equal(
        p.transpose(1, 2).contiguous().view(torch.uint8).reshape_as(codes), codes
    )
    meta = s.transpose(1, 2).contiguous().view(torch.float16).reshape(12, 8, 2)
    assert torch.equal(meta[..., 0], scale) and torch.equal(meta[..., 1], bias)


def test_live_calibration_matches_dispatch():
    path = stage_open.ROOT / "tables/nvidia_sm103_mig1g.json"
    calibration = json.loads(path.read_text())["calibration"]
    assert len(calibration["serving_ms"]) == 9
    assert len(calibration["panel_plan"]) == 10
    for shape, config in calibration["panel_plan"].items():
        m, n, k = map(int, shape.split("/"))
        plan = sm103_kernels.panel_plan(m, n, k)
        assert "/".join(map(str, plan)) == config
        # Reassociation in hidden layers failed the end-to-end error budget.
        if (n, k) == (128256, 4096):
            assert plan[0] == ("fp32" if m == 1 else "tf32x2")
        else:
            assert plan[0] == "stream"
    for m in (1, 4):
        for f in (512, 768):
            hint, warps = sm103_kernels.expert_config(m, f)
            assert calibration["expert_plan"][f"{m}/{f}"] == f"8/{hint}/{warps}"
    for codec in ("bf16", "fp8", "nvfp4"):
        for n in (512, 2048, 4096):
            row = calibration["pass3_gemm"][f"{codec}_{n}"]
            assert tuple(row["ring"]) == sm103_kernels.tma_config(codec, n, 18)
            variant = row["cta_group"], row["early_release"], row["direct_store"]
            assert variant == sm103_kernels.tma_variant(codec, n)
            assert row["selected_tops"] == max(row["base_tops"], row["tcgen05_tops"])


def test_mma_panel_layout():
    torch = pytest.importorskip("torch")
    codes = torch.randint(256, (32, 128), dtype=torch.uint8)
    scale, bias = (torch.randn(32, 4, dtype=torch.float16) for _ in range(2))
    words, metadata = sm103_kernels.pack_mma_panel((codes, scale, bias))
    assert words.shape == (2, 4, 8, 4, 2, 2)
    assert words.is_contiguous() and metadata.is_contiguous()
    decoded = words.permute(0, 5, 2, 1, 4, 3).contiguous().view(torch.uint8)
    assert torch.equal(decoded.reshape_as(codes), codes)
    affine = metadata.permute(0, 3, 2, 1).contiguous().view(torch.float16)
    assert torch.equal(affine.reshape(32, 4, 2), torch.stack((scale, bias), -1))
    with pytest.raises(ValueError):
        sm103_kernels.factored_panel_source(1, columns=16, mma=True)


def test_serving_panel_launch(monkeypatch):
    torch = pytest.importorskip("torch")
    from selkie.backends.cuda_cute import real_decode

    launch = MagicMock()
    monkeypatch.setattr(real_decode, "_panel", lambda *args: launch)
    for n, k in (
        (1024, 4096),
        (4096, 4096),
        (14336, 4096),
        (4096, 14336),
        (128256, 4096),
    ):
        for m in (1, 4):
            kind, ilp, _, c, w, s = sm103_kernels.panel_plan(m, n, k)
            mma = kind == "tf32x2"
            assert s in (1, w) and k % ((64 if mma else 256) * ilp * s) == 0
            assert n % c == 0
            # Shape-only weight views let the CPU test cover the full vocabulary.
            shape = (n // 16, k // 64, 8, 4, 2, 2) if mma else (n // 4, k // 8, 4)
            codes = torch.empty(1, dtype=torch.int32).expand(shape)
            launch.reset_mock()
            y = real_decode.linear(torch.empty(m, k), (codes, None), "q4_g64")
            assert y.shape == (m, n)
            assert launch.call_count == (2 if mma else 1)
            if mma:
                assert launch.call_args_list[0].args[:3] == (
                    "selkie_pack_tf32",
                    k // 64,
                    32,
                )
                assert launch.call_args.args[3].numel() == 8 * k + k // 16
            _, grid, threads = launch.call_args.args[:3]
            assert grid == (n // (c * w // s), 1) and threads == 32 * w
    assert sm103_kernels.panel_plan(4, 2048, 4096)[0] == "stream"


def test_expert_sweep_contract():
    for columns in (8, 16):
        src = sm103_kernels.q4_expert_source(
            256, 8, 2048, 512, 0.0, 0.0, columns=columns
        )
        assert f"Cols={columns}" in src and "codes_k[1][p]" in src
    with pytest.raises(ValueError, match="warp width"):
        sm103_kernels.q4_expert_source(256, 8, 2048, 512, 0.0, 0.0, columns=32)
    for lanes in (0, 16, 32):
        for hint, suffix in (
            ("plain", ""),
            ("cs", ".cs"),
            ("evict", ".L1::evict_first"),
        ):
            src = sm103_kernels.q4_expert_source(
                128, 8, 2048, 768, 0.0, 0.0, lanes=lanes, hint=hint
            )
            assert f"ld.global{suffix}.v4.u32" in src
    with pytest.raises(ValueError):
        sm103_kernels.q4_expert_source(128, 8, 2048, 768, 0.0, 0.0, lanes=8)


def test_paired_children(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _pin_local_base(monkeypatch)
    stage_open.snapshot(tmp_path)
    stage = tmp_path / "paired_open"
    stage_open.build(stage, paired=True)
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
from selkie.backends.cuda_cute.paired import child_plan, graph_topology, abba, activity_intervals
from selkie.models import llama3_8b, qwen3_30b_a3b, qwen4_35b_a3b, qwen4_mtp
for spec in (llama3_8b(codec='q4_g64'), qwen3_30b_a3b(), qwen4_35b_a3b(), qwen4_mtp()):
    plan, ops = child_plan(spec, 4)
    serial, _ = child_plan(spec, 4, False)
    assert graph_topology(plan)["max_width"] == 2
    assert graph_topology(serial)["max_width"] == 1
    assert plan.removed_join_edges > 0
    edges = {(e.src_id, e.dst_id) for e in plan.edges}
    owners, last = {}, {}
    for i, (op, lane) in enumerate(ops, 1):
        assert all((owners[k], i) in edges for k in op.inputs if k in owners)
        if lane in last:
            assert (last[lane], i) in edges
        last[lane] = i
        owners.update({t.name: i for t in op.outputs})
row = {}
abba(row, lambda: 6, lambda: 3)
assert row["blocks_us"] == [[6,3,3,6]] * 12 and row["speedup"] == 2
intervals = activity_intervals([(2, 4), (0, 3), (1, 2), (4.5, 6), (8, 9)])
assert intervals["active_us"] == 6.5 and intervals["internal_gap_us"] == 2.5
assert intervals["sub_us_gap_us"] == 0.5 and intervals["max_gap_us"] == 2
""",
        ],
        cwd=stage,
        check=True,
    )
