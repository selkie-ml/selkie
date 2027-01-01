"""CPU checks for Blackwell Ultra sources and the optional hardware probe."""

import ctypes as ct
from pathlib import Path
import re
import tempfile
from unittest.mock import Mock

import pytest

from selkie._audit import reserved_identifier
from selkie.backends.cuda_cute import blackwell_ultra as u, w31_b300_cert as cert
from selkie.ir import MemSpace, Tcgen05Tile


@pytest.mark.parametrize("m,n,k,group,desc,order", [
    (128, 128, 64, 1, 0x08200480, "per_128"),
    (128, 128, 96, 1, 0x88200480, "per_128"),
    (128, 256, 96, 1, 0x88400480, "per_k"),
    (256, 128, 96, 2, 0x90200480, "per_128"),
    (256, 256, 96, 2, 0x90400480, "per_k"),
    (256, 256, 64, 2, 0x10400480, "per_128"),
])
def test_descriptor_and_probe(m, n, k, group, desc, order):
    assert u.nvfp4_idesc(m, n, k, group) == (desc, order)
    tile = Tcgen05Tile(m, n, k, group, order, 512)
    tile.validate("sm103")
    assert MemSpace.TMEM.name == "TMEM"
    if k == 96:
        assert u.k96_scale_layout(n) == order
        with pytest.raises(ValueError):
            tile.validate("sm100")
    for mod in u.MODIFIERS:
        src = u.k96_probe_ptx(m, n, k, mod)
        assert u.validate_sm103_source(src) == src
        assert f"0x{desc:08x}" in src
        assert f"tcgen05.mma.cta_group::{group}.kind::mxf4nvf4.block_scale{mod}" in src
        assert src.count("tcgen05.cp.") == (1+n//128)*(1+(k == 96))
        assert "add.u64 bd, ad, 1024" in src
        assert "multicast::cluster.b64 [bar], 3" not in src
        if group == 2:
            commit = ("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster."
                      "multicast::cluster.b64 [bar], mask;")
            assert src.index(".reg .b16 mask;") < src.index("mov.u16 mask, 3;") < src.index(commit)
        assert (".reqnctapercluster 2,1,1" in src) == (group == 2)
        assert src.index("tcgen05.alloc") < src.index("tcgen05.wait::ld") < src.index("tcgen05.dealloc")


@pytest.mark.parametrize("tile", [(128, 256, 96, 2), (256, 128, 64, 1), (128, 64, 96, 1),
                                  (128, 128, 32, 1), (128, 128, 96, True)])
def test_bad_tile(tile):
    with pytest.raises(ValueError):
        u.nvfp4_idesc(*tile)


def test_probe_cluster_launch(monkeypatch):
    torch = pytest.importorskip("torch")
    driver = Mock()
    driver.bind.return_value = (Mock(), {})
    monkeypatch.setattr(cert, "fp4_inputs", lambda m, k, **kw: (
        torch.zeros(m, k//2, dtype=torch.uint8), torch.zeros(m, k//16, dtype=torch.uint8),
        torch.zeros(m, k)))
    monkeypatch.setattr(torch, "full", lambda shape, fill, device: torch.zeros(shape))
    cert.probe_case(driver, (256, 128, 96), ".block16")
    assert driver.bind.call_args.args[2:4] == (2, 128)
    assert driver.bind.call_args.kwargs == {"cluster": 2}


def test_schedule():
    assert u.plan_k96_steps(4096) == (42, 64)
    assert u.plan_k96_steps(4128) == (43, 0)
    assert u.plan_k96_steps(14336) == (149, 32)
    assert u.plan_k96_steps(14336).needs_padding
    for k in (64, 96, 4096, 4128, 14400):
        assert not u.plan_k96_steps(k).needs_padding
    for k in (0, -96, 96., True):
        with pytest.raises(ValueError):
            u.plan_k96_steps(k)


@pytest.mark.parametrize("spelling", [".block16.scale_vec::4X", ".scale_vec::4X.block16",
                                      ".scale_vec::6X", "block16", ""])
def test_modifier(spelling):
    with pytest.raises(ValueError):
        u.k96_mma_modifier(spelling)
    with pytest.raises(ValueError):
        u.k96_persistent_tma_source(spelling=spelling)
    if spelling.count(".") > 1:
        with pytest.raises(ValueError):
            u.validate_sm103_source(u.quant16_source() + spelling)


@pytest.mark.parametrize("emit,args", [
    (u.k96_probe_ptx, (128, 128, 96)), (u.k96_persistent_tma_source, ()),
    (u.bf16_fp8_tma_source, ("bf16",)), (u.quant16_source, ()),
    (u.cvt_rs_source, ("bf16",)), (u.cvt_rs_sw_source, ("f16",))])
def test_arch(emit, args):
    with pytest.raises(ValueError):
        emit(*args, arch="sm100")
    src = emit(*args)
    assert "sm_103a" in src
    for bad in (src.replace("sm_103a", "sm_103"), src+"dlopen('/dev/shm/k.so')"):
        with pytest.raises(ValueError):
            u.validate_sm103_source(bad)


@pytest.mark.parametrize("group", [1, 2])
@pytest.mark.parametrize("width", [128, 256])
@pytest.mark.parametrize("paired", [True, False])
def test_ring(group, width, paired):
    src = u.k96_persistent_tma_source(width=width, group=group, paired=paired, spelling=".block16")
    slots = 2 if paired else 1
    stage = 128*(128+width//group) + slots*1024*(1+width//128)
    assert f"#define SHARED_BYTES {stage*3}" in src
    assert f"slots = {slots}" in src and "mma_k = 96" in src
    for text in ("cp.async.bulk.tensor.2d", "mbarrier.arrive.expect_tx", "fence.mbarrier_init",
                 "barrier.cluster.arrive.aligned", "phase ^= 1", "phase^1u", "parity^1u",
                 "GROUP * readers/32", "index >= instructions", "K-index*96 == 64",
                 "id &= 0x7fffffffu", "st.global.v4.b32", "block_scale.block16",
                 "tcgen05.dealloc", "columns = 512", "padded = false"):
        assert text in src
    assert src.index("arrive_leader(free_acc") < src.index("st.global.v4")
    assert f"cta_group::{group}" in src
    assert "padded = true" in u.k96_persistent_tma_source(padded=True)
    assert "#define BF16_OUT 0" in u.k96_persistent_tma_source(direct_bf16=False)


@pytest.mark.parametrize("codec,kind", [("bf16", "f16"), ("fp8", "f8f6f4"),
                                        ("nvfp4", "mxf4nvf4")])
def test_controls(codec, kind):
    for group in (1, 2):
        src = u.bf16_fp8_tma_source(codec, group=group)
        assert f"tcgen05.mma.cta_group::{group}.kind::{kind}" in src
        assert int(re.search(r"SHARED_BYTES (\d+)", src)[1]) + 1024 <= 232448
    with pytest.raises(ValueError):
        u.bf16_fp8_tma_source(codec, stages=6, group=1)


def test_limits():
    with pytest.raises(ValueError):
        u.k96_persistent_tma_source(group=1, stages=5)
    with pytest.raises(ValueError):
        u.bf16_fp8_tma_source("fp16")
    with pytest.raises(ValueError):
        u.k96_scale_layout(192)
    with pytest.raises(ValueError):
        u.cvt_rs_source("fp8")


@pytest.mark.parametrize("codec,stages,shared,descriptor", [
    ("bf16", 6, 196608, "0x10400490"),
    ("fp8", 6, 196608, "0x10400010"),
    ("nvfp4", 4, 155648, "0x10400480"),
    ("k96", 4, 155648, "0x90400480"),
])
def test_direct_completion(codec, stages, shared, descriptor):
    src = (u.k96_persistent_tma_source(stages=stages, width=256, group=2)
           if codec == "k96" else u.bf16_fp8_tma_source(codec, stages=stages, group=2))
    assert f"#define SHARED_BYTES {shared}" in src
    assert f"descriptor = {descriptor}u" in src
    assert "bytes_k = 128" in src and "columns = 512" in src
    assert "clock64()" not in src and "++spins" in src
    assert "mapa.shared::cluster.u32" in src and "leader_full+8*slot" in src
    assert "shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2" in src
    assert "GROUP*sizeof(Stage)" in src and "count = GROUP;" not in src
    assert "arrive_leader(full" not in src
    assert src.count("wait_phase(full") == 1 and "t == readers+32 && !rank" in src
    if codec in ("k96", "nvfp4"):
        assert "copy_tile(s.sa, &sa" in src and "copy_tile(s.sb, &sb" in src
        assert "accumulators*WIDTH + STAGES*slots*sf_stride <= columns" in src


@pytest.mark.parametrize("codec", ["bf16", "fp8", "nvfp4", "k96"])
def test_nvrtc_direct_completion(codec):
    src = (u.k96_persistent_tma_source(stages=4, width=256, group=2) if codec == "k96"
           else u.bf16_fp8_tma_source(codec, stages=4 if codec == "nvfp4" else 6, group=2))
    try:
        binary, log = cert.nvrtc(src)
    except OSError:
        pytest.skip("NVRTC unavailable")
    except RuntimeError as exc:
        if str(exc) == "expected NVRTC 13.2":
            pytest.skip(str(exc))
        raise
    info = cert.resources(log)
    assert binary and info["regs"] > 0
    assert info["spill_loads"] == info["spill_stores"] == 0
    assert info["static_smem"] + int(re.search(r"SHARED_BYTES (\d+)", src)[1]) <= 232448


@pytest.mark.parametrize("step,slots", [(64, 4), (96, 2), (96, 1)])
def test_scale_maps(step, slots):
    torch = pytest.importorskip("torch")
    driver = Mock()
    driver.tensor_map.side_effect = lambda x, rows, swizzle: (x, rows, swizzle)
    planes = 2 if step == 96 else 1
    sa = torch.arange(3*slots*planes*512).byte()
    sb = torch.arange(2*sa.numel()).byte()
    maps = cert.scale_maps(driver, sa, sb, slots, step)
    for (x, rows, swizzle), original in zip(maps, (sa, sb), strict=True):
        assert not swizzle and x.shape == (3*rows, 128)
        assert x.data_ptr() == original.data_ptr()
        assert torch.equal(x.view(3, -1), original.view(3, -1))


def test_layer_cold_events(monkeypatch):
    torch = pytest.importorskip("torch")
    log = []
    flush = Mock()
    flush.add_.side_effect = lambda _: log.append("flush")
    flush.numel.return_value = 128 << 20
    event = Mock()
    event.record.side_effect = lambda: log.append("record")
    event.elapsed_time.return_value = .25
    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=event))
    monkeypatch.setattr(cert, "timing", lambda fn, repeats: dict(latency_us=200))
    stats = cert.layer_timing(lambda: log.append("call"), 125_000_000, flush)
    assert log == ["flush", "record", "call", "record"]*11
    assert stats["layer_us"] == 200 and stats["layer_cold_us"] == 250
    assert stats["cold_effective_gb_s"] == 500


def test_gemm_stage_sweep(monkeypatch):
    # Substitute tiny CPU operands while exercising the live receipt logic.
    torch = pytest.importorskip("torch")
    x = torch.zeros((1, 1))
    monkeypatch.setattr(cert, "fp4_inputs", lambda *args: (x, x, x))
    monkeypatch.setattr(cert, "scale_planes", lambda *args: x)
    monkeypatch.setattr(cert, "scaled", lambda *args: lambda: x)
    monkeypatch.setattr(torch, "randint", lambda *args, **kw: x)
    monkeypatch.setattr(torch, "ones", lambda *args, **kw: x)
    monkeypatch.setattr(cert, "timing", lambda fn: {"latency_us": 1.})
    monkeypatch.setattr(cert, "custom", lambda *args, **kw: (lambda: x, {}))
    for codec in ("bf16", "fp8", "nvfp4"):
        rows = []
        cert.gemm_shape(None, rows, codec, (4096, 4096, 4096))
        assert all(r["passed"] for r in rows)
        paired = [r for r in rows if r.get("cta_group") == 2]
        assert all(r["speedup_vs_cg1"] == 1 for r in paired)
        if codec == "nvfp4":
            assert {(r["stages"], r["k96_steps"], r["tail_k"], r["output"])
                    for r in paired if r["mma_k"] == 96} == {
                (s, steps, tail, out) for s in (3, 4) for steps, tail in ((42, 64), (43, 0))
                for out in ("bf16", "fp32")}
        else:
            assert [r["stages"] for r in paired] == [4, 6]


def test_quant16():
    src = u.quant16_source()
    for text in ("void quant16", "cvt.rn.satfinite.e4m3x2.f32", "cvt.rn.satfinite.e2m1x2.f32",
                 "cvt.rn.f16x2.e4m3x2", "row%32", "row/32%4", "col%4", "peak/6.f"):
        assert text in src


@pytest.mark.parametrize("kind,bits,op", [
    ("e2m1", 16, "satfinite.e2m1x4"), ("e4m3", 32, "satfinite.e4m3x4"),
    ("bf16", 32, "bf16x2"), ("f16", 32, "f16x2")])
def test_rounding(kind, bits, op):
    hw = u.cvt_rs_source(kind)
    sw = u.cvt_rs_sw_source(kind)
    assert f".reg .b{bits} d; cvt.rs.{op}.f32 d," in hw
    assert ('"=h"(value)' if bits == 16 else '"=r"(value)') in hw
    assert "cvt.rs" not in sw
    assert hw.split('extern "C"')[0] == sw.split('extern "C"')[0]
    assert "philox4x32_10" in sw and "i<10" in sw and "k0=3101u" in sw
    assert "k0=7u" in u.cvt_rs_source(kind, seed=7)


@pytest.mark.parametrize("k", [4096, 14336])
@pytest.mark.parametrize("slots", [1, 2])
def test_tma_payload_and_plane_transition(k, slots):
    torch = pytest.importorskip("torch")
    p = torch.randint(1, 256, (256, k//2), dtype=torch.uint8)
    s = torch.randint(1, 127, (256, k//16), dtype=torch.uint8)
    data, scales = cert.pack_boxes(p, s, 96, slots, 256)
    chunks = data.view(256, -1, 128//slots)
    payload = chunks[:, :, :48].reshape(256, -1)
    assert torch.equal(payload[:, :k//2], p)
    assert not payload[:, k//2:].any() and not chunks[:, :, 48:].any()
    blocks = scales.view(-1, 2048)
    last, tail = divmod(k, 96)
    assert torch.equal(blocks[0], cert.scale_planes(s[:, :6], "per_k"))
    end = cert.scale_planes(s[:, last*6:], "per_128")
    assert tail in (32, 64) and torch.equal(blocks[last, :1024], end)
    assert not blocks[last, 1024:].any() and not blocks[last+1:].any()
    _, control = cert.pack_boxes(p, s, 64, 4, 256)
    assert torch.equal(control, cert.scale_planes(s, "per_k"))


def test_swizzled_slab():
    torch = pytest.importorskip("torch")
    x = torch.arange(8*48).byte().reshape(8, 48)
    slab = cert.swizzle(x)
    for row in range(8):
        for j in range(48):
            assert slab[u.SWIZZLE128((row*128+j)*8)//8] == x[row, j]


def test_driver_and_receipts():
    assert ct.sizeof(cert.Config) == 56 and cert.Config.attrs.offset == 40
    assert ct.sizeof(cert.Attribute) == 72 and cert.Attribute.dimensions.offset == 8
    log = "0 bytes spill stores, 4 bytes spill loads\nUsed 146 registers, 1024 bytes smem"
    assert cert.resources(log) == dict(spill_stores=0, spill_loads=4, regs=146, static_smem=1024)
    rows = []
    cert.attempt(rows, test=1)(lambda: 1/0)
    cert.attempt(rows, test=2)(lambda: dict(spill_loads=4))
    cert.attempt(rows, test=3)(lambda: {})
    assert "ZeroDivisionError" in rows[0]["traceback"]
    assert [row["passed"] for row in rows] == [False, False, True]


def test_projection_checks():
    torch = pytest.importorskip("torch")
    ref = torch.tensor([1.001, -1.23], dtype=torch.float64)
    assert cert.projection_errors(ref.bfloat16(), ref)["passed"]
    assert not cert.projection_errors(ref.flip(0), ref)["passed"]
    err = cert.projection_errors(ref*float("nan"), ref)
    assert err["nan_inf_count"] == 2 and not err["passed"]


def test_hygiene():
    for path in map(Path, (u.__file__, cert.__file__, __file__)):
        assert not reserved_identifier(path.read_bytes())
    src = Path(cert.__file__).read_text()
    assert "cuModuleLoadData" in src and "cuLaunchKernelEx" in src
    assert "dlopen" not in src and "0o700" in src


def _live():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def test_live_probes():
    if not _live():
        pytest.skip("requires sm_103a")
    import torch

    with tempfile.TemporaryDirectory(dir="/dev/shm") as directory:
        torch.cuda.init()
        driver = cert.Driver(Path(directory))
        rows = []
        try:
            cert.probes(driver, rows)
            assert len(rows) == 12 and all(r["passed"] for r in rows), rows
            assert cert.check_quant(driver)["passed"]
        finally:
            driver.close()
