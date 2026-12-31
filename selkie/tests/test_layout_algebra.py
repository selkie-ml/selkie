"""Address, phase, codec and allocation checks independent of device execution."""
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.algebra.layout import (
    ComposedLayout, Layout, MemorySpaceSpec, ScaleLayout, Shape, Stride, Swizzle,
    TiledCopy, TiledMMA, bank_conflict_degree, check_b300_smem_bounds,
    check_b300_tmem_bounds, check_memory_bounds, dequant_mma_ref, enumerate_gl3_f2,
    gf2_rank, nvfp4_tile_bytes, solve_swizzle, tpu_dense_vmem_bytes,
)
from selkie.backends.cuda_cute import emit as cuda, sm103_kernels, stage_open as cuda_stage
from selkie.backends.rocm_hip import kernels as hip, stage_open as hip_stage
from selkie.backends.tpu_pallas import stage_remote
from selkie.codegen import pallas_emitter
from selkie.codegen.common import PALLAS_TPU_V6E, schedule_program
from selkie.dsl import codec_weight_nbytes
from selkie.lower.hw_solver import _padding
from selkie.lower.subgraph_ir import Load, Store, SubgraphProgram, Tensor


def line(n, step=1, bits=8):
    return Layout(Shape((n,)), Stride((step,)), unit_bits=bits)


def test_bit_layout_and_combinators():
    for bad in (False, True, 1., 0, -1):
        with pytest.raises(ValueError):
            Shape((2, bad))
    for bits in (4, 8, 16, 32):
        tile = Layout(Shape((2, 3)), Stride((3, 1)), 1, bits)
        assert tile.shape.rank == tile.stride.rank == 2 and tile.size == 6
        assert tile.shape.crd2idx((1, 2)) == 5 and tile.crd2idx((1, 2)) == 6
        assert tile.coalesce().bit_offsets() == tile.bit_offsets() == tuple(range(bits, 7*bits, bits))
        assert tile.is_injective() and not line(2, 0).is_injective()
        with pytest.raises(ValueError):
            tile.bit_offset(6)
        with pytest.raises(ValueError):
            tile.crd2idx((0, 3))
    plain = line(12, bits=4)
    assert plain.logical_divide(4).shape.dims == (3, 4)
    assert plain.logical_divide(4).bit_offsets() == plain.bit_offsets()
    tile = line(4, 3, 4)
    assert tile.complement(12) == line(3, bits=4)
    transposed = tile.logical_product(3)
    assert transposed == plain.logical_divide(tile)
    assert transposed.bit_offsets() == tuple(4*(i+3*j) for i in range(3) for j in range(4))
    assert transposed.composition(transposed.right_inverse()).bit_offsets() == plain.bit_offsets()
    with pytest.raises(ValueError):
        plain.logical_divide(5)
    with pytest.raises(ValueError):
        tile.right_inverse()
    with pytest.raises(ValueError):
        transposed.composition(plain)


def test_swizzle_atom_and_copy():
    sw = Swizzle.from_cute(3, 4, 3)
    assert sw == Swizzle.from_cute(3, 7, 3, unit_bits=1) == Swizzle(3, 7, 10)
    for invalid in ((3, 7, 9), (3, 4, 3), (-1, 0, 0), (0, -1, 0), (0, 0, -1)):
        with pytest.raises(ValueError):
            Swizzle(*invalid)
    for base in range(0, 8192, 128):
        for d in range(128):
            assert sw(sw(base+d)) == base+d and sw(base+d) == sw(base)+d
    packed = ComposedLayout(line(2048, bits=4), sw, 128)
    copy = TiledCopy(128, line(8, 8, 128), line(8, bits=128), sw)
    for t, v in product(range(8), repeat=2):
        assert copy.bit_offset(t, v) == packed.bit_offset((8*t+v)*32) == (8*t+(v ^ t))*128
    assert copy.predicate(1, 0, 9*128) and not copy.predicate(1, 1, 9*128)
    with pytest.raises(ValueError, match="fractures"):
        ComposedLayout(line(2048, bits=4), Swizzle(3, 6, 10), 128)
    with pytest.raises(ValueError, match="bounds"):
        ComposedLayout(line(9, bits=128), sw)
    with pytest.raises(ValueError, match="aliased"):
        TiledCopy(128, line(2, bits=128), line(2, bits=128))


@pytest.mark.parametrize("space", ("reg", "smem", "tmem", "vmem"))
@pytest.mark.parametrize("codec,bits", (("nvfp4", 4), ("mxfp8", 8), ("bf16", 16), ("s8", 8)))
def test_dequant_mma(space, codec, bits):
    m, n, k = 4, 8, 256
    mma = TiledMMA((m, n, k), line(4), line(m*k//4, 4), line(n*k//4, 4), line(m*n//4, 4), space, bits)
    assert mma.bit_offset("a", 3, 1) == mma.bit_offset("b", 3, 1) == 7*bits
    assert mma.bit_offset("c", 3, 1) == 7*32
    rng = np.random.default_rng(51)
    a = rng.integers(-4, 5, (m, k)).astype(float)
    values = rng.integers(-3, 4, (n, k))
    scales = layout = None
    if codec in ("nvfp4", "mxfp8"):
        fp4 = codec == "nvfp4"
        group = 16 if fp4 else 32
        sw = Swizzle(3, 7, 10) if fp4 else Swizzle(3, 8, 11)
        data = Layout(Shape((n, k)), Stride((k, 1)), unit_bits=bits)
        layout = ScaleLayout((1, group), data, 8, codec, sw)
        with pytest.raises(ValueError, match="fractures"):
            replace(layout, swizzle=Swizzle(3, 5 if fp4 else 7, 11))
        with pytest.raises(ValueError):
            replace(layout, block_mk=(1, group * 2))
        # Independently build the physical rows by XOR of the eight vector columns.
        physical = np.empty((n, k), np.uint8)
        scales = np.empty((n, k // group), np.uint8)
        table = np.array([0, 2, 4, 5] if fp4 else [0, 56, 64, 68])
        for row, col in product(range(n), range(k)):
            dest = col ^ (row * 32)
            assert layout.bit_offset(row*k+col) == (row*k+dest)//group*8
            v = values[row, col]
            physical[row, dest] = table[abs(v)] + (v < 0) * (8 if fp4 else 128)
            gain = (row + col // group) % 2
            scales[row, dest // group] = (56 + 8*gain) if fp4 else (127 + gain)
            values[row, col] *= 1 << gain
        codes = physical[:, ::2] | (physical[:, 1::2] << 4) if fp4 else physical
    elif codec == "bf16":
        codes = (values.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    else:
        codes = values.astype(np.int8)
    actual = dequant_mma_ref(a, codes, codec, scales, layout=layout)
    np.testing.assert_array_max_ulp(actual, a @ values.astype(float).T, maxulp=0)


def test_exact_storage():
    for rows, k, size in ((1, 128, 80), (1, 256, 144), (3, 384, 672)):
        assert nvfp4_tile_bytes(rows, k) == codec_weight_nbytes((rows, k), "nvfp4") == size
    assert nvfp4_tile_bytes(1, 128, aligned=False) == 72
    assert sm103_kernels.tensor_smem("nvfp4", 3, 128, 1) == 3*256*72
    for rows, actual in ((128, 10_043_392), (256, 19_939_328)):
        assert tpu_dense_vmem_bytes(rows, 256, 256, 8192, scaled=True, fused=True) == actual
        assert tpu_dense_vmem_bytes(rows, 256, 256, 8100, scaled=True, fused=True) == actual
    assert tpu_dense_vmem_bytes(8, 128, 256, 1153, 2, scaled=True, fused=True) == (
        2*(8*256+256*128) + 12*8*128)


def test_bank_solver():
    gl = enumerate_gl3_f2()
    assert len(set(gl)) == 168 and all(gf2_rank(r, 3) == 3 for r in gl)
    assert sum(1 for _ in product(gl, repeat=2)) == 28_224
    assert bank_conflict_degree([0, 3, 0, 128], phase_threads=2) == 2
    assert bank_conflict_degree([0, 3, 128, 129], phase_threads=2) == 1
    for pitch, bits in ((128, 8), (256, 4)):
        phases = [[r*pitch + 16*c for r in range(8)] for c in range(8)]
        sw = solve_swizzle(phases, unit_bits=bits)
        assert sw == Swizzle(3, 7, 10 if pitch == 128 else 11)
        for phase in phases:
            assert bank_conflict_degree(phase) == 8
            assert bank_conflict_degree([sw(a*8)//8 for a in phase]) == 1
    # Diagonal and column phases together exclude both identity factors.
    phases = [range(0, 1024, 128), range(0, 1152, 144)]
    sw = solve_swizzle(phases)
    for phase in phases:
        assert all(sw(sw(a*8)) == a*8 for a in phase)
        assert bank_conflict_degree([sw(a*8)//8 for a in phase]) == 1
    assert solve_swizzle(phases, banks=30) is None
    assert solve_swizzle([range(0, 144, 16)]) is None
    assert solve_swizzle([range(0, 1024, 128)], max_bits=2) is None


def test_padding_fallback():
    sp = SimpleNamespace(num_banks=32, bank_width_bytes=4, bank_conflict_slowdown=8.)
    law = SimpleNamespace(mode="sram_staged", pad_bytes=0, min_vec_bytes=16)
    atom = SimpleNamespace(b_bits=4)
    assert _padding(sp, law, atom, 256) == 0
    assert _padding(sp, law, atom, 384) == 16
    sp.num_banks = 30
    assert _padding(sp, law, atom, 256) == 48
    law.pad_bytes = 32
    assert _padding(sp, law, atom, 256) == 32


def test_backend_maps():
    for variant in (1, 2):
        hip.validate_lds_variant(variant)
    assert cuda.W8_SWIZZLE == hip.X_SWIZZLE == Swizzle.from_cute(3, 4, 3)
    for r, c in product(range(16), range(8)):
        assert cuda.W8_SWIZZLE((8*r+c)*128) == (8*r+(c ^ (r & 7)))*128
        assert hip.panel_slot(r, c) == 16*r + (c % 2)*8 + (c//2 ^ (r % 8))
        assert hip.ping_slot(r, c) == r//8*64 + (hip.panel_slot(r % 4, c) ^ (r & 4))
    for slot, count in ((hip.panel_slot, 16), (hip.ping_slot, 8)):
        for t in range(0, count, 4):
            for base in (0, 4, 8, 12):
                lanes = [base + i for i in range(4)] + [(base ^ 4) + 16 + i for i in range(4)]
                assert bank_conflict_degree([16*slot(i % 16, t + i//16) for i in lanes]) == 1
        for f in (0, 1):
            writers = [slot(0, i*2+f) if count == 16 else slot(i & 4, (i % 4)*2+f) for i in range(8)]
            assert bank_conflict_degree([16*i for i in writers]) == 1
    for mode in (2, 3):
        assert sm103_kernels.tensor_map_swizzle(16 << mode, 128, mode) == Swizzle.from_cute(mode, 4, 3)
    with pytest.raises(ValueError):
        sm103_kernels.tensor_map_swizzle(64, 128, 3)


def test_memory_limits():
    spec = MemorySpaceSpec("vmem", 128, configured_bytes=256, arch_bytes=256)
    assert spec.fits(128) and not spec.fits(129)
    check_memory_bounds(128, reservation=128, configured=256, architecture=256, align_bytes=16)
    check_memory_bounds(255, configured=256)
    for actual, reservation, arch in ((0, None, 256), (True, 128, 256), (129, 128, 256),
                                      (128, 256, 256), (256, None, 256), (128, 128, 255)):
        with pytest.raises(ValueError, match="VMEM"):
            check_memory_bounds(actual, reservation=reservation, configured=256, architecture=arch)
    check_b300_tmem_bounds(1, 256, 4, 2)
    with pytest.raises(ValueError, match="TMEM"):
        check_b300_tmem_bounds(2, 256, 4, 2)
    for allocated in (511, 513):
        with pytest.raises(ValueError, match="TMEM"):
            check_b300_tmem_bounds(1, 256, 4, 2, allocated=allocated)
    check_b300_smem_bounds(232448 - 1024)
    with pytest.raises(ValueError):
        check_b300_smem_bounds(232448 - 1023)


def test_offline_vmem_equality(monkeypatch):
    program = SubgraphProgram(name="copy_rows", axes=("m", "d"), dims=(("m", 8), ("d", 128)),
                              ops=(Load("v", Tensor("x", "md", "f32")),
                                   Store(Tensor("y", "md", "f32"), "v")), outputs=("y",))
    plan = schedule_program(program, PALLAS_TPU_V6E)
    target = replace(plan.target, vmem_limit_bytes=plan.vmem_bytes)
    with pytest.raises(ValueError, match="VMEM"):
        schedule_program(program, target)
    with pytest.raises(ValueError, match="VMEM"):
        schedule_program(program, replace(target, vmem_limit_bytes=49 << 20))
    monkeypatch.setattr(pallas_emitter, "schedule_program", lambda *_: replace(plan, target=target))
    with pytest.raises(ValueError, match="VMEM"):
        pallas_emitter.emit_pallas(program, target)


def test_launch_and_dense_vmem():
    pytest.importorskip("jax")
    from selkie.backends.tpu_pallas.emit import emit
    from selkie.backends.tpu_pallas.kernels.w8a8_dense import resolve_w8a8_tiles
    from selkie.contracts import OrderPolicy
    from selkie.lower.tpu_ir import TpuKernelLaunch
    from selkie.lower.tpu_schedule import TpuSchedule

    limit = 16 << 20
    s = TpuSchedule("w8a8_dense", 8, 128, 256, 2, 1, limit, "int32", "ordered", ("compute",))
    launch = TpuKernelLaunch(s.kernel, ("dense",), (1,), ("parallel",), s, limit, (), OrderPolicy.EXACT)
    with pytest.raises(ValueError, match="VMEM"):
        emit(launch, arch="v5e")
    actual = tpu_dense_vmem_bytes(8, 128, 256, 256)
    opts = dict(arch="v5e", tile_m=8, tile_n=128, tile_k=256)
    assert resolve_w8a8_tiles(8, 128, 256, **opts, vmem_budget=actual) == (8, 128, 256)
    for budget in (actual-1, limit, limit+1):
        with pytest.raises(ValueError, match="VMEM"):
            resolve_w8a8_tiles(8, 128, 256, **opts, vmem_budget=budget)
    assert tpu_dense_vmem_bytes(512, 1536, 1792, 1792) == limit
    with pytest.raises(ValueError, match="VMEM"):
        resolve_w8a8_tiles(512, 1536, 1792, arch="v5e", tile_m=512, tile_n=1536, tile_k=1792)


def test_staged_algebra(tmp_path):
    leaves = {"selkie/algebra/layout.py", "selkie/algebra/ring.py"}
    assert leaves <= set(hip_stage.gate(hip_stage.manifest())["files"])
    assert leaves <= set(stage_remote.collect_selkie_allowlist(Path(__file__).resolve().parents[2]))
    assert leaves <= cuda_stage.manifest().keys()
    audit, _ = cuda_stage.build(tmp_path / "open")
    assert all(row["hits"] == 0 for row in audit.values())
