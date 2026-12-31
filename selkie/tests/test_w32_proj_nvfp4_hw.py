"""CPU coverage of the small-row Metal extension and its hardware inputs."""
from dataclasses import replace
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from selkie import target
from selkie.backends.metal4 import inkling_ms_spec_gemv_sk as small
from selkie.backends.metal4.inkling_ms_plan import InklingMSConfig, _slots
from selkie.backends.metal4.inkling_ms_spec_kernels import spec_arena_offsets, spec_source
from selkie.backends.metal4.inkling_ms_spec_plan import SpecCtrl
from selkie.backends.metal4.whole_m5u_serving import default_m5u_whole_chip_fabric
from selkie.dsl import SiliconCostProfile
from selkie.hw_catalog import HardwareCatalog
from selkie.hw_knowledge import reference_hw_knowledge
from selkie.pack import col_panel64


CONFIG = InklingMSConfig()


def _ctrl(m):
    return SpecCtrl(live_rows=m, n_streams=1, stream_count=(m,) + (0,) * 31)


def test_source_extends_stock_without_collisions():
    slots = _slots(CONFIG, 4096, 0)
    stock = spec_source(CONFIG, 4096, 0, slots, max_batch=16, max_rows=16)
    offsets, _ = spec_arena_offsets(CONFIG, max_batch=16, max_rows=16)
    assert offsets["codes"] % 16 == offsets["ocodes"] % 16 == 0
    source = small.generate_gemv_sk_nvfp4_msl()
    pattern = r"kernel void (\w+)\("
    names = re.findall(pattern, source)
    assert len(set(names)) == len(names) == 10
    assert set(names).isdisjoint(re.findall(pattern, stock))
    assert all(name.startswith("w32_") for name in names)
    assert "#define EXPERT " in stock and "#undef EXPERT" not in stock
    for role, parts in (("proj6", 2), ("oproj", 8)):
        assert f"w32_{role}_panel_sk{parts}" in names
        assert f"w32_combine_{role}_sk{parts}" in names
        for suffix in ("char4_c8_t256", "int4_vec16_c4_t128"):
            assert f"w32_{role}_gemv_{suffix}" in names
    assert "w32_nvfp4_gate_t64_col8" in names and "w32_nvfp4_down_tight_t128" in names
    assert "t256_col32" not in source
    opt = small.generate_gemv_sk_nvfp4_msl(opt_in_col32=True)
    assert "w32_nvfp4_gate_t256_col32" in opt and "w32_nvfp4_down_t256_col32" in opt


@pytest.mark.parametrize("kt", (1, 2))
@pytest.mark.parametrize("q,o", [(2, 8), (3, 6), (1, 4)])
def test_dynamic_panels_and_integer_combiner(kt, q, o):
    source = small.dense_msl(kt=kt, proj6_sk=q, oproj_sk=o)
    assert source.count("matmul2d_descriptor(") == 1
    assert "matmul2d_descriptor(16,64,dynamic_length_v<int>,false,false,false)" in source
    assert f"w32_panel_dynlen<D,P,{q},{kt}>" in source
    assert f"w32_panel_dynlen<A,D,{o},{kt}>" in source
    assert "if(r<live && col<n)" in source
    assert "int sum=0;" in source and "part<Parts" in source
    assert "tmp[(ulong(part)*RMAX+r)*Width+c]" in source
    assert f"w32_combine<P,{q}>" in source and f"w32_combine<D,{o}>" in source
    assert "ctl.bucket_rows" not in source and "a.partials" not in source


def test_gemv_scaling_audit_and_bank_boundaries():
    source = small.dense_msl(audit=True)
    assert "z.sliding && !z.mix ? 0u : bank" in source
    assert "bank==0 ? sq : (bank==1 ? sk : sv)" in source
    assert "bfloat(float(sum)*(a.sx[w32_plane(z,bank)*RMAX+r]*sw))" in source
    assert "bfloat(float(sum)*(a.osx[r]*os[c]))" in source
    assert "int4(xp[k])*int4(wp[k])" in source and "as_type<char4>(xv[i])" in source
    assert "simd_sum(acc.x+acc.y+acc.z+acc.w)" in source
    for width in ("P", "D"):
        assert source.count(f"if(c>={width}) return;") == 2
        assert source.count(f"tmp[r*{width}+c]=sum;") == 2
        assert f"tmp[r*{width}+c]" not in small.dense_msl()
    for variant in (small.PROJ6_GEMV_C8_T256, small.OPROJ_GEMV_VEC16_C4_T128):
        assert variant.cols * 32 == variant.threads
        assert all(width % variant.cols == 0 for width in (6552, 1024, 2304))
        for k in (2304, 3072):
            # The final SIMD iteration may have fewer than 32 active lanes.
            offsets = [i * variant.vec for lane in range(32)
                       for i in range(lane, k // variant.vec, 32)]
            assert sorted(offsets) == list(range(0, k, variant.vec))


@pytest.mark.parametrize("threads", [64, 128, 256])
def test_nvfp4_keeps_decode_gather_reduction_and_contiguous_outputs(threads):
    source = small.nvfp4_msl(threads)
    assert "constexpr uint Warps = Threads / 32;" in source
    assert "Gate ? g.x*(2*Warps) + warp*2 + (sub&1) : g.x*(4*Warps) + warp*4 + sub" in source
    assert "g.x*32+" not in source
    assert "if(g.y>=a.n_runs[0]) return;" in source
    assert "fast ? float2(as_type<float>" in source and "e4m3(code).xy" in source
    assert "Gate ? a.lhs[start+j] : start+j" in source and source.count("dot16(") == 2
    for delta in (4, 2, 1):
        assert f"simd_shuffle_xor(sum,ushort({delta}))" in source
    assert "simd_shuffle_down(sum,ushort(16))" in source
    assert "activate(sum*gain,other*gain,true)" in source and "bfloat(sum*gain)" in source
    for gate, width in ((True, CONFIG.expert_dim), (False, CONFIG.d_model)):
        assert f"w32_nvfp4<{str(gate).lower()},{threads}>" in source
        warps = threads // 32
        per_warp = 2 if gate else 4
        outputs = [x * warps * per_warp + warp * per_warp + sub
                   for x in range(width // (warps * per_warp))
                   for warp in range(warps) for sub in range(per_warp)]
        assert outputs == list(range(width))


def test_invalid_specializations_fail_closed():
    for args in (dict(kt=0), dict(kt=3), dict(proj6_sk=5), dict(oproj_sk=0), dict(oproj_sk=True)):
        with pytest.raises(ValueError):
            small.generate_gemv_sk_nvfp4_msl(**args)
    with pytest.raises(ValueError):
        small.nvfp4_msl(96)


@pytest.mark.parametrize("n,k", [(1, 32), (64, 128), (65, 128), (6552, 32), (128, 3072)])
def test_panel64_inverse(n, k):
    rows = np.random.default_rng(32).integers(-128, 128, size=(n, k), dtype=np.int8)
    panels = col_panel64(rows)
    if n % 64:
        panels[-1, :, n % 64:] = 99
    for packed in (panels, panels.ravel()):
        result = small.repack_panel64_to_row_major(packed, n, k)
        assert result.flags.c_contiguous and result.dtype == np.int8
        np.testing.assert_array_equal(result, rows)
    for bad in (panels.astype(np.float32), panels.ravel()[:-1]):
        with pytest.raises(ValueError):
            small.repack_panel64_to_row_major(bad, n, k)


def test_physical_storage_and_reused_int32_workspace():
    assert small.row_major_repack_bytes(CONFIG) == 645_414_912
    assert small.partial_workspace_i32_elements(16, 8600, 2304, oproj_sk=4) == 275_200
    assert small.partial_workspace_i32_elements(16, 8600, 2304) == 294_912
    assert small.partial_workspace_bytes(16, 8600, 2304) == 4 * 294_912
    assert 4 * 16 * 2304 < 275_200 < 294_912


@pytest.mark.parametrize("m", range(1, 17))
def test_policy_and_grids(m):
    bucket = 1 << (m - 1).bit_length()
    assert small.logical_bucket_for_live_rows(m) == bucket
    assert small.safe_nvfp4_y_cap(m) == m * 8
    policy = small.select_dense_and_nvfp4_policy(m)
    assert policy.logical_bucket == bucket and policy.nvfp4_y_cap == m * 8
    ctrl = replace(_ctrl(m), bucket_rows=bucket)
    assert small.validate_sub16_spec_ctrl(ctrl) == (m, bucket, (m,))
    g = small.spec_sub16_launch_grids(ctrl, CONFIG, policy=policy)
    assert g == small.spec_sub16_launch_grids(_ctrl(m), CONFIG)
    assert set(g) == set("proj6 combine_proj6 oproj combine_oproj head_kt2 gate down post_qkv "
                         "router_gemv oproj_raw oproj_conv_res moe_raw moe_conv_res attn_read "
                         "mlp_read mix_down mix_up embed rot128_quant_i8".split())
    assert all(len(grid) == 3 and min(grid) > 0 for grid in g.values())
    assert g["rot128_quant_i8"] == (16, 1, 1) and g["embed"] == (m, 1, 1)
    assert g["mix_up"] == (288, (m + 3) // 4, 3)
    assert g["head_kt2"] == (3126, 1, 1)
    assert g["gate"][1] == g["down"][1] == m * 8
    assert g["gate"][0] * policy.gate.cols == 2 * CONFIG.expert_dim
    assert g["down"][0] * policy.down.cols == CONFIG.d_model
    if m == 1:
        assert (policy.proj6, policy.oproj) == (small.PROJ6_GEMV_C8_T256, small.OPROJ_GEMV_VEC16_C4_T128)
        assert g["proj6"] == (1075, m, 1) and g["oproj"] == (576, m, 1)
        assert policy.workspace_i32_elements == 0
    elif m == 2:
        assert (policy.proj6, policy.oproj) == (small.PROJ6_PANEL_SK2, small.OPROJ_GEMV_VEC16_C4_T128)
        assert g["proj6"] == (135, 2, 1) and g["oproj"] == (576, m, 1)
        assert policy.workspace_i32_elements == 275_200
    elif m <= 8:
        assert (policy.proj6, policy.oproj) == (small.PROJ6_PANEL_SK2, small.OPROJ_PANEL_SK8)
        assert policy.proj6.uses_dynamic_length_v and policy.oproj.uses_dynamic_length_v
        assert policy.workspace_i32_elements == 294_912
        assert g["proj6"] == (135, 2, 1) and g["oproj"] == (36, 8, 1)
    else:
        assert (policy.proj6.name, policy.oproj.name) == ("proj6_kt1", "oproj_kt1")
        assert g["proj6"] == (135, 1, 1) and g["oproj"] == (36, 4, 1)
    alt = small.select_dense_and_nvfp4_policy(m, allow_row_major_repack=False, opt_in_col32=True)
    if m <= 8:
        assert (policy.gate, policy.down) == (small.NVFP4_GATE_T64_COL8, small.NVFP4_DOWN_TIGHT_T128)
        assert (alt.proj6.sk, alt.oproj.sk) == (2, 8)
        assert (alt.gate, alt.down) == (small.NVFP4_GATE_T256_COL32, small.NVFP4_DOWN_T256_COL32)
        wide = small.spec_sub16_launch_grids(ctrl, CONFIG, policy=alt)
        assert wide["gate"] == wide["down"] == (72, 8 * m, 1)
    else:
        assert alt == policy and not policy.gate.tight_grid and not policy.down.tight_grid


@pytest.mark.parametrize("m", (1, 2, 4, 8))
def test_alternate_gemv_layouts(m):
    defaults = small.select_dense_and_nvfp4_policy(1)
    swapped = replace(defaults, live_rows=m, logical_bucket=m, nvfp4_y_cap=8*m,
                      proj6=defaults.oproj, oproj=defaults.proj6)
    g = small.spec_sub16_launch_grids(_ctrl(m), CONFIG, policy=swapped)
    assert g["proj6"] == (2150, m, 1) and g["oproj"] == (288, m, 1)


def test_physical_bounds_and_compact_streams():
    ctrl = SimpleNamespace(live_rows=5, n_streams=2, bucket_rows=32, stream_count=(2, 3, -1), active_M=0)
    assert small.validate_sub16_spec_ctrl(ctrl, physical_rows_cap=32) == (5, 32, (2, 3))
    assert small.spec_sub16_launch_grids(ctrl, CONFIG, physical_rows_cap=32)["rot128_quant_i8"] == (32, 1, 1)
    assert small.safe_nvfp4_y_cap(32, 32) == 144
    assert small.sub16_panel_tiles(1, 2) == 1 and small.sub16_panel_tiles(33, 2) == 2
    with pytest.raises(ValueError):
        small.spec_sub16_launch_grids(_ctrl(4), CONFIG, policy=small.select_dense_and_nvfp4_policy(3))
    with pytest.raises(ValueError, match="four-way"):
        small.spec_sub16_launch_grids(replace(_ctrl(16), bucket_rows=32), CONFIG)
    for grid in ((0, 1, 1), (1, 0, 1), (1, 1, -1), (1, 1), (1, True, 1)):
        with pytest.raises(ValueError):
            small.assert_nonzero_grids({"proj6": grid})
    for m, cap in ((0, 16), (-1, 16), (17, 16), (1, 8), (1, 0), (True, 16), (1, 16.)):
        with pytest.raises(ValueError):
            small.safe_nvfp4_y_cap(m, cap)


@pytest.mark.parametrize("bad", [
    dict(live_rows=0), dict(live_rows=17), dict(n_streams=0), dict(n_streams=33),
    dict(bucket_rows=2), dict(bucket_rows=6), dict(stream_count=(3,)),
    dict(n_streams=2, stream_count=(4,)), dict(n_streams=2, stream_count=(0, 4)),
    dict(n_streams=2, stream_count=(5, -1)), dict(stream_count=(4.,)),
])
def test_malformed_control(bad):
    with pytest.raises(ValueError):
        small.spec_sub16_launch_grids(replace(_ctrl(4), **bad), CONFIG)


def test_hardware_consistency():
    rates = target.M5U_REALIZED_BW_GBS
    assert rates == (1017.82, 1025.87, 1049.77)
    assert SiliconCostProfile().dram_rw_gbs == rates[2]
    main = reference_hw_knowledge("m5_ultra_80c").memory.main_level()
    assert (main.read_gbs, main.write_gbs, main.rw_gbs) == rates
    fabric = default_m5u_whole_chip_fabric()
    assert fabric.chip_bw_gbs == target.M5U_CHIP_BW_GBS == 1228.8
    assert fabric.engines[0].port_bw_gbs == target.M5U_GPU_PORT_BW_GBS == 1111.5520422825996
    rows = {p.id: p for p in HardwareCatalog.load_default().priors}
    for sku in ("m5_ultra_80c", "m5_ultra_64c"):
        p, row = target.HARDWARE_PROFILES[sku], rows[sku]
        assert (p.dram_read_gbs, p.dram_write_gbs, p.dram_rw_gbs) == rates
        assert tuple(row.params[f"dram_{kind}_gbs"].mean for kind in ("read", "write", "rw")) == rates
        assert row.params["barrier_us"].mean == target.M5U_BARRIER_US_M1 == 4.06
        assert row.params["handoff_us"].mean == target.M5U_HANDOFF_US_WARM == 38.322
        assert row.metadata.items() >= dict(
            gpu_port_bw_gbs=round(target.M5U_GPU_PORT_BW_GBS, 2), chip_bw_gbs=target.M5U_CHIP_BW_GBS,
            barrier_us_m1=4.06, barrier_us_m4=6.41, barrier_us_exec_war_m1=4.0569,
            barrier_us_device_raw_m1=4.0631, barrier_us_exec_war_m4=6.3885,
            barrier_us_device_raw_m4=6.4139, barrier_us_legacy_metal4_v1=2.7925,
            handoff_us_warm=38.322, overlapped_handoff_us=14.478,
            cold_handoff_us=273.9, cold_overlapped_handoff_us=20.5,
            graph_us_hybrid_icb4=3.3).items()
        assert row.metadata["barrier_us_m4"] == target.M5U_BARRIER_US_M4
        assert row.metadata["overlapped_handoff_us"] == target.M5U_HANDOFF_US_OVERLAPPED
        assert row.metadata["cold_handoff_us"] == target.M5U_HANDOFF_US_COLD_QUEUE


def test_legacy_calibration_files_unchanged():
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        pytest.skip("source archive has no Git baseline")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--",
                    "selkie/tables/m5_ultra_metal4_v1.json", "selkie/tables/apple10.json"],
                   cwd=root, check=True)
