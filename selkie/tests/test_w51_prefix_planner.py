"""ABI boundaries and analytical cascade decisions, independent of a device runtime."""
from dataclasses import replace
import math
import struct

import pytest

from selkie.contracts import VerificationError
from selkie.lower import prefix_tree as pt


TC = pt.CascadePolicy("bf16_tc", "decode")


def plan(b=64, m=1, p=4096, *, profile=pt.B300_MIG1G, policy=TC, splits=64, **options):
    args = dict(H=32, KV=8, D=128, suffix_len=127, batch_size=b)
    result = pt.plan_tree(range(-1, m-1), [0]*m, range(m), p, None, splits,
                          profile=profile, policy=policy, **(args | options))
    pt.verify(result)
    return result


def decision(shape, profile=pt.B300_MIG1G, policy=TC, **kwargs):
    return pt.decide_cascade(shape, profile=profile, policy=policy, **kwargs)


def test_abi_limits_and_split_guards():
    assert (pt.MAX_TREE_DEPTH, pt.MAX_BUCKET_M, pt.MAX_SPLITS) == (8, 32, 64)
    assert (pt.LEGACY_MAX_BUCKET_M, pt.LEGACY_MAX_SPLITS) == (16, 32)
    for m in range(1, 33):
        result = plan(1, m, policy=pt.CascadePolicy("bf16_tc", "verify"))
        assert result.physical_passes == pt.PHYSICAL_CASCADE_PASSES == 2
        assert result.abi_version == 3 and result.bucket_m == m
    result = plan(4, profile=pt.B300_FULL)
    assert result.splits == 64
    for edit in (dict(splits=65), dict(physical_passes=3), dict(abi_version=2),
                 dict(abi_version=4), dict(splits=32), dict(cascade_levels=3)):
        with pytest.raises(VerificationError):
            pt.verify(replace(result, **edit))
    with pytest.raises(VerificationError):
        plan(4, m=17, abi_version=2)
    assert plan(policy=replace(TC, workspace_limit_bytes=0)).pass0_skipped
    limited = plan(policy=replace(TC, workspace_limit_bytes=2 * 64 * 32 * 130 * 4))
    assert limited.splits == 2
    with pytest.raises(VerificationError):
        pt.verify(replace(limited, splits=4))


def test_nested_bands_and_parallel_levels():
    root = pt.PrefixBand(0, 4, 0, 1024, 0)
    left, right = pt.PrefixBand(0, 2, 1024, 4096, 1), pt.PrefixBand(2, 4, 1024, 4096, 1)
    policy = pt.CascadePolicy("bf16_tc", "radix", 4)
    result = plan(4, cascade_levels=3, bands=(root, left, right), policy=policy)
    cost = decision(result, policy=policy)
    assert cost.saved_kv_bytes == (3 * 1024 + 2 * 3072) * 4096
    assert result.z_tiles == 3 and result.prefix_tile_table == ((0, 0, 0), (1, 1, 0), (1, 2, 0))
    assert cost.prefix_ctas == 3 * 8 * 2
    assert cost.partial_rw_bytes == 2 * result.prefix_partial_bytes == 2 * 8 * 2 * 4 * 32 * 130
    assert result.physical_passes == 2
    for bands in ((), (root, left), (root, replace(left, hi=4097), right),
                  (root, replace(left, lo=1023), right), (root, left, replace(right, lo=1025)),
                  (root, replace(left, level=2), right), (root, left, replace(right, stop_stream=5)),
                  (replace(root, first_stream=-1), left, right),
                  (replace(root, stop_stream=1), replace(root, first_stream=1), left, right)):
        with pytest.raises(VerificationError):
            plan(4, cascade_levels=3, bands=bands, policy=policy)


def test_device_controls_alignment_and_reserved_bits(monkeypatch):
    m = 32
    shape = plan(3, m)
    masks = tuple((1 << (i+1)) - 1 for i in range(m)) + (1,) + (0,) * 63
    ctrl = pt.PrefixTreeControlIO(m, (4, 2, 0), (3, 5, 0), (32, 1, 0), masks)
    assert pt.PrefixTreeControlIO.unpack(ctrl.pack()) == ctrl
    monkeypatch.setattr(pt.PrefixTreeControlIO, "pack", lambda _: pytest.fail("JSON used"))
    positions = tuple(range(96))
    data = pt.pack_device_controls(shape, ctrl, positions=positions)
    offset = 0
    for code, expected in (("i", ctrl.plen), ("i", (35, 6, 0)), ("i", ctrl.active_m),
                           ("i", positions), ("Q", masks)):
        fmt = f"<{len(expected)}{code}"
        assert offset % 16 == 0 and struct.unpack_from(fmt, data, offset) == expected
        end = offset + struct.calcsize(fmt)
        offset = pt.align16(end)
        assert data[end:offset] == bytes(offset-end)
    assert offset == len(data)
    assert struct.unpack_from("<Q", data, 48 + 4 * 96 + 31 * 8)[0] == 0xffffffff
    # The upper half of each 64-bit word is reserved for later bucket sizes.
    for bit in range(32, 65):
        with pytest.raises(VerificationError):
            replace(ctrl, tree_mask=masks[:31] + (masks[31] | (1 << bit),) + masks[32:])
    for bad in (positions[:-1], *[(x,) + positions[1:] for x in (-1, 2**31, True, 1.)]):
        with pytest.raises(VerificationError):
            pt.pack_device_controls(shape, ctrl, positions=bad)
    with pytest.raises(VerificationError):
        pt.pack_device_controls(replace(shape, suffix_len=2**31),
                                replace(ctrl, slen_committed=(2**31-1, 0, 0)), positions=positions)


def test_backend_limits():
    wide = plan(4, profile=pt.B300_FULL)
    pt.check_backend_compatibility(wide, "cuda_v3")
    for backend in ("cuda_v2", "metal4", "tpu_pallas", "unknown"):
        with pytest.raises(VerificationError):
            pt.check_backend_compatibility(wide, backend)
    pt.check_backend_compatibility(replace(wide, splits=32), "tpu_pallas")
    pt.check_backend_compatibility(replace(wide, splits=8, q_macro=32), "metal4")
    with pytest.raises(VerificationError):
        pt.check_backend_compatibility(replace(wide, splits=16, q_macro=32), "metal4")
    with pytest.raises(VerificationError):
        pt.check_backend_compatibility(plan(1, 32), "cuda_v2")
    with pytest.raises(VerificationError):
        pt.check_backend_compatibility(replace(wide, head_dim=256), "cuda_v3")
    pt.check_backend_compatibility(replace(wide, head_dim=256, policy=pt.CascadePolicy("simt", "verify")),
                                   "cuda_v3")


@pytest.mark.parametrize("b", [1, 4, 16, 32, 64])
@pytest.mark.parametrize("p", [0, 256, 1024, 4096])
def test_mig_near_fill(b, p):
    shape = plan(b, p=p)
    cost = decision(shape)
    if not p:
        assert shape.pass0_skipped and not cost.occupancy_only
        return
    assert cost.mode == shape.mode == pt.TWO_STAGE_CASCADE and shape.splits == 4
    assert cost.prefix_ctas == 32 * shape.z_tiles
    assert cost.phi_tile == b * 4 / (64 * shape.z_tiles)
    if b == 1:
        assert cost.occupancy_only and cost.saved_kv_bytes == 0
        assert (cost.phi_flat, cost.phi_factored, cost.f_eff) == (8/18, 32/36, 1.125)
        assert decision(shape, policy=replace(TC, allow_occupancy_only=False)).mode == pt.SINGLE_CTA_TREE
        if p == 4096:
            assert cost.predicted_speedup == pytest.approx(1.924, abs=.002)


def test_effective_ridge_and_measured_stage_timings():
    shape = plan()
    simt = decision(shape, policy=pt.CascadePolicy("simt", "decode"), effective_tflops=.831, flat_gbs=233.)
    assert simt.mode == pt.SINGLE_CTA_TREE and simt.p_star == math.inf
    assert simt.ai_flat == 4 > 831 / 233
    assert simt.f_eff == pytest.approx(-7.77858)
    assert simt.predicted_speedup == pytest.approx(.8905, abs=.0001)
    assert decision(shape, policy=pt.CascadePolicy("simt", "decode")).reason == "shared_simt"
    tc = decision(shape, effective_tflops=10.404, flat_gbs=252.5, p2_us=181.152, overlap_us=4.544)
    assert tc.mode == pt.TWO_STAGE_CASCADE and tc.f_eff == pytest.approx(57.787)
    assert 64 * tc.ai_flat / (64 - tc.f_eff) == pytest.approx(41.21, abs=.01)
    assert 64 / (64 - tc.f_eff) == pytest.approx(10.30, abs=.01)
    assert tc.predicted_speedup == pytest.approx(7.44, abs=.001)
    dram = decision(shape, effective_tflops=10.404)
    assert 64 * dram.ai_flat / (64 - dram.f_eff) == pytest.approx(12.99, abs=.01)


def test_absorbed_mla_and_cache_spill():
    shape = plan(H=128, KV=1, suffix_len=63, profile=pt.B300_FULL)
    args = dict(absorbed_mla=True, d_latent=512, d_rope=64)
    cost = decision(shape, pt.B300_FULL, **args)
    assert cost.mla_excluded and cost.mode == pt.SINGLE_CTA_TREE and cost.f_eff == 0
    assert cost.ai_flat == pytest.approx(241.78, abs=.01)
    assert cost.ai_flat > cost.ridge == pytest.approx(231.62, abs=.01)
    assert cost.partial_rw_bytes == 33_685_504 and cost.l2_spill_bytes == 0
    flat = 64 * 4160 * 1152
    assert flat / (flat - cost.saved_kv_bytes) == 32.5
    assert flat / (flat - cost.saved_kv_bytes + cost.partial_rw_bytes) == pytest.approx(7.11, abs=.01)
    assert cost.predicted_speedup == pytest.approx(.95, abs=.005)
    small = replace(pt.B300_FULL, l2_bytes=pt.B300_MIG1G.l2_bytes)
    spill = decision(shape, small, **args)
    assert spill.l2_spill_bytes == 33_685_504 - int(1.2 * small.l2_bytes)
    assert spill.predicted_speedup < cost.predicted_speedup


@pytest.mark.parametrize("hw,kv,expected", [
    (pt.B300_MIG1G, 8, (4, 4, 4, 4)), (pt.B300_MIG1G, 4, (16, 16, 8, 4)),
    (pt.L4_SM89, 8, (16, 16, 16, 8)),
])
def test_tree_split_matrix(hw, kv, expected):
    policy = pt.CascadePolicy("bf16_tc", "verify")
    for m, sk in zip((4, 8, 16, 32), expected):
        shape = plan(1, m, 1024, profile=hw, policy=policy, KV=kv, suffix_len=0)
        assert shape.splits == sk
        assert decision(shape, hw, policy).exact_pairs == 32 * (1024*m + m*(m+1)//2)


@pytest.mark.parametrize("hw,kv,admit", [
    (pt.B300_FULL, 4, False), (pt.B300_FULL, 8, True), (pt.B300_MIG1G, 4, True),
    (pt.B300_MIG1G, 8, True), (pt.L4_SM89, 4, True), (pt.L4_SM89, 8, True),
])
def test_decode_ridge_matrix(hw, kv, admit):
    shape = plan(profile=hw, KV=kv, suffix_len=63)
    cost = decision(shape, hw)
    assert cost.ai_factored == 32.5 * (32 // kv)
    assert (cost.mode == pt.TWO_STAGE_CASCADE) == admit
    assert (cost.ai_factored <= cost.ridge) == admit


def test_unknown_rates_and_invalid_profiles():
    assert plan(profile=pt.M5U_80C).reason == "missing_compute_rate"
    for rate in (0, -1, math.inf, math.nan, True):
        with pytest.raises(VerificationError):
            replace(pt.B300_FULL, bf16_tc_tflops=rate)
    for options in (dict(requested_splits=65), dict(min_keys_per_split=0), dict(workspace_limit_bytes=-1)):
        with pytest.raises(VerificationError):
            replace(TC, **options)
