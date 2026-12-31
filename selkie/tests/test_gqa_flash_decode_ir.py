"""CPU-only contracts for grouped decode, including replay of the Wave 44 live sweep."""
from dataclasses import replace

import numpy as np
import pytest

from selkie import resolve_profile
from selkie.lower import gqa_flash_decode as gqa, hw_solver, plan, prefix_tree
from selkie.numeric import bf16_fence_np
from selkie.tests.graphs import routed_block


def _ir(batch=1, ctx=4096, **changes):
    return replace(gqa.GQAFlashDecodeIR(batch, 1, 8, 4, 128, 128, gqa.Disjoint(None, None),
                                         gqa.KVCodec("bf16"), capacity=ctx), **changes)


# Median microseconds from live_gqa_summary.json, rounded to six decimal places.
# BSHD, H_q=32, H_kv=8, D=128, BF16 KV and FP32 query/output.
L4_LIVE_SWEEP_US = {
    (1, 512): {1: 56.928001, 2: 32.032002, 3: 24.080001, 4: 19.359, 8: 15.152, 16: 17.247999},
    (1, 1024): {1: 109.439999, 2: 58.591999, 3: 41.728001, 4: 32.864001, 8: 23.424, 16: 25.212999},
    (1, 4096): {1: 422.912002, 2: 216.703996, 3: 147.584006, 4: 112.640001, 8: 73.215999, 16: 73.472001},
    (3, 512): {1: 57.746287, 2: 33.024, 3: 30.244572, 4: 29.878857, 8: 31.378286, 16: 34.194286},
    (3, 1024): {1: 113.810284, 2: 61.14743, 3: 54.710857, 4: 54.345144, 8: 56.100573, 16: 58.514284},
    (3, 4096): {1: 460.458676, 2: 237.568001, 3: 204.117338, 4: 200.703998, 8: 204.117338, 16: 205.482662},
    (4, 512): {1: 61.184, 2: 39.423998, 3: 38.527999, 4: 38.272001, 8: 45.885999, 16: 44.096},
    (4, 1024): {1: 119.935997, 2: 73.472001, 3: 70.912004, 4: 70.643999, 8: 83.967999, 16: 78.336},
    (4, 4096): {1: 490.49601, 2: 284.671992, 3: 268.287987, 4: 267.264009, 8: 319.487989, 16: 288.767993},
    (8, 512): {1: 75.392, 2: 70.784003, 3: 72.191998, 4: 84.991999, 8: 77.312, 16: 77.055998},
    (8, 1024): {1: 145.408005, 2: 135.168001, 3: 137.216002, 4: 163.072005, 8: 145.919994, 16: 141.568005},
    (8, 4096): {1: 616.447985, 2: 525.312006, 3: 530.94399, 4: 646.655977, 8: 571.392, 16: 545.27998},
    (16, 512): {1: 134.911999, 2: 168.704003, 3: 138.751999, 4: 150.015995, 8: 141.056001, 16: 143.871993},
    (16, 1024): {1: 267.264009, 2: 338.432014, 3: 271.872014, 4: 292.351991, 8: 279.040009, 16: 288.25599},
    (16, 4096): {1: 1039.360046, 2: 1307.136059, 3: 1054.20804, 4: 1138.687968, 8: 1075.711966, 16: 1082.88002},
}

B300_MIG_LIVE_SWEEP_US = {
    (1, 512): {1: 59.349999, 2: 32.824501, 3: 25.7235, 4: 20.474499, 8: 16.163999, 16: 21.0965},
    (1, 1024): {1: 114.736997, 2: 60.729001, 3: 45.666002, 4: 35.599999, 8: 25.551001, 16: 30.619999},
    (1, 4096): {1: 445.807993, 2: 226.940006, 3: 167.152002, 4: 126.739994, 8: 80.119997, 16: 85.479997},
    (3, 512): {1: 63.889142, 2: 38.07543, 3: 30.924571, 4: 41.050285, 8: 38.986287, 16: 48.05143},
    (3, 1024): {1: 124.198854, 2: 70.420572, 3: 54.905142, 4: 73.405717, 8: 65.536001, 16: 75.019428},
    (3, 4096): {1: 487.530669, 2: 263.018668, 3: 198.645333, 4: 266.122659, 8: 220.447997, 16: 231.05067},
    (4, 512): {1: 64.039998, 2: 42.275999, 3: 52.556001, 4: 45.566, 8: 50.705999, 16: 61.416},
    (4, 1024): {1: 124.675997, 2: 78.639999, 3: 95.204003, 4: 81.923999, 8: 86.511999, 16: 97.644001},
    (4, 4096): {1: 488.335997, 2: 293.888003, 3: 352.176011, 4: 297.904015, 8: 294.063985, 16: 302.928001},
    (8, 512): {1: 76.852001, 2: 81.955999, 3: 83.287999, 4: 86.003996, 8: 96.224003, 16: 114.607997},
    (8, 1024): {1: 147.983998, 2: 154.088005, 3: 151.976004, 4: 155.599996, 8: 165.271997, 16: 182.871997},
    (8, 4096): {1: 570.079982, 2: 579.11998, 3: 557.039976, 4: 563.968003, 8: 565.024018, 16: 570.047975},
    (16, 512): {1: 151.327997, 2: 156.192005, 3: 162.791997, 4: 165.455997, 8: 182.768002, 16: 224.176005},
    (16, 1024): {1: 293.680012, 2: 293.615997, 3: 297.728002, 4: 300.992012, 8: 315.055996, 16: 357.968003},
    (16, 4096): {1: 1133.936048, 2: 1104.480028, 3: 1096.063972, 4: 1090.991974, 8: 1075.327992, 16: 1121.055961},
}


@pytest.mark.parametrize("resources,sweep,exact,mean_gap,max_gap", [
    (gqa.l4_resources(), L4_LIVE_SWEEP_US, 12, .181282, 1.700684),
    (gqa.b300_mig_resources(), B300_MIG_LIVE_SWEEP_US, 13, .157517, 2.340946),
])
def test_live_sweep(resources, sweep, exact, mean_gap, max_gap):
    gaps = []
    for (b, ctx), times in sweep.items():
        schedule = gqa.select_split_kv(_ir(b, ctx), resources, candidate_splits=tuple(times))
        gaps.append(100 * (times[schedule.split_k] / min(times.values()) - 1))
    assert len(gaps) == 15 and gaps.count(0.) == exact
    assert np.mean(gaps) <= 5 and max(gaps) <= 10
    assert np.mean(gaps) == pytest.approx(mean_gap, abs=1e-6)
    assert max(gaps) == pytest.approx(max_gap, abs=1e-6)


@pytest.mark.parametrize("resources,batch,ctx,expected", [
    (gqa.l4_resources(), 16, 4096, 1),
    (gqa.b300_mig_resources(), 3, 4096, 3),
    (gqa.b300_mig_resources(), 4, 512, 2),
    (gqa.b300_mig_resources(), 4, 4096, 2),
])
@pytest.mark.parametrize("candidates", [(1, 2, 3, 4, 8, 16), None])
def test_wave_cliffs(resources, batch, ctx, expected, candidates):
    assert gqa.select_split_kv(_ir(batch, ctx), resources, candidate_splits=candidates).split_k == expected


def test_full_domain_extrapolation():
    # At B=4, 9 splits fill exactly four 72-CTA waves. This split was never timed.
    resources = gqa.b300_mig_resources()
    ir = _ir(4, 4096)
    full = gqa.select_split_kv(ir, resources, candidate_splits=range(1, 17))
    assert (full.split_k, full.waves, full.phi) == (9, 4, 1.)
    assert full == gqa.select_split_kv(ir, replace(resources, calibrated_splits=()))
    assert full.estimated_us < gqa.select_split_kv(ir, resources).estimated_us


def test_mig_miscalibration_regressions():
    resources = gqa.b300_mig_resources()
    times = B300_MIG_LIVE_SWEEP_US[4, 512]
    wrong_cache = resources.with_driver_overrides(driver_l2_bytes=32 * 2**20)
    miss = gqa.select_split_kv(_ir(4, 512), wrong_cache, candidate_splits=tuple(times))
    assert miss.split_k == 1
    assert 100 * (times[miss.split_k] / min(times.values()) - 1) == pytest.approx(51.5, abs=.05)
    no_drain = replace(resources, tau_cta_us=0.)
    ir = _ir(16, 1024)
    assert gqa.select_split_kv(ir, no_drain, candidate_splits=tuple(times)).split_k == 16
    assert gqa.select_split_kv(ir, resources, candidate_splits=tuple(times)).split_k == 1


def test_live_resources():
    profile = resolve_profile("l4_24gb_sm89")
    hw = profile.knowledge
    overrides = dict(driver_l2_bytes=15_859_712, driver_n_cu=18, occ_actual=1)
    for source in (profile, hw):
        res = hw_solver.live_decode_resources(source, **overrides)
        assert res.l2_bytes == hw.memory.outer_cache().full_hit_bytes
        assert res.n_cu == hw.execution.cores and res.dram_gbps == hw.memory.main_level().read_gbs
        assert res.l2_gbps == hw.memory.outer_cache().read_gbs
        assert res.effective_l2_bytes == 15_859_712 and res.effective_n_cu == 18
        assert res.effective_occ == res.effective_occ_bw_sat == 1
        assert hw_solver.select_split_kv(_ir(), res).c_wave == 18
    base = gqa.l4_resources()
    live = base.with_driver_overrides(**overrides)
    assert live.effective_occ_bw_sat == 1 and live.effective_l2_bytes == 15_859_712
    assert live.with_driver_overrides(occ_actual=4).effective_n_cu == 18
    assert base.effective_n_cu == 58 and base.effective_occ_bw_sat == 2


@pytest.mark.parametrize("batch,occ,expected", [(38, 1, 1), (38, 2, 2), (57, 2, 1)])
def test_occupancy_boundary(batch, occ, expected):
    res = gqa.mi300x_resources()
    assert res.occ_target == 2 and gqa.mi300x_resources(128).occ_target == 4
    s = gqa.select_split_kv(_ir(batch, 512), res.with_driver_overrides(occ_actual=occ))
    assert (s.n0, s.c_wave, s.split_k) == (batch * 8, 304 * occ, expected)


def test_kv_alias_and_scales():
    codec = gqa.fp8_e4m3fn_codec(.125, .25, 32)
    assert (codec.k_scale, codec.v_scale, codec.group_size) == (.125, .25, 32)
    assert [gqa.KVCodec(name).bytes_per_elem for name in
            ("bf16", "fp16", "f32", "fp8", "fp8_e4m3fn", "int8", "q4", "q4_g64")] == [
                2., 2., 4., 1., 1., 1., .5, .5]
    alias = gqa.ConcatAliased(None, None, 512)
    ir = _ir(d_k=576, d_v=512, kv_source=alias)
    assert ir.regime == "tensor_core" and ir.effective_logit_scale == 1 / 24
    disjoint = gqa.Disjoint(None, None)
    assert alias.is_aliased and not disjoint.is_aliased
    assert alias.kv_bytes_per_token(576, 512, codec) == 576
    assert disjoint.kv_bytes_per_token(576, 512, codec) / 576 == pytest.approx(1.888888889)
    with pytest.raises(ValueError):
        replace(ir, kv_source=replace(alias, latent_v_offset=65))
    with pytest.raises(ValueError):
        replace(ir, d_v=511)


@pytest.mark.parametrize("kwargs", [dict(dtype="bad"), dict(group_size=True), dict(k_scale=0),
                                    dict(k_scale=np.nan), dict(v_scale=np.inf), dict(scale_kind="batch")])
def test_invalid_codec(kwargs):
    with pytest.raises(ValueError):
        replace(gqa.KVCodec("bf16"), **kwargs)


@pytest.mark.parametrize("kwargs", [dict(g_tile=5), dict(g_tile=3), dict(batch=True), dict(d_k=0),
                                    dict(logit_scale=np.nan), dict(window=-1), dict(layout="paged"),
                                    dict(paged_kv=gqa.PagedKV(16, 2)), dict(n_sink_tokens=-1)])
def test_invalid_ir(kwargs):
    with pytest.raises(ValueError):
        _ir(**kwargs)


@pytest.mark.parametrize("kwargs", [dict(occ_actual=0), dict(driver_l2_bytes=-1), dict(n_cu=0),
                                    dict(tau_cta_us=-1), dict(l2_scale=2.1), dict(l2_gbps=np.inf)])
def test_invalid_resources(kwargs):
    with pytest.raises(ValueError):
        replace(gqa.l4_resources(), **kwargs)


def test_page_order_and_cache_specialization():
    page = gqa.PagedKV(16, 8)
    other = replace(page, order="PHSD")
    assert page.paged_address(2, 5, 3, 1, h_kv=8, head_dim=64) == ((2 * 16 + 5) * 8 + 3) * 64 + 1
    assert other.paged_address(2, 5, 3, 1, h_kv=8, head_dim=64) == ((2 * 8 + 3) * 16 + 5) * 64 + 1
    with pytest.raises(ValueError):
        other.paged_address(8, 0, 0, 0, h_kv=8, head_dim=64)
    ir = _ir(layout="paged", paged_kv=page, window=16, ring_capacity=128)
    s = gqa.select_split_kv(ir, gqa.l4_resources())

    def key(op, controls=None):
        return gqa.compile_cache_key(op, s, arch="sm_89", controls=controls)

    a, b = gqa.DecodeControls(*range(7)), gqa.DecodeControls(*range(7, 14))
    assert len(key(ir)) == 64 and key(ir) == key(ir, a) == key(ir, b)
    assert key(ir) == key(replace(ir, batch=2, capacity=8192, window=8, ring_capacity=256))
    for change in (dict(gate=True), dict(sink=0.), dict(paged_kv=other), dict(window=0),
                   dict(kv_codec=gqa.fp8_e4m3fn_codec())):
        assert key(ir) != key(replace(ir, **change))


@pytest.mark.parametrize("group,tile,groups", [(1, 1, 1), (2, 2, 1), (3, 3, 1), (4, 4, 1),
                                               (5, 4, 2), (6, 4, 2), (7, 4, 2), (8, 4, 2)])
def test_one_kv_read_per_group(group, tile, groups):
    ir = _ir(3, group_size=group)
    assert ir.regime == "simt_subwarp" and ir.recommended_g_cta() == (tile, groups)
    s = gqa.select_split_kv(ir, gqa.l4_resources())
    assert s.n0 == ir.batch * ir.h_kv and s.head_groups_per_cta == groups
    assert ir.h_q == ir.h_kv * group


def test_regimes_and_candidate_limits():
    assert _ir(group_size=9).regime == _ir(m_tokens=4).regime == "tensor_core"
    assert _ir(group_size=32).recommended_g_cta() == (16, 2)
    assert _ir(group_size=8, g_tile=2).recommended_g_cta() == (2, 4)
    res = gqa.l4_resources()
    assert gqa.select_split_kv(_ir(ctx=127), res).split_k == 1
    assert gqa.select_split_kv(_ir(ctx=512), res, page_size=64, s_cta=48,
                               candidate_splits=[0, True, 1.5, 3]).split_k == 1
    s = gqa.select_split_kv(_ir(), res, candidate_splits=[7])
    assert s.split_k == 7 and s.workspace_bytes == 7 * 32 * 130 * 4
    with pytest.raises(ValueError):
        gqa.select_split_kv(_ir(ctx=0), res)


def test_cascade_single_split_still_needs_workspace():
    tree = prefix_tree.plan_tree([-1]*4, [0]*4, [0]*4, 4096, None, 1,
                                 profile=prefix_tree.L4_SM89, H=32, KV=8, D=128)
    assert tree.mode == prefix_tree.TWO_STAGE_CASCADE
    ir = _ir(m_tokens=4, prefix_plan=tree)
    s = gqa.select_split_kv(ir, gqa.l4_resources(), candidate_splits=[1])
    assert s.route == "cascade" and not s.complete_row_owned_by_one_cta and not s.direct_write
    assert s.workspace_bytes == 4 * 32 * 130 * 4
    assert gqa.select_split_kv(_ir(), gqa.l4_resources(), cascade_prefix_bytes=123).workspace_bytes == 123
    for changes in (dict(workspace_bytes=0), dict(direct_write=True), dict(g_cta=5),
                    dict(merge_order="descending"), dict(route="direct")):
        with pytest.raises(ValueError):
            replace(s, **changes)


def test_direct_and_split_launches():
    physical = plan.lower(routed_block(max_batch=2))
    direct = plan.cuda_launches(physical, "sm89", 4, 1, decode_route="direct")["l0.context"]
    assert [(k.kernel_name, k.route, k.workspace_bytes) for k in direct] == [
        ("selkie_flash_decode", "direct", 0)]
    for count in (1, 2, 16):
        stages = plan.cuda_launches(physical, "sm89", 4, count)["l0.context"]
        assert [k.kernel_name for k in stages] == ["selkie_flash_decode", "selkie_flash_merge"]
        assert all(k.route == "split" and k.workspace_bytes == 8 * 2 * count * 34 * 4 for k in stages)
    with pytest.raises(ValueError):
        plan.cuda_launches(physical, "sm89", 4, 2, decode_route="direct")
    plan.verify_cuda_flash(32, 8, 576, "bf16", d_v=512)
    with pytest.raises(ValueError):
        plan.verify_cuda_flash(32, 8, 576, "bf16")
    for invalid in (0, True, 513):
        with pytest.raises(ValueError):
            plan.verify_cuda_flash(32, 8, 128, "bf16", d_v=invalid)


def test_zero_mass_states_and_ascending_merge():
    empty = gqa.OnlineLSEState(np.nan, 0., np.array([np.nan, -0.]))
    with np.errstate(invalid="raise"):
        state = gqa.combine_states(empty, empty)
        y, lse = gqa.merge_partials_ascending([empty] * 16, gate=np.array([-1., -1.]))
    assert state.m == lse == -np.inf and state.l == 0.
    for values in (state.u, y):
        assert np.all(values == 0.) and not np.any(np.signbit(values))

    # Non-associative FP32 sum distinguishes ascending order from a reverse fold.
    partials = [gqa.OnlineLSEState(np.float32(0), np.float32(1), np.array([x], np.float32))
                for x in (1e8, -1e8, 1)]
    y, lse = gqa.merge_partials_ascending(partials)
    assert y[0] == np.float32(1 / 3) and lse == pytest.approx(np.log(3))
    batched = gqa.OnlineLSEState(np.array([0., np.nan]), np.array([1., 0.]),
                                 np.array([[2., 3.], [np.nan, np.nan]]))
    merged = gqa.combine_states(batched, batched)
    np.testing.assert_array_equal(merged.u, [[4., 6.], [0., 0.]])
    np.testing.assert_array_equal(merged.m, [0., -np.inf])


def test_short_span_empty_rows_and_single_sink_epilogue():
    q = np.zeros((2, 4))
    k = np.zeros((3, 4))
    v = np.array([[1., 2.], [3., 4.], [5., 6.]])
    options = dict(positions=[-1, 2], gate=np.array([-1., 2.]))
    y = gqa.flash_decode_split_fp32(q, k, v, split_k=16, **options)
    assert np.all(y[0] == 0.) and not np.signbit(y[0]).any()
    np.testing.assert_array_equal(y[1], [-3., 8.])
    options.update(sink_logit=0.)
    ref = gqa.flash_decode_reference_fp64(q, k, v, **options)
    split = gqa.flash_decode_split_fp32(q, k, v, split_k=16, **options)
    np.testing.assert_array_equal(ref[1], [-9 / 4, 24 / 4])
    np.testing.assert_array_equal(split, ref)
    assert not np.signbit(split[0]).any()


@pytest.mark.parametrize("decode", [gqa.flash_decode_split_fp32, gqa.flash_decode_reference_fp64])
def test_visibility_before_ring_modulo(decode):
    q = np.zeros((3, 2))
    k = np.zeros((8, 2))
    v = np.arange(8)[:, None]
    y = decode(q, k, v, positions=[0, 2, 6], window=3, n_sink_tokens=2)
    np.testing.assert_allclose(y[:, 0], [0., 1., (0 + 1 + 4 + 5 + 6) / 5])
    # Logical times 6..9 are stored in slots 6, 7, 0, 1.
    ring = decode(q[0], k, v, positions=9, seq_len=10, window=4, ring_capacity=8)
    np.testing.assert_array_equal(ring, [(6 + 7 + 0 + 1) / 4])


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("std", [1., 100.])
def test_grouped_numeric_contract_and_repeats(fast, std):
    rng = np.random.default_rng(44)
    q = rng.normal(size=(2, 2, 8, 32)).astype(np.float32) * std
    k = rng.normal(size=(2, 137, 2, 32)).astype(np.float32)
    v = rng.normal(size=(2, 137, 2, 24)).astype(np.float32)
    options = dict(positions=[[0, 1], [127, 136]], seq_len=[0, 137])
    ref = gqa.flash_decode_reference_fp64(q, k, v, **options)
    result = gqa.flash_decode_split_fp32(q, k, v, **options, split_k=16, fast_exp=fast)
    repeat = gqa.flash_decode_split_fp32(q, k, v, **options, split_k=16, fast_exp=fast)
    assert result.shape == (2, 2, 8, 24)
    scores = [(k[1, :pos+1, h // 4] @ q[1, t, h]) / np.sqrt(32)
              for t, pos in enumerate([127, 136]) for h in range(8)]
    check = gqa.check_tier0_1_2_numeric_contract(
        result, ref, np.concatenate(scores), v[1], y_repeat=repeat, y_bf16=bf16_fence_np(result),
        fast_exp=fast, empty_rows=[0])
    assert check.passed and check.bit_diffs == 0 and check.max_bound_ratio <= 1, check
    assert check.details["kappa_x"] > std
    np.testing.assert_allclose(ref[1, 1, 7], gqa.flash_decode_reference_fp64(
        q[1, 1, 7], k[1, :, 1], v[1, :, 1]), rtol=1e-12)


def test_mla_parity():
    rng = np.random.default_rng(45)
    q = rng.normal(size=(2, 576))
    k = rng.normal(size=(31, 576))
    dense = gqa.flash_decode_reference_fp64(q, k, k[:, :512])
    alias = gqa.flash_decode_reference_fp64(q, k, None, aliased_v=True, d_v=512)
    y = gqa.flash_decode_split_fp32(q, k, None, split_k=16, aliased_v=True, d_v=512)
    np.testing.assert_array_equal(alias, dense)
    assert gqa.check_tier0_1_2_numeric_contract(y, dense, q @ k.T / 24, k[:, :512]).passed


def test_numeric_failure_modes():
    check = gqa.check_tier0_1_2_numeric_contract
    z = np.zeros((2, 4), np.float32)
    negative = z.copy()
    negative[0, 0] = -0.
    result = check(negative, z, [], [], y_repeat=z, empty_rows=[0])
    assert result.bit_diffs == 1 and not result.tier0_pass and not result.details["empty_positive_zero"]
    assert not check(np.full_like(z, np.nan), z, [], []).tier0_pass
    assert not check(z + 1e-5, z, [1], [1]).tier1_pass
    assert check(z + 1e-5, z, [100], [1]).tier1_pass
    assert not check(z, z, [], [], y_bf16=z + 1e-5).tier2_pass
    assert check(z, z, [], [], y_bf16=z + 7e-6).tier2_pass


def test_bf16_ordered_ulps_and_tail():
    ref = np.tile(np.array([1., -1.], np.float32), 2000)
    bits = (ref.view(np.uint32) >> 16).astype(np.uint16)
    bits[:2] += 2
    fp32 = gqa.check_tier0_1_2_numeric_contract(ref, ref, [1], ref, y_bf16=bits)
    assert fp32.max_ulp == 2 and fp32.p999_ulp == 0 and not fp32.tier2_pass
    assert gqa.check_tier0_1_2_numeric_contract(ref, ref, [1], ref, y_bf16=bits, bf16_kv=True).passed
    bits[2:] += 2
    high = gqa.check_tier0_1_2_numeric_contract(ref, ref, [1], ref, y_bf16=bits, bf16_kv=True)
    assert high.p999_ulp == 2 and not high.passed


def test_positive_v_discriminator(monkeypatch):
    rng = np.random.default_rng(46)
    q, k = rng.normal(size=(4, 64)), rng.normal(size=(257, 64))
    good = gqa.check_positivity_discriminator(q, k, d_v=24)
    assert good.passed and good.positivity_drift_over_kappa <= 1e-5
    original = gqa.flash_decode_split_fp32

    def lose_mass(q, k, v, *, split_k=1, **kwargs):
        assert .5 <= v.min() <= v.max() <= 1.5
        y = original(q, k, v, split_k=split_k, **kwargs)
        return y if split_k == 1 else y * .99

    monkeypatch.setattr(gqa, "flash_decode_split_fp32", lose_mass)
    bad = gqa.check_positivity_discriminator(q, k, d_v=24)
    assert not bad.passed and not bad.positivity_pass
