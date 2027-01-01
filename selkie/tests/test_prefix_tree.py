"""Calibrated routing, static control validation and adversarial attention parity."""
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from selkie.contracts import VerificationError
from selkie.dsl import SharedPrefixAttnTile
from selkie.lower.fusion_cost import load_fusion_cost_profile_from_table
from selkie.lower.prefix_tree import (
    B300_MIG1G, FLAT_FALLBACK, L4_SM89, M5U_80C, MI300X, SINGLE_CTA_TREE,
    TWO_STAGE_CASCADE, CascadePlatformProfile, PrefixBand, PrefixTreeControlIO, attach_control_io,
    compute_amplified_p_star, compute_p_star, control_io_digest, dense_reference_attention,
    effective_prefix_len, merge_lse_states, oracle, plan_tree, query_tile_read_counts,
    select_splits, validate_tree_dag, verify,
)


def _plan(B=4, M=1, P=4096, window=None, splits=1, **kwargs):
    args = dict(profile="m5u_80c", H=32, KV=8, D=128)
    return plan_tree(range(-1, M-1), [0]*M, range(M), P, window, splits,
                     batch_size=B, **(args | kwargs))


@pytest.mark.parametrize("profile,expected", [
    (M5U_80C, [(345, 536), (72, 111), (20, 30)]),
    (MI300X, [(1845, 2582), (372, 519), (91, 126)]),
    (B300_MIG1G, [(135, 135), (30, 30), (10, 10)]),
])
def test_cached_crossovers(profile, expected):
    for b, pair in zip((4, 16, 64), expected):
        for t, star in zip((profile.barrier_low_us, profile.barrier_high_us), pair):
            assert compute_p_star(profile, R=b, F=b-1, H=32, KV=8, D=128, barrier_us=t) == star
            if b <= 16:  # Z=1, so the amplified and single-read models coincide.
                for delta in (-1, 0, 1):
                    plan = _plan(b, P=star + delta, barrier_us=t, profile=profile.name)
                    assert plan.p_star == star
                    assert plan.mode == (TWO_STAGE_CASCADE if delta > 0 else SINGLE_CTA_TREE)
                    verify(plan)


def test_spill_cost_and_l4_table():
    args = dict(R=4, F=3, H=32, KV=8, D=128)
    assert compute_p_star(M5U_80C, S=0, barrier_us=0, **args) == 0
    assert compute_p_star(M5U_80C, S=4, **args) == 551
    assert compute_p_star(M5U_80C, S=4, partial_in_dram=True, **args) == 574
    path = Path(__file__).resolve().parents[1] / "tables/nvidia_sm89.json"
    raw = load_fusion_cost_profile_from_table(path, sku="l4_24gb_sm89")
    profile = CascadePlatformProfile.from_fusion_cost_profile(raw)
    assert replace(profile, name="l4_sm89") == L4_SM89
    assert (profile.n_cu, profile.dram_read_gbs, profile.l2_gbs) == (58, 270., 1900.)
    assert profile.barrier_low_us == profile.barrier_high_us == 1.4
    assert _plan(profile=raw).p_star == _plan(profile="l4_sm89").p_star


@pytest.mark.parametrize("H,KV,D,elem,pairs", [
    (24, 8, 128, 1, [(11063, 15482), (3693, 5166)]),
    (16, 2, 256, 2, [(11069, 15487), (3697, 5170)]),
])
def test_single_stream_high_barrier(H, KV, D, elem, pairs):
    for m, (low, high) in zip((4, 8), pairs):
        options = dict(H=H, KV=KV, D=D, elem=elem, profile="mi300x",
                       branch_mode="per_branch", assumed_branches=m//2)
        assert _plan(1, m, barrier_us=5., **options).p_star == low
        for p in (1024, 2048, 4096):
            plan = _plan(1, m, p, **options)
            assert plan.p_star == high and plan.mode == SINGLE_CTA_TREE
        assert _plan(1, m, high+1, **options).mode == TWO_STAGE_CASCADE


def test_count_leaves_and_infer_geometry():
    assert _plan(1, 16, 65536).p_star == math.inf
    plan = plan_tree([-1, 0, 1, 1], [9]*4, [0, 1, 2, 2], 4096, None, 1,
                     profile=MI300X, H=24, KV=8, D=128, elem=1)
    assert (plan.batch_size, plan.bucket_m, plan.p_star) == (1, 4, 15482)
    plan = plan_tree([-1, -1, 0, 1], [1, 0, 1, 0], [5, 2, 6, 3], 4096, None, 1,
                     profile=M5U_80C, H=32, KV=8, D=128)
    assert (plan.batch_size, plan.bucket_m) == (2, 2)
    verify(plan)


@pytest.mark.parametrize("m", [4, 8])
def test_amplification_and_zero_savings(m):
    args = dict(B=4, M=m, H=16, KV=2, D=256)
    macro, z, reads = query_tile_read_counts(**args)
    # With 16 rows Pass 2 reads twice as many tiles. Four unstriped warps
    # cover 64 rows at D=256, removing the presumed prefix savings.
    assert (macro, z, reads) == (32, m, 2*m)
    assert math.isfinite(compute_amplified_p_star(MI300X, **args))
    for options in (dict(r_pass2=64), dict(z_eff=reads), dict(z_eff=reads+1)):
        plan = _plan(**args, **options, P=65536, profile=MI300X, splits=4)
        assert plan.mode == SINGLE_CTA_TREE and plan.splits == 1
        assert plan.reason == "no_prefix_read_savings" and plan.p_star == math.inf
    assert _plan(**args, P=65536, r_pass2=16).mode == TWO_STAGE_CASCADE


def test_amplified_threshold_with_canonical_offset():
    # Z=4 and B_A=16. The canonical start moves the threshold by 128 tokens.
    star = compute_p_star(M5U_80C, R=64, F=12, H=32, KV=8, D=128, S=4)
    for delta in (-1, 0, 1):
        plan = _plan(16, 4, 128+star+delta, canon_lo=128, splits=4)
        assert plan.p_star == star and plan.p_eff == star+delta
        assert plan.pass0_skipped == (delta <= 0)


@pytest.mark.parametrize("s", [1024, 1536, 2048])
def test_per_visit_window_clipping(s):
    sliding = _plan(16, window=1024, suffix_len=s, splits=4)
    assert sliding.p_eff == 0 and sliding.pass0_skipped
    assert sliding.reason == "empty_effective_prefix"
    assert sliding.mode == SINGLE_CTA_TREE and sliding.splits == 1
    assert _plan(16, suffix_len=s).mode == TWO_STAGE_CASCADE
    assert effective_prefix_len(4096, 768, 1024, 512) == 256
    assert effective_prefix_len(4096, s, None, 512) == 3584
    assert effective_prefix_len(32, 0, 1024, 64) == 0


def test_split_guard():
    assert select_splits(4, 8, 19, 80) == 4
    assert select_splits(4, 8, 20, 80) == 1
    args = dict(B=64, M=4, P=4096, suffix_len=128, splits=4)
    large = _plan(**args, profile=M5U_80C)
    assert (large.z_tiles, large.b_a_reads, large.splits) == (16, 64, 4)
    verify(large)
    small = _plan(**args, profile=B300_MIG1G)
    assert small.splits == 1 and small.mode == TWO_STAGE_CASCADE
    with pytest.raises(VerificationError):
        _plan(**args, profile=B300_MIG1G, allow_split_clamp=False)
    forged = replace(small, splits=4)
    with pytest.raises(VerificationError):
        verify(forged)
    verify(forged, enforce_split_guard=False)
    with pytest.raises(VerificationError):
        verify(large, profile=B300_MIG1G)


@pytest.mark.parametrize("parents,streams,positions", [
    ([], [], []), ([-1], [], [0]), ([0], [0], [0]), ([1, 0], [0, 0], [0, 1]),
    ([1, 2, 0], [0]*3, [0, 1, 2]), ([-1, 0], [0, 1], [0, 1]),
    ([-1, 0], [0, 0], [3, 3]), ([-1], [-1], [0]), ([-1], [0], [-1]),
    ([-2], [0], [0]), ([1], [0], [0]), ([False], [0], [0]),
    ([-1], [True], [0]), ([-1], [0], [1.5]),
])
def test_bad_dag(parents, streams, positions):
    with pytest.raises(VerificationError):
        validate_tree_dag(parents, streams, positions)


@pytest.mark.parametrize("options", [
    dict(cascade_levels=9), dict(P=-1), dict(suffix_len=-1), dict(canon_lo=-1),
    dict(window=0), dict(bucket_m=33), dict(splits=0), dict(splits=65),
    dict(D=48), dict(D=288), dict(KV=3), dict(M=33), dict(elem=True),
])
def test_illegal_geometry(options):
    with pytest.raises(VerificationError):
        _plan(**options)


@pytest.mark.parametrize("levels", [3, 8])
def test_extended_geometry(levels):
    bands = tuple(PrefixBand(0, 4, i, i + 1, i) for i in range(levels - 1))
    plan = _plan(P=levels - 1, M=32, bucket_m=32, splits=64, cascade_levels=levels, bands=bands)
    assert plan.abi_version == 3 and plan.physical_passes == 2
    verify(plan)
    verify(_plan(M=17, splits=33))


def test_tiles_and_verify():
    tile = SharedPrefixAttnTile("attention", suffix_mode="fallback")
    flat = _plan(tile=tile, splits=4)
    assert flat.mode == FLAT_FALLBACK and flat.splits == 1
    verify(flat)
    grouped = replace(tile, suffix_mode="stream_grouped_cascade", shared_only=False)
    plan = _plan(tile=grouped)
    assert plan.mode == TWO_STAGE_CASCADE
    assert plan.abi_version == 2
    for changes in (dict(p_eff=1), dict(z_tiles=2), dict(mode="other"), dict(splits=65), dict(splits=33),
                    dict(mode=SINGLE_CTA_TREE), dict(head_dim=257), dict(window=-1)):
        with pytest.raises(VerificationError):
            verify(replace(plan, **changes))
    with pytest.raises(VerificationError):
        verify(plan, tape=object())


_CTRL = PrefixTreeControlIO(3, (2,), (1,), (3,), (1, 3, 5))


@pytest.mark.parametrize("changes", [
    dict(bucket_m=33), dict(bucket_m=True), dict(plen=(-1,)), dict(slen_committed=(-1,)),
    dict(active_m=(-1,)), dict(active_m=(4,)), dict(plen=[2]), dict(active_m=(False,)),
    dict(plen=(2, 3)), dict(tree_mask=(1, 3)), dict(tree_mask=(1, 3, 2**64)),
    dict(tree_mask=(1, 4, 5)), dict(tree_mask=(1, 3, -1)), dict(tree_mask=(1, True, 5)),
])
def test_invalid_control(changes):
    with pytest.raises(VerificationError):
        replace(_CTRL, **changes)


def test_control_and_legacy_digest():
    ctrl = _CTRL
    assert PrefixTreeControlIO.unpack(ctrl.pack()) == ctrl
    assert control_io_digest(ctrl) == hashlib.sha256(ctrl.pack()).hexdigest()
    assert control_io_digest(None) is None
    original = {"kernels": ["attention"], "bucket": 4}

    def encode(plan):
        return json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()

    before = encode(original)
    result = attach_control_io(original, None)
    assert result is original and encode(result) == before
    assert hashlib.sha256(encode(result)).digest() == hashlib.sha256(before).digest()
    assert encode(attach_control_io(original, ctrl)) != before and encode(original) == before
    plan = plan_tree([-1, 0, 0], [0]*3, [2, 3, 3], 2, None, 1, suffix_len=1,
                     control_io=ctrl, profile=M5U_80C, H=4, KV=2, D=32)
    verify(plan)
    for bad in (replace(ctrl, tree_mask=(1, 3, 7)), replace(ctrl, plen=(3,)),
                replace(ctrl, slen_committed=(2,)), PrefixTreeControlIO(1, (0,), (0,), (0,), (0,))):
        with pytest.raises(VerificationError):
            verify(replace(plan, control_io=bad))


def _inputs(plan, seed=42):
    rng = np.random.default_rng(seed)
    b, m, h, k, d = plan.batch_size, plan.bucket_m, plan.n_heads, plan.kv_heads, plan.head_dim
    prefix = (plan.prefix, k, d)
    suffix = (b, plan.suffix_len+m, k, d)
    return tuple(rng.normal(size=shape) for shape in ((b, m, h, d), prefix, prefix, suffix, suffix))


def _parity(plan, arrays, *, buffers=None, **kwargs):
    expected, ref_lse = dense_reference_attention(plan, *arrays, **kwargs)
    live = np.isfinite(ref_lse)
    for dtype, limit in ((np.float64, 1.e-13), (np.float32, 1.e-5)):
        for staged in (True, False):
            output, lse = oracle(plan, *arrays, **kwargs, dtype=dtype, use_two_stage=staged,
                                 poisoned_partials=buffers)
            assert output.dtype == lse.dtype == dtype
            assert np.isfinite(output).all() and np.isneginf(lse[~live]).all()
            assert (output[~live] == 0).all()
            err = np.max(np.abs(output - expected))
            log_err = np.max(np.abs(lse[live] - ref_lse[live]), initial=0.)
            assert err < limit and log_err < limit
            print(dtype.__name__, staged, "output", err, "lse", log_err)


def _poison(plan, kv_first, dtype=np.float64):
    B, M, H, K, S = plan.batch_size, plan.bucket_m, plan.n_heads, plan.kv_heads, plan.splits
    shape = (K, S, B, M, H//K) if kv_first else (B, S, M, H)
    return (np.full(shape, 999., dtype), np.full(shape, 1.e4, dtype),
            np.full(shape+(plan.head_dim,), np.nan, dtype))


@pytest.mark.parametrize("lo,window,kv_first", [(0, None, True), (512, None, False), (512, 1024, True)])
def test_ragged_poison_and_sink(lo, window, kv_first):
    active = (1, 3, 8, 16)
    masks = tuple((1 << (m+1))-1 if m < n else 0 for n in active for m in range(16))
    ctrl = PrefixTreeControlIO(16, (0, 512, 0, 2048), (0, 5, 19, 64), active, masks)
    plan = _plan(4, 16, 2048, window, 4, control_io=ctrl, canon_lo=lo, suffix_len=64,
                 profile=B300_MIG1G, H=8, KV=2, D=32)
    assert plan.mode == TWO_STAGE_CASCADE and plan.splits == 4
    arrays = _inputs(plan)
    for b, n in enumerate(active):
        for x in arrays[3:]:
            x[b, ctrl.slen_committed[b]+n:] = np.nan
    buffers = _poison(plan, kv_first, np.float64 if kv_first else np.float32)
    _parity(plan, arrays, buffers=buffers, sink=np.linspace(-2, 2, plan.n_heads))
    for b, n in enumerate(active):
        m, l, o = (x[:, :, b].swapaxes(1, 2) if kv_first else x[b] for x in buffers)
        start = 0 if ctrl.plen[b] <= lo else n
        assert (m[:, start:] == 999.).all() and (l[:, start:] == 1.e4).all()
        assert np.isnan(o[:, start:]).all()
        if start:
            assert np.isfinite(o[:, :start]).all() and (l[:, :start] < 1.e4).all()


def test_clipped_prefix_leaves_poison_untouched():
    plan = _plan(2, 4, 16, 8, suffix_len=10, H=4, KV=2, D=32)
    ctrl = PrefixTreeControlIO(4, (16, 16), (10, 2), (4, 4), (1, 3, 7, 15)*2)
    buffers = _poison(plan, False)
    _parity(plan, _inputs(plan), buffers=buffers, control_io=ctrl)
    m, mass, num = buffers
    assert (m[0] == 999.).all() and (mass[0] == 1.e4).all() and np.isnan(num[0]).all()
    assert np.isfinite(num[1]).all()


@pytest.mark.parametrize("window,s", [(None, 0), (8, 2), (8, 10), (1, 0)])
def test_window_boundaries(window, s):
    plan = _plan(2, 4, 16, window, suffix_len=s, H=2, KV=1, D=32)
    arrays = _inputs(plan)
    _parity(plan, arrays)
    q, pk, pv, sk, sv = arrays
    q.fill(0.)
    pv.fill(1.)
    sv.fill(0.)
    result, _ = oracle(plan, q, pk, pv, sk, sv)
    for m in range(4):
        length = 16+s+m+1 if window is None else min(window, 16+s+m+1)
        assert result[0, m, 0, 0] == pytest.approx(max(0, length-s-m-1)/length)


def test_fork_masks_and_logical_positions():
    plan = plan_tree([-1, 0, 0, 2], [0]*4, [20, 21, 21, 22], 0, 2, 1,
                     H=2, KV=1, D=32, profile=MI300X)
    arrays = _inputs(plan)
    arrays[0].fill(0.)
    arrays[-1][0, :, 0] = np.array([1., 1000., 3., 7.])[:, None]
    _parity(plan, arrays)
    output, _ = oracle(plan, *arrays)
    np.testing.assert_array_equal(output[0, :, 0, 0], [1., 500.5, 2., 5.])
    _parity(plan, arrays, active=[[1, 0, 1, 0]])
    _parity(plan, arrays, active=[2])


def test_empty_rows_and_zero_mass_merge():
    ctrl = PrefixTreeControlIO(2, (0, 0), (0, 0), (0, 1), (0, 0, 0, 0))
    plan = _plan(2, 2, 0, control_io=ctrl, H=2, KV=1, D=32)
    with np.errstate(all="raise"):
        output, lse = oracle(plan, *_inputs(plan))
        assert not output.any() and np.isneginf(lse).all()
        out, log_z = merge_lse_states([-np.inf, 999.], [1.e4, 0.], np.full((2, 32), np.nan))
        assert not out.any() and log_z == -np.inf
        out, log_z = merge_lse_states([-np.inf, 1., 1.], [1., 1., 2.], [[np.nan], [1.], [5.]])
        assert out.item() == 2. and log_z == pytest.approx(1.+math.log(3.))
    _parity(plan, _inputs(plan), sink=[-2., 2.])


@pytest.mark.parametrize("key", [-1.e38, -np.inf, 0.])
def test_extreme_and_empty_splits(key):
    # With one token spread over four splits, the first three have no mass.
    plan = _plan(2, 1, 1, H=2, KV=1, D=32, splits=4, delta_t_occ_us=6.5)
    assert plan.mode == TWO_STAGE_CASCADE and plan.splits == 4
    arrays = _inputs(plan)
    q, pk, pv, sk, sv = arrays
    q.fill(1.)
    pk.fill(key)
    sk.fill(key)
    sk[1].fill(0.)
    for dtype in (np.float32, np.float64):
        buffers = _poison(plan, False)
        with np.errstate(all="raise"):
            output, lse = oracle(plan, *arrays, dtype=dtype, poisoned_partials=buffers)
        m, l, o = buffers
        assert np.isneginf(m[:, :3]).all() and not l[:, :3].any() and not o[:, :3].any()
        assert np.isfinite(output).all() and np.isfinite(lse[1]).all()
        if key == -np.inf:
            assert np.isneginf(lse[0]).all() and not output[0].any()
        else:
            assert np.isfinite(lse).all()
        expected, _ = dense_reference_attention(plan, *arrays)
        np.testing.assert_allclose(output, expected, rtol=0, atol=1.e-6 if dtype == np.float32 else 1.e-13)
