"""Public profiler, post-RoPE bounds and per-episode safety regressions."""
from dataclasses import FrozenInstanceError, replace
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from selkie import ood_canary as oc
from selkie import sensitivity_profiler as sp


def digest(name):
    return sha256(name.encode()).digest()


def test_fresh_process_no_sdk_import_attempts():
    code = """
import sys
blocked = {'torch', 'mlx', 'jax', 'jaxlib', 'triton', 'cuda', 'cupy'}
hits = []
class Blocker:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in blocked:
            hits.append(fullname)
            raise ImportError(fullname)
sys.meta_path.insert(0, Blocker())
import selkie.sensitivity_profiler
import selkie.ood_canary
assert hits == [] and not blocked.intersection(sys.modules), hits
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], check=True)


def normalized_keys(n=3073, d=128):
    a = np.random.default_rng(1).normal(size=(n, d))
    a *= math.sqrt(d) / np.linalg.norm(a, axis=1)[:, None]
    return a


def test_qk_norm_cauchy_and_scout_restore():
    vectors = normalized_keys()
    q, keys = vectors[0], vectors[1:]
    legacy = oc.legacy_norm_cauchy_bound(math.sqrt(128), 128, len(keys))
    assert legacy.slack == pytest.approx(11.3137085)
    assert legacy.p_star == pytest.approx(.999967809)
    assert legacy.osc_term == 0 and legacy.bound > 1.9999
    scout = oc.KScoutIndex(keys)
    assert scout.packed_keys.shape == (1, 3072, 64)
    assert scout.packed_keys.dtype == scout.residual_codes.dtype == np.uint8
    assert scout.residual_codes.nbytes == len(keys)
    assert scout.scales.nbytes == 4 * len(keys)
    assert scout.bytes_per_token(packed_only=True) == 64
    assert scout.bandwidth_ratio_vs_bf16_kv(packed_only=True) == 8
    assert scout.bytes_per_token() == 69 and scout.bandwidth_ratio_vs_bf16_kv() == 512 / 69
    residuals = scout.residual_norms[0]
    assert np.all(residuals >= np.linalg.norm(keys - scout.reconstruct(), axis=1))
    assert 1 < residuals.mean() < 1.5
    assert 8 < legacy.slack / residuals.mean() < 10
    assert np.all(scout.score_upper(q) >= keys @ q / math.sqrt(128))
    for retained, tolerance in [(9., 1.5), (12., .3)]:
        old = oc.legacy_norm_cauchy_bound(math.sqrt(128), 128, len(keys), l_retained=retained)
        assert old.bound > tolerance
        benign = scout.evaluate_group(q, l_h=retained, tau_h=tolerance)
        assert not benign.restore_exact and benign.bound <= tolerance
        assert benign.lse_dropped >= np.logaddexp.reduce(keys @ q / math.sqrt(128))
        assert not scout.evaluate_group(q, l_h=retained, tau_h=benign.bound).restore_exact
    scout.update_token(q)
    needle = scout.evaluate_group(q, l_h=12., tau_h=.3)
    assert needle.restore_exact and needle.bound > 1.3 and needle.reason == "EXACT_BF16"


def test_omitted_opposite_values_indistinguishable_to_key_only_index():
    q = normalized_keys(1)[0]
    retained_lse = math.sqrt(128) - math.log(99.)
    # The same omitted K can carry V=+1 or V=-1. Both have exactly .99 mass.
    scout = oc.KScoutIndex(q[None])
    outputs = []
    for value in (-1., 1.):
        verdict = scout.evaluate_group(q, [0], l_h=retained_lse, tau_h=.1)
        assert verdict.p_star >= .99 and verdict.restore_exact
        outputs.append(.99 * value)
    assert outputs[1] - outputs[0] == 1.98


def test_fp32_cauchy_inputs_round_outward_before_sigmoid():
    q = np.float32(1.23)
    legacy = oc.legacy_norm_cauchy_bound(q, np.float32(1), 7, osc_delta_s_r=.125)
    slack = float(q) * math.sqrt(1 / 128)
    p = 1 / (1 + math.exp(9 - slack) / 7)
    assert legacy.slack >= slack and legacy.p_star >= p
    assert legacy.bound >= 2 * (p + math.tanh(.125 / 4))


@pytest.mark.parametrize("query,key", [
    ([1e20, 1e20], [1e20, -1e20]),  # overflowing products even though the dot cancels
    ([1e19] * 4, [2e19, 2e19, -2e19, -2e19]),  # individually finite products
    ([1e308, 0], [1e20, 0]),
    ([1., 1.], [1e308, 0]),
])
def test_uncertifiable_scout_arithmetic_forces_restore(query, key):
    index = oc.KScoutIndex(np.array([key]))
    assert index.score_upper(query)[0] == math.inf
    verdict = index.evaluate_group(query, l_h=9., tau_h=100.)
    assert verdict.restore_exact is True and verdict.bound == math.inf


def test_scout_allowance_covers_flushed_products_and_inputs():
    for q, k in [(1e-25, -1e-25), (1e-20, -1e-20), (1e-40, -1e30), (1e30, -1e-40)]:
        index = oc.KScoutIndex(np.array([[k, 0.]]))
        score = index.score_upper([q, 0.])[0]
        assert 0 <= score < math.inf


def test_fp32_tolerance_does_not_round_down_binary64_bound():
    index = oc.KScoutIndex(np.ones((1, 2)))
    args = {k: np.float32(0) for k in ("l_h", "bias_max", "v_max_sq", "osc_delta_s_r")}
    verdict = index.evaluate_group([1., 1.], [], **args, tau_h=np.float32(1.),
                                   e_v=np.float32(1.), e_arith=np.float32(2.**-30))
    assert 1 < verdict.bound < float(np.nextafter(np.float32(1.), np.float32(2.)))
    assert verdict.restore_exact is True and type(verdict.bound) is float


def test_growth_zeroes_retired_readonly_scout_views():
    index = oc.KScoutIndex(np.ones((2, 1, 8)))
    for _ in range(2):
        old = index.packed_keys, index.scales, index.residual_codes, index.residual_norms
        for view in old:
            assert view.any() and not view.flags.writeable
            with pytest.raises(ValueError):
                view.flat[0] = 0
            with pytest.raises(ValueError):
                view.setflags(write=True)
        index.update_token(np.ones((2, 8)))
        assert not any(view.any() for view in old)
        assert np.allclose(index.reconstruct(1), 1.)
    active = index.packed_keys, index.scales, index.residual_codes, index.residual_norms
    index.wipe()
    assert not any(view.any() for view in active)


@pytest.mark.parametrize("d", [2, 16, 128])
def test_scout_groups_incremental_and_wipe(d):
    keys = normalized_keys(24, d).reshape(2, 12, d).astype(np.float32)
    keys[:, 0] = 0
    index = oc.KScoutIndex(keys[:, :1], paged_kv_refs=["page"])
    index.append(keys[:, 1:-1], paged_kv_ref="middle")
    index.update_token(keys[:, -1], paged_kv_ref="last")
    assert index.paged_kv_refs == ["page", "middle", "last"]
    for g in range(2):
        khat = index.reconstruct(g)
        diff = keys[g].astype(float) - khat
        assert np.all(index.residual_norms[g] >= np.linalg.norm(diff, axis=-1))
        for q in [keys[g, 3], -keys[g, 3], *diff]:
            assert np.all(index.score_upper(q, group=g) >= keys[g] @ q / math.sqrt(d))
    packed, codes, scales = index.packed_keys, index.residual_codes, index.scales
    index.wipe()
    assert not any(x.any() for x in (packed, codes, scales))
    assert index.seq_len == 0 and not index.paged_kv_refs
    index.update_token(keys[:, -1])
    assert index.seq_len == 1


def test_empty_scout_oscillation_bias_and_fail_closed():
    q = np.ones(128)
    index = oc.KScoutIndex(q[None])
    empty = index.evaluate_group(q, [], l_h=9., tau_h=0.)
    assert empty.lse_dropped == -math.inf and empty.p_star == empty.bound == 0.
    assert not empty.restore_exact
    result = index.evaluate_group(q, [], l_h=9., tau_h=.1, v_max_sq=4., osc_delta_s_r=1., e_v=.2, e_arith=.1)
    assert result.bound >= 4 * math.tanh(.25) + .3
    assert result.restore_exact
    args = dict(l_h=20., tau_h=.5)
    assert not index.evaluate_group(q, **args).restore_exact
    invalid = index.evaluate_group(q, **args, osc_delta_s_r=-1)
    assert invalid.restore_exact and invalid.reason == "invalid_evidence"
    with pytest.raises(ValueError):
        oc.legacy_norm_cauchy_bound(1., 1., 1, osc_delta_s_r=-1.)
    assert index.evaluate_group(q, **args, bias_max=10).restore_exact
    assert index.evaluate_group(q, **args, raw_kv_retained=False).restore_exact
    missing = oc.KScoutIndex(q[None], raw_kv_retained=False)
    assert missing.evaluate_group(q, **args, raw_kv_retained=True).restore_exact
    for x in [math.inf, -math.inf, math.nan]:
        bad = np.full(128, x)
        assert oc.KScoutIndex(bad[None]).evaluate_group(q, **args).restore_exact
        assert index.evaluate_group(bad, **args).restore_exact
        assert index.evaluate_group(bad, [], **args).restore_exact
        for key in ("l_h", "tau_h", "bias_max", "osc_delta_s_r", "v_max_sq", "e_v", "e_arith"):
            assert index.evaluate_group(q, **(args | {key: x})).restore_exact


@pytest.mark.parametrize("kind", ["neg_min_entropy", "attn_spike_entropy", "sentinel_gap"])
def test_banned_canaries(kind):
    with pytest.raises(ValueError):
        oc.OodCanarySuite(np.ones(124), canary_kinds=("outlier_crest", kind))


def test_finite_sample_calibration_requires_enough_prose():
    for scores in ([0, 1], np.arange(123)):
        with pytest.raises(ValueError, match="insufficient"):
            oc.OodCanarySuite(scores)
    with pytest.raises(ValueError, match="insufficient"):
        oc.OodCanarySuite(np.arange(124), joint_cal=np.arange(498))
    suite = oc.OodCanarySuite(np.arange(124), joint_cal=np.arange(499))
    assert suite.outlier_crest_threshold == 123 and suite.joint_threshold == 498
    prose = np.arange(249)[::-1]
    threshold = oc.OodCanarySuite(prose).outlier_crest_threshold
    assert threshold == 247 and np.mean(prose > threshold) <= .008


def test_crest_budget_undiluted_by_dead_entropy_channels():
    prose = np.arange(10000) / 10000
    rng = np.random.default_rng(5)
    # Two nuisance channels have uniform ranks on prose and median ranks
    # on every needle, so neither contributes any needle discrimination.
    max_rank = np.maximum.reduce((prose, rng.permutation(prose), rng.permutation(prose)))
    suite = oc.OodCanarySuite(prose)
    safe = dict(margin_lower=1., e_upper=.1, k_scout=False)
    assert suite.budget_split == (.008, .002)
    assert suite.outlier_crest_threshold == prose[9920]
    diluted = np.quantile(max_rank, .99)
    for needle in (.993, .994, .995):
        assert max(needle, .5, .5) < diluted and needle < np.quantile(prose, 1 - .01 / 3)
        alarm = suite.evaluate(needle, **safe)
        assert alarm.reasons == ("outlier_crest",) and alarm.proxy_x == 1. and alarm.tripped
        with pytest.raises(FrozenInstanceError):
            alarm.tripped = False
    assert not suite.evaluate(.2, **safe).tripped
    assert suite.evaluate(.2, **(safe | {"k_scout": True})).reasons == ("k_scout",)
    assert suite.evaluate(math.nan, **safe).tripped
    custom = oc.OodCanarySuite(prose, total_fp_budget=.05, joint_cal=prose)
    assert custom.budget_split == pytest.approx((.04, .01))
    assert custom.evaluate(.2, joint_score=.995, **safe).tripped
    assert not custom.evaluate(.2, joint_score=.5, **safe).tripped


@pytest.mark.parametrize("margin,error", [(1., .5), (.9, .5), (-1., .1), (1., -.1), (1., -0.),
                                           (-0., 0.), (math.inf, .1), (math.nan, 0.), (1., math.inf),
                                           (1., math.nan)])
def test_margin_guard(margin, error):
    suite = oc.OodCanarySuite(np.ones(124))
    verdict = suite.evaluate(0., margin_lower=margin, e_upper=error, k_scout=False)
    assert verdict.margin_triggered and verdict.reasons == ("margin",)
    assert oc.margin_is_safe(math.nextafter(1., math.inf), .5)


def test_gqa_direct_and_two_hop_retrieval_locks():
    pk = sp.build_passkey_slice()
    base = sp.RetrievalGroupStats(.001, 1., .01)
    groups = {(l, g): base for l in range(36) for g in range(8)}
    dest = (18, sp.head_to_kv_group(14))
    assert dest == (18, 3)
    attention = np.zeros((4, 32, 32))
    attention[2, pk.answer_positions[1], pk.needle_positions] = [.02, .03]
    groups[dest] = sp.RetrievalGroupStats.from_attention(attention, pk, 1., .01)
    for l in range(24):
        if l != 18:
            groups[l, 0] = replace(base, needle_mass=.06)
    groups[24, 1] = replace(base, sensitivity_score=10.)
    groups[25, 2] = replace(base, linf_error=.65 / 4)
    attention.fill(0)
    pos = pk.needle_positions[0]
    attention[0, pos, pos - 1] = .5
    src = (5, 4)
    groups[src] = sp.RetrievalGroupStats.from_attention(attention, pk, 1., .01)
    del groups[26, 7]
    groups[27, 1] = replace(base, classified=False)
    groups[28, 1] = replace(base, linf_error=math.nan)
    matrix = {(src, dest): 2.}
    locks = sp.lock_retrieval_kv_groups(groups, qo_frobenius_to_locked=matrix)
    assert locks.per_layer_locked_groups[18] == (3,)
    assert locks.reasons[dest] == ("needle_mass",)
    assert locks.reasons[24, 1] == ("sensitivity_spike",)
    assert locks.reasons[25, 2] == ("linf_wall",)
    assert locks.reasons[src] == ("two_hop_relay",)
    for missing in [(26, 7), (27, 1), (28, 1)]:
        assert locks.reasons[missing] == ("unclassified",)
    assert locks.locked == tuple(sorted(locks.locked))
    assert .08 < locks.locked_fraction == 30 / 288 < .125
    assert len(locks.lock_digest) == 32
    again = sp.lock_retrieval_kv_groups(dict(reversed(groups.items())),
                                        qo_frobenius_to_locked=lambda a, b: matrix.get((a, b), 0.))
    assert again.lock_digest == locks.lock_digest
    assert src not in sp.lock_retrieval_kv_groups(groups).locked


def test_zero_median_and_no_cascading_relays():
    zero = sp.RetrievalGroupStats(0., 0., 0., .5)
    groups = {(i, 0): zero for i in range(4)}
    groups[3, 0] = replace(zero, needle_mass=.125)
    groups[2, 0] = replace(zero, needle_mass=.01)
    groups[0, 0] = replace(zero, sensitivity_score=.1)
    edges = {((2, 0), (3, 0)): 1., ((1, 0), (2, 0)): 100.}
    locks = sp.lock_retrieval_kv_groups(groups, num_layers=4, num_kv_groups=1, qo_frobenius_to_locked=edges)
    assert locks.locked == ((0, 0), (2, 0), (3, 0))


@pytest.mark.parametrize("destination,edge", [
    (None, 1.), (sp.RetrievalGroupStats(math.nan, 1., 0.), 1.),
    (sp.RetrievalGroupStats(.5, 1., 0., classified=False), 1.),
    (sp.RetrievalGroupStats(.5, 1., 0.), math.inf),
    (sp.RetrievalGroupStats(.5, 1., 0.), math.nan),
])
def test_relay_to_unknown_destination_or_edge_locks_source(destination, edge):
    src, dst = (0, 0), (1, 0)
    groups = {src: sp.RetrievalGroupStats(0., 1., 0., .2)}
    if destination is not None:
        groups[dst] = destination
    locks = sp.lock_retrieval_kv_groups(groups, num_layers=2, num_kv_groups=1,
                                        qo_frobenius_to_locked={(src, dst): edge})
    assert locks.locked == (src, dst) and locks.reasons[src] == ("unclassified",)
    groups[src] = replace(groups[src], prev_adj_attn=math.inf)
    assert src in sp.lock_retrieval_kv_groups(groups, num_layers=2, num_kv_groups=1).locked


def test_exclusive_ssa_prenorm_table():
    node = sp.NormNodeDescriptor(digest("p").hex(), "pre_q_norm", False, True, False, False, True, 1e-6)
    for kind in ("pre_q_norm", "pre_k_norm", "post_fork_norm_input", "pre_final_rmsnorm"):
        entry = sp.build_skip_free_prenorm_table([replace(node, op_kind=kind)])[digest("p")]
        assert entry.skip_free_prenorm and entry.nullspace_tag == "PRE_RMS_RADIAL" and entry.gamma == 1e-5
    for changes in [dict(op_kind=name) for name in ("o_proj", "down_proj", "rmsnorm_output_rsqrt")] + [
        dict(is_residual_write=True), dict(exclusive_ssa_use=False), dict(skip_bypass_exposed=True),
        dict(has_alias_escape=True), dict(row_uniform_positive_finite_scale=False),
        dict(radial_eps_over_r2=math.nan), dict(radial_eps_over_r2=.1),
    ]:
        entry = sp.build_skip_free_prenorm_table([replace(node, **changes)])[digest("p")]
        assert not entry.skip_free_prenorm and entry.nullspace_tag == "NONE" and entry.gamma == 1.
    with pytest.raises(ValueError):
        sp.build_skip_free_prenorm_table([node, node])
    for invalid in [b"short", "g" * 64, "0" * 63]:
        with pytest.raises(ValueError):
            replace(node, node_digest=invalid)


def test_kappa_and_exact_kl():
    assert sp.kappa_upper(4096, 1, 5e-324) == Fraction(2240957, 10**6)
    for m, j, ceiling in [(64, 4096, 2213479), (56, 2048, 2286784), (56, 4096, 2364591),
                          (128, 4096, 1849034)]:
        assert sp.kappa_upper(m, j, .05) == Fraction(ceiling, 10**6)
    for args in [(0, 1, .05), (56, 0, .05), (1, 4096, .05), (56, 1, 0), (56, 1, 1), (56, 1, math.nan)]:
        with pytest.raises(ValueError):
            sp.kappa_upper(*args)
    assert sp.kl_upper_mbpb(1.) == Fraction(37270415, 200000) > Fraction("186.352")
    for e in (0., .65, Fraction(1, 3)):
        exact = sp.kl_upper_mbpb(e)
        assert exact == sp.MBPB_PER_NAT * Fraction(e)**2 / 2
        assert Fraction(sp.kl_upper_mbpb_float(e)) > exact
    for e in (-1., math.nan, math.inf, True):
        with pytest.raises(ValueError):
            sp.kl_upper_mbpb(e)


@pytest.mark.parametrize("scale", [1e-200, 1e-100])
def test_tiny_weights_keep_energy_rank_and_kurtosis(scale):
    with np.errstate(all="raise"):
        record, = sp.profile_tier_a_weights({"tiny": np.array([[scale], [-scale]])})
    assert record.variance == Fraction(scale)**2 > 0 and record.bias2 == 0
    assert Fraction(record.weight.variance) >= record.variance
    assert record.weight.erank == 1. and record.weight.excess_kurtosis == -2.
    assert record.weight.spectral / scale == pytest.approx(math.sqrt(2))
    assert record.weight.frobenius / scale == pytest.approx(math.sqrt(2))
    constant, = sp.profile_tier_a_weights({"tiny": np.array([[scale], [scale]])})
    assert constant.bias2 == Fraction(scale)**2 and constant.variance == 0


def test_streamed_weight_statistics_and_site_invariants():
    weights = {"u": np.array([[1., 0.], [-1., 0.]]), "b": np.diag([4., 2.]), "kv": np.ones((2, 2, 2))}
    b, kv, u = sp.profile_tier_a_weights(iter(weights.items()), site_classes={"kv": "KV"}, escape_threshold=3.)
    assert (b.site_class, kv.site_class, u.site_class) == ("B", "KV", "U")
    assert u.bias2 == 0 and u.variance == Fraction(1, 2)
    assert float(b.bias2 + b.variance) == pytest.approx(5.)
    w = b.weight
    assert w.frobenius == math.sqrt(20) and w.spectral == pytest.approx(4.)
    assert w.erank == pytest.approx(3 / 2**(2 / 3))
    assert w.column_norms == w.row_norms == (4., 2.)
    assert w.mean == 1.5 and w.variance == 2.75
    assert w.excess_kurtosis == pytest.approx(np.mean((weights["b"] - 1.5)**4) / 2.75**2 - 3)
    assert w.max_abs == 4 and w.escape_count == 1 and w.centering_delta == math.sqrt(5)
    assert kv.weight.variance == kv.weight.excess_kurtosis == 0
    for changes in (dict(site_class="B"), dict(site_class="KV"), dict(site_class="invalid"), dict(site=""),
                    dict(analytic_only=1), dict(soundness_tier=True), dict(soundness_tier=4), dict(bias2=True),
                    dict(bias2=Fraction(-1)), dict(variance=Fraction(-1)), dict(variance=0), dict(kappa=Fraction(.5))):
        with pytest.raises(ValueError):
            replace(u, **changes)
    with pytest.raises(ValueError):
        sp.profile_tier_a_weights({"bad": np.array([math.inf])})


def passkey_forward(pk):
    assert pk.L_user == 0 and pk.seq_len == 32
    return sp.lock_retrieval_kv_groups({(0, 0): sp.RetrievalGroupStats(0., 0., 0.)})


def profile_inputs(measurements):
    return dict(checkpoint_digest=digest("weights"), corpus_digest=digest("public"),
                isa_digest=digest("isa"), profiler_digest=digest("profiler"),
                retrieval_slice_hash=measurements.retrieval_slice_hash)


def test_passkey_revalidated_before_any_exposure():
    calls = []
    for field, value in (("L_user", 1), ("L_user", False), ("needle_positions", (0, 31)),
                         ("token_ids", [1, 2]), ("slice_hash", digest("wrong"))):
        pk = sp.build_passkey_slice()
        object.__setattr__(pk, field, value)
        with pytest.raises(ValueError):
            sp.profile_tier_b_rademacher(calls.append, passkey_forward=calls.append, passkey_slice=pk)
    with pytest.raises(ValueError):
        sp.profile_tier_b_rademacher(calls.append, passkey_forward=calls.append, passkey_slice=object())
    assert not calls
    pk = sp.build_passkey_slice()

    def forward(copy):
        assert copy == pk and copy is not pk
        return passkey_forward(copy)

    sp.profile_tier_b_rademacher(lambda r: {"u": r}, passkey_forward=forward, passkey_slice=pk)


def test_resealed_profile_and_noncanonical_nested_values_rejected():
    m = sp.profile_tier_b_rademacher(lambda r: {"u": r}, passkey_forward=passkey_forward,
                                    tier_a=sp.profile_tier_a_weights({"u": np.eye(2)}))
    inputs = profile_inputs(m)
    profile = sp.build_sensitivity_profile(m, **inputs)
    trusted = profile.profile_digest
    assert sp.verify_profile_seal(profile, expected_profile_digest=trusted)
    with pytest.raises(ValueError):
        sp.verify_profile_seal(profile, inputs)
    for bad_pin in [digest("other"), b"short", bytearray(trusted)]:
        with pytest.raises(ValueError):
            sp.verify_profile_seal(profile, inputs, expected_profile_digest=bad_pin)
    for substitute in [replace(m, stats=(replace(m.stats[0], variance=Fraction(0)),)),
                       replace(m, locks=sp.lock_retrieval_kv_groups({}))]:
        resealed = sp.build_sensitivity_profile(substitute, **inputs)
        with pytest.raises(ValueError):
            sp.verify_profile_seal(resealed, inputs | {"profile_digest": trusted})
    # These changes preserve the JSON bytes. Type checks must precede hashing.
    for record, field in [(m.stats[0], "variance"), (m.stats[0], "bias2"), (m.stats[0], "kappa"),
                          (m.stats[0].weight, "row_norms")]:
        original = getattr(record, field)
        object.__setattr__(record, field, list(original) if type(original) is tuple else str(original))
        with pytest.raises(ValueError):
            sp.verify_profile_seal(profile, expected_profile_digest=trusted)
        object.__setattr__(record, field, original)


def test_model_geometry_required_at_probe_build_and_verify():
    geometry = dict(num_layers=1, num_kv_groups=1)
    small = sp.lock_retrieval_kv_groups({}, **geometry)
    assert small.reasons[0, 0] == ("unclassified",)
    args = dict(passkey_forward=lambda pk: small)
    with pytest.raises(ValueError, match="geometry"):
        sp.profile_tier_b_rademacher(lambda r: pytest.fail("unexpected VJP"), **args)
    m = sp.profile_tier_b_rademacher(lambda r: {"u": r}, **args, **geometry)
    inputs = profile_inputs(m)
    with pytest.raises(ValueError, match="geometry"):
        sp.build_sensitivity_profile(m, **inputs)
    profile = sp.build_sensitivity_profile(m, **inputs, **geometry)
    trusted = inputs | {"profile_digest": profile.profile_digest}
    with pytest.raises(ValueError, match="geometry"):
        sp.verify_profile_seal(profile, trusted)
    assert sp.verify_profile_seal(profile, trusted, **geometry)
    with pytest.raises(ValueError, match="coverage"):
        replace(small, reasons={})
    fallback = sp.profile_tier_b_rademacher(lambda r: {}, wall_budget_s=0., **args, **geometry)
    assert fallback.locks.locked == ((0, 0),)


def test_probe_layout_and_seal():
    pk = sp.build_passkey_slice()
    assert pk == sp.build_passkey_slice() and pk.slice_hash != sp.build_passkey_slice(seed=1).slice_hash
    assert len(pk.slice_hash) == 32 and pk.answer_positions == (30, 31)
    assert all(4 <= pos < 28 for pos in pk.needle_positions)
    assert tuple(pk.token_ids[i] for i in pk.needle_positions) == pk.token_ids[-2:]
    calls = []

    def vjp(r):
        assert r.shape == (4, 2) and np.isin(r, [-1, 1]).all()
        calls.append(r.copy())
        return {"site": 2. * r}

    def forward(s):
        calls.append(s)
        return passkey_forward(s)

    m = sp.profile_tier_b_rademacher(vjp, probe_dim=2, passkey_forward=forward)
    assert len(calls) == 57 and calls[0] == pk and not np.array_equal(calls[1], calls[2])
    assert m.complete and m.mode == sp.ProfileMode.TIER_B
    assert m.total_token_cols == 56 * 4 + 32 == sp.TOTAL_TOKEN_COLS == 256
    stat = m.stats[0]
    assert not stat.analytic_only and stat.kappa == sp.kappa_upper(56, 4096, .05)
    assert 32 * stat.kappa**2 <= stat.variance < 32.000001 * stat.kappa**2
    expected = profile_inputs(m)
    p = sp.build_sensitivity_profile(m, **expected)
    pinned = expected | {"profile_digest": p.profile_digest}
    assert sp.verify_profile_seal(p, pinned) and len(p.profile_digest) == 32
    assert json.loads(json.dumps(p.to_dict()))["profile_digest"] == p.profile_digest.hex()
    rerun = sp.profile_tier_b_rademacher(vjp, probe_dim=2, passkey_forward=forward)
    assert sp.build_sensitivity_profile(rerun, **expected).profile_digest == p.profile_digest
    for key in expected:
        with pytest.raises(ValueError):
            sp.build_sensitivity_profile(m, **(expected | {key: b"short"}))
        with pytest.raises(ValueError):
            sp.verify_profile_seal(p, pinned | {key: digest("wrong")})
    changed = replace(stat, variance=stat.variance + 1)
    for bad in [replace(p, profile_digest=digest("other")), replace(p, L_user=1), replace(p, L_user=False),
                replace(p, measurements=replace(m, stats=(changed,))),
                replace(p, measurements=replace(m, locks=sp.lock_retrieval_kv_groups({})))]:
        with pytest.raises(ValueError):
            sp.verify_profile_seal(bad, pinned)
    for invalid in [1, -1, True, False, 0.]:
        with pytest.raises(ValueError):
            sp.build_sensitivity_profile(m, **expected, L_user=invalid)
    with pytest.raises(ValueError):
        replace(m, total_token_cols=255)


def test_incomplete_timeout_and_invalid_vjp(monkeypatch):
    a = sp.profile_tier_a_weights({"u": np.eye(2)})
    args = dict(tier_a=a, passkey_forward=passkey_forward)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError):
            sp.profile_tier_b_rademacher(lambda r: {"u": bad}, **args)
    with pytest.raises(ValueError):
        sp.profile_tier_b_rademacher(lambda r: {"wrong": r}, **args)
    now = [0.]
    monkeypatch.setattr(sp, "monotonic", lambda: now[0])

    def late(r):
        now[0] += 11
        return {"u": r}

    fallback = sp.profile_tier_b_rademacher(late, **args)
    assert not fallback.complete and fallback.mode == sp.ProfileMode.TIER_A
    assert fallback.stats == a and fallback.total_token_cols == 36
    expected = profile_inputs(fallback)
    profile = sp.build_sensitivity_profile(fallback, **expected)
    assert sp.verify_profile_seal(profile, expected, expected_profile_digest=profile.profile_digest)
    early = sp.profile_tier_b_rademacher(late, wall_budget_s=0, **args)
    assert early.total_token_cols == 0 and early.locks.locked_fraction == 1.


def test_probe_energy_across_sites_matches_explicit_vjp():
    weights = {"bias": np.ones((2, 2)), "unbiased": np.array([[1.], [-1.]])}
    baseline = sp.profile_tier_a_weights(weights)
    energies = []

    def vjp(r):
        response = np.array([[1., 2.], [3., 4.]]) @ r.ravel()
        energies.append(float(response @ response))
        return {"bias": response, "unbiased": np.zeros(2)}

    result = sp.profile_tier_b_rademacher(vjp, m=64, J=2, public_target_tokens=2,
                                         tier_a=baseline, passkey_forward=passkey_forward)
    assert result.total_token_cols == 160 and len(set(energies)) > 1
    b, u = result.stats
    exact = Fraction(sum(energies)) / 64 * sp.kappa_upper(64, 2, .05)**2
    assert exact <= b.variance <= exact + Fraction(1, 10**10)
    assert b.bias2 == baseline[0].bias2 == 1 and u.variance == u.bias2 == 0
    with pytest.raises(ValueError):
        sp.profile_tier_b_rademacher(vjp, J=1, public_target_tokens=2, passkey_forward=passkey_forward)


def test_safety_mask_and_flags():
    oc.assert_safety_guards(511)
    for options in [dict(safety_mask=mask) for mask in (True, 0, 510, 511., 512)] + [
        dict(guard_flags=("SPEC_GUARD_OFF",)), dict(guard_flags="SPEC_GUARD_OFF")
    ]:
        with pytest.raises(ValueError):
            oc.VilleEpisodeGuard(**options)
        with pytest.raises(ValueError):
            oc.OodCanarySuite(np.zeros(124), **options)


def test_proxy_and_predictable_bet_validation():
    guard = oc.VilleEpisodeGuard(mu_0=.25)
    for x in (-.1, 1.01, True, math.nan, math.inf):
        guard.commit_bet(1.)
        with pytest.raises(ValueError):
            guard.step(x)
        with pytest.raises(ValueError, match="missing"):
            guard.step(.5)
    for bet in (-.1, math.nextafter(4., math.inf), False, math.nan, math.inf):
        with pytest.raises(ValueError):
            guard.commit_bet(bet)
    x = .75
    with pytest.raises(TypeError):
        guard.step(x, 2 * x)
    assert guard.step_count == 0 and guard.max_E == guard.E_t == 1
    guard.commit_bet(4.)
    with pytest.raises(ValueError):
        guard.commit_bet(0.)
    assert guard.step(.5).E_t == 2
    guard.commit_bet(0.)
    assert guard.step(0.).E_t == 2
    with pytest.raises(ValueError):
        guard.step(.1)


def test_ville_exact_thresholds_and_no_loosening():
    g = oc.VilleEpisodeGuard(mu_0=.01, alpha=.01, base_kl_mbpb=Fraction(7, 3))
    assert g.certificate().mode == "base"
    assert g.certificate().effective_kl_mbpb == Fraction(7, 3)
    for i, (level, mode) in enumerate([(1, "half_budget"), (2, "half_budget_zero_flip"), (3, "exact")]):
        g.commit_bet(100)
        cert = g.step(1 if not i else .02)
        assert cert.scope == g.scope == "observable_proxy_alarms_only"
        assert cert.ville_level == level and cert.mode == mode
        assert cert.max_E == cert.E_t == 100 * 2**i
        assert cert.effective_kl_mbpb == (Fraction(7, 6) if level < 3 else Fraction(0))
        assert cert.zero_flip_required == (level >= 2) and cert.force_exact == (level == 3)
        assert g.reprobe(True) == cert
    g.commit_bet(100.)
    later = g.step(0.)
    assert later.E_t == 0 and later.max_E == 400 and later.force_exact
    assert g.reprobe(True).ville_level == 3 and g.tail_run_fill_slack == 4


def test_linear_excess_failure_cap_and_complete_wipe():
    g = oc.VilleEpisodeGuard(cap_r=4)
    costs = dict(c_fast=2., c_retry=5., c_exact=4.)
    assert g.record_cost(I_trip=False, **costs) == -2. and not g.reprobe_required
    assert g.record_cost(I_trip=True, **costs) == 3. and g.reprobe_required
    assert g.cusum_u == 3.
    assert g.record_cost(I_trip=False, **costs) == -2. and g.cusum_u == 1.
    g.reprobe(True)
    assert g.cusum_u == 0.
    g.commit_bet(100.)
    g.step(1.)
    for attempt in range(1, 4):
        g.record_cost(I_trip=True, **costs)
        g.record_retry(attempt, 10 + attempt, object())
        cert = g.reprobe(False)
        assert cert.force_exact == g.spec_terminated == (attempt == 3)
        assert g.failed_reprobes == attempt and cert.ville_level == 1
    assert g.reprobe(True).force_exact and not g.reprobe_required
    assert g.high_water_mark == 3 and g.tail_run_fill_slack == 7
    g.paged_kv_refs.append(object())
    g.retry_ids[:] = [99] * (g.cap_r + 1)
    g.commit_bet(2.)
    ids, journal, faults, refs = g.retry_ids, g.journal, g.fault_slots, g.paged_kv_refs
    g.wipe()
    assert g.E_t == g.max_E == 1 and g.ville_level == g.step_count == g.failed_reprobes == 0
    assert not g.spec_terminated and g.cusum_u == 0. and not g.certificate().force_exact
    assert g.high_water_mark == g.tail_run_fill_slack == 0 and ids == [0] * 5
    assert not journal and not faults and not refs
    with pytest.raises(ValueError):
        g.step(1.)
    for _ in range(8):
        g.commit_bet(0)
        g.step(.5)
    assert g.tail_run_fill_slack == 0
    for i in range(5):
        g.record_retry(i, 0, i)
    assert g.spec_terminated and g.high_water_mark == 4


def test_sentinel_orthogonalization_and_abba():
    cert = digest("allocation")
    assert oc.filter_sentinel_timing_sample(2.5, False, 0, 0, cert) == 2.5
    for wall in [math.nan, -math.inf, math.inf, -1., -0., 0., True]:
        assert oc.filter_sentinel_timing_sample(wall, False, 0, 0, cert) is None
    for fallback, level, expected in [(True, 0, 0), (False, 1, 0), (False, 0, 1), (0, 0, 0), (False, True, 1)]:
        assert oc.filter_sentinel_timing_sample(2.5, fallback, level, expected, cert) is None
    assert oc.filter_sentinel_timing_sample(2.5, False, 0, 0, b"") is None
    mask = (False, True)
    oc.assert_abba_matched_cert(cert, cert, mask, mask)
    oc.assert_abba_matched_cert(cert, cert, False, False)
    for other, a, b in [(digest("other"), mask, mask), (cert, mask, mask[::-1]), (cert, True, False),
                        (cert, False, 0)]:
        with pytest.raises(ValueError):
            oc.assert_abba_matched_cert(cert, other, a, b)
