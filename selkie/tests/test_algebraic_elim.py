"""Proof, numerical fence and capability tests for elimination."""
from dataclasses import replace

import numpy as np
import pytest

from selkie import models
from selkie.algebraic_proof import (
    EliminationPolicy, RewriteCertificate, check_codec_gamma_legality,
    check_qk_norm_rope_commutation, digest_payload, verify_certificate_integrity,
)
from selkie.contracts import VerificationError
from selkie.dsl import AlgebraicRuleId as Rule, ArithmeticSite, ObservableContract
from selkie.lower.algebraic_elim import (
    certify_arithmetic_site, certify_matrix_chain, certify_rmsnorm_gamma_fold, lower_elimination,
    plan_algebraic_elimination, verify_elimination,
)
from selkie.lower.algebraic_exposure import DEFAULT_ON_EXACT_ELIM_RULES, verify_exact_elimination_policy
from selkie.lower.causal_slice import specialize_causal_slice
from selkie.schedule import select_elimination
from selkie.verifier import verify_rewrite_certificate


BOUNDED = EliminationPolicy(allow_bounded=True)
EXACT = RewriteCertificate("exact", "E.diagonal", 4, 0, 0., 0, ("power of two",), True)


@pytest.mark.parametrize("changes", [
    {"tier": "unknown"}, {"max_ulp": 1}, {"max_ulp": -1}, {"max_kl_mbpb": .01},
    {"max_kl_mbpb": float("nan")}, {"max_kl_mbpb": float("inf")}, {"max_kl_mbpb": -1.},
    {"flops_eliminated": False}, {"io_bytes_eliminated": 1.5},
])
def test_invalid_certificates(changes):
    with pytest.raises(VerificationError):
        replace(EXACT, **changes)


def test_integrity_and_selection():
    inverse = replace(EXACT, rule="E.inverse_pair", flops_eliminated=12)
    chain = replace(EXACT, tier="epsilon_bounded", rule="A.chain", flops_eliminated=100,
                    numcheck_digest=digest_payload((0, 0.), ()))
    masked = replace(chain, rule="F.masked_dot", max_kl_mbpb=.1, max_ulp=2, flops_eliminated=15,
                     numcheck_digest=digest_payload((2, .1), ()))
    candidates = (chain, EXACT, inverse, masked, replace(EXACT, sound=False),
                  replace(EXACT, flops_eliminated=0), replace(EXACT, flops_eliminated=-1),
                  replace(chain, max_ulp=3, numcheck_digest=digest_payload((3, 0.), ())),
                  replace(chain, max_kl_mbpb=.11, numcheck_digest=digest_payload((0, .11), ())))
    assert select_elimination(candidates) == (inverse, EXACT)
    # Digest-free F.masked_dot without validated static_dot evidence is rejected (P0 #4).
    assert select_elimination(candidates, allow_bounded=True) == (inverse, EXACT, chain)
    assert DEFAULT_ON_EXACT_ELIM_RULES == ("E.diagonal", "E.inverse_pair")
    assert verify_exact_elimination_policy() == EliminationPolicy()
    with pytest.raises(VerificationError):
        verify_exact_elimination_policy(EliminationPolicy(default_on_exact_rules=("A.chain",)))
    with pytest.raises(VerificationError):
        verify_rewrite_certificate(masked)
    with pytest.raises(VerificationError, match="static dot"):
        verify_rewrite_certificate(masked, policy=BOUNDED)
    with pytest.raises(VerificationError, match="numerical receipt mismatch"):
        verify_certificate_integrity(replace(masked, max_ulp=0))
    with pytest.raises(VerificationError):
        verify_certificate_integrity(replace(chain, tier="exact"))
    forged = replace(EXACT)
    object.__setattr__(forged, "max_ulp", 1)
    with pytest.raises(VerificationError):
        verify_rewrite_certificate(forged)
    assert digest_payload("a", "bc") != digest_payload("ab", "c")


def test_private_exact_sites_and_fallback():
    x = np.arange(16, dtype=np.float32).reshape(2, 8)
    inverse = ArithmeticSite(Rule.INVERSE_FRAME, frames=("a", "b", "a"), width=8,
                             permutation=tuple(reversed(range(8))))
    diagonal = ArithmeticSite(Rule.DIAGONAL_SCALE, frames=("plain", "plain"), width=8, scale=2.)
    for site in (inverse, diagonal):
        cert = certify_arithmetic_site(site, x)
        verify_elimination(cert)
        assert lower_elimination((site, x), cert) is None
        allowed = {cert.rule}
        assert lower_elimination((site, x), cert, capabilities=allowed)
        assert lower_elimination((site, x + 1), cert, capabilities=allowed) is None
        with pytest.raises(VerificationError):
            certify_arithmetic_site(replace(site, observed_intermediate=True), x)


def _readonly(x):
    x.flags.writeable = False
    return x


def _rows():
    rng = np.random.default_rng(19)
    return rng.normal(size=(4, 64)), tuple(_readonly(rng.normal(size=(8, 64))) for _ in range(2))


def test_gamma_fanout_offset_and_rope():
    x, ws = _rows()
    gamma = np.tile([1., 2., .5, -1.], 16)
    folded, cert = certify_rmsnorm_gamma_fold(gamma - 1, ws, x, consumers=("linear", "linear"),
                                               scale_offset=1, head_dim=64, rotary_dim=32, codec="f32")
    assert cert.tier == "exact" and cert.max_ulp == cert.max_kl_mbpb == 0
    verify_elimination(cert)
    for w, new in zip(ws, folded):
        np.testing.assert_array_equal(new, w.astype(np.float32) * gamma)
        assert not new.flags.writeable
    assert check_qk_norm_rope_commutation(gamma, head_dim=64)[0]
    gamma[35] = 8.
    ok, why = check_qk_norm_rope_commutation(gamma, head_dim=64)
    print("RMSNorm", cert.max_ulp, "ULP", why)
    assert not ok and "(3, 35)" in why
    assert check_qk_norm_rope_commutation(gamma, head_dim=64, rotary_dim=8)[0]
    assert certify_rmsnorm_gamma_fold(gamma, ws, x, head_dim=64)[0] is None
    for invalid in (-2, 1, 66):
        assert not check_qk_norm_rope_commutation(gamma, head_dim=64, rotary_dim=invalid)[0]
    assert not check_qk_norm_rope_commutation(np.full(64, np.nan), head_dim=64)[0]


def test_partial_rope_pairs_only_within_rotary_prefix():
    g = np.array([1., 1., 2., 2., 1., 1., 2., 2.])
    ok, reason = check_qk_norm_rope_commutation(g, head_dim=8, rotary_dim=4)
    assert not ok and "(0, 2)" in reason
    folded, cert = certify_rmsnorm_gamma_fold(g, _readonly(np.eye(8)), np.ones((1, 8)),
                                               head_dim=8, rotary_dim=4)
    assert folded is None and not cert.sound
    g[:4] = [1, 2, 1, 2]
    assert check_qk_norm_rope_commutation(g, head_dim=8, rotary_dim=4)[0]


@pytest.mark.parametrize("options", [
    {"consumers": ("linear", "residual")}, {"consumers": ("linear", "diagnostic")},
    {"consumers": ("linear",)}, {"immutable": False}, {"tied": True},
])
def test_gamma_fanout_rejected(options):
    x, ws = _rows()
    folded, cert = certify_rmsnorm_gamma_fold(np.ones(64), ws, x, **options)
    assert folded is None and not cert.sound


def test_fences_and_range():
    x, (w, _) = _rows()
    for codec in ("bf16", "f32"):
        assert not check_codec_gamma_legality(codec, np.full(64, 1.25)).legal
        assert check_codec_gamma_legality(codec, np.full(64, 1.25),
                                          allow_bounded=True, require_exact=False).tier == "epsilon_bounded"
    with pytest.raises(VerificationError, match="bf16_before_scale"):
        certify_rmsnorm_gamma_fold(np.full(64, 1.25), w, x, allow_bounded=True,
                                   bf16_before_scale=True, strict=True)
    _, cert = certify_rmsnorm_gamma_fold(np.full(64, 2.), w, x, bf16_before_scale=True)
    assert cert.sound and cert.max_ulp == 0
    assert certify_rmsnorm_gamma_fold(np.full(64, 2.**127), w, x)[0] is None
    assert certify_rmsnorm_gamma_fold(np.full(64, 2.**-126), w, x)[0] is None
    assert certify_rmsnorm_gamma_fold(np.ones(64), w.copy(), x)[0] is None


@pytest.mark.parametrize("codec,group", [("w8a8", 128), ("q4_g64", 64), ("nvfp4", 16)])
def test_preserve_codes(codec, group):
    rng = np.random.default_rng(11)
    gain = np.repeat(np.resize([2., .5], 128 // group), group)
    assert check_codec_gamma_legality(codec, gain, group_size=group).legal
    x = rng.normal(size=(4, 128))
    w = _readonly(rng.normal(size=(8, 128)))
    folded, cert = certify_rmsnorm_gamma_fold(gain, w, x, codec=codec, strict=True)
    verify_elimination(cert)
    baseline, _ = certify_rmsnorm_gamma_fold(np.ones(128), w, x, codec=codec, strict=True)
    np.testing.assert_array_equal(folded, baseline * gain)
    gain[0] = .25
    assert not check_codec_gamma_legality(codec, gain, allow_bounded=True,
                                          require_exact=False, has_master_fp=True).legal
    assert certify_rmsnorm_gamma_fold(gain, w, x, codec=codec, allow_bounded=True)[0] is None


def test_nvfp4_range_and_calibration():
    g = np.full(16, 1.25)
    options = dict(allow_bounded=True, require_exact=False)
    assert not check_codec_gamma_legality("nvfp4", g, **options).legal
    assert check_codec_gamma_legality("nvfp4", g, has_master_fp=True, **options).legal
    assert not check_codec_gamma_legality("nvfp4", g, scale_dtype="e8m0", **options).legal
    folded, _ = certify_rmsnorm_gamma_fold(np.full(16, 2.), _readonly(np.full((2, 16), 2600.)),
                                            np.ones((1, 16)), codec="nvfp4")
    assert folded is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_matrix_chain_and_binding(dtype):
    rng = np.random.default_rng(12)
    dims = (24, 8, 64, 4)
    arrays = [rng.normal(size=s).astype(dtype) for s in ((24, 8), (8, 64), (64, 4))]
    cert = certify_matrix_chain(*dims, arrays=arrays)
    assert cert.flops_eliminated == 31_232 and cert.io_bytes_eliminated == 6_016
    evidence = dict(cert.witnesses)
    print("chain", dtype, cert.flops_eliminated, cert.io_bytes_eliminated, evidence["max_abs"])
    assert evidence["write_read_bytes"] == 12_032
    assert evidence["max_abs"] < (8e-14 if dtype == np.float64 else 3e-5)
    with pytest.raises(VerificationError):
        verify_elimination(cert)
    verify_elimination(cert, policy=BOUNDED)
    opts = dict(capabilities={cert.rule}, policy=BOUNDED, arrays=arrays)
    assert lower_elimination(dims, cert, **opts)
    assert not lower_elimination(dims, cert, capabilities={cert.rule}, policy=BOUNDED)
    assert not lower_elimination(dims, cert, **(opts | {"arrays": (arrays[0] + 1, *arrays[1:])}))
    forged = replace(cert, io_bytes_eliminated=12_032)
    assert not lower_elimination(dims, forged, **opts)
    assert not lower_elimination((24, 8, 64, 1), cert, **opts)
    for options in (dict(private=False), dict(rounding_free=False), dict(tile=16)):
        with pytest.raises(VerificationError):
            certify_matrix_chain(*dims, **options)
    assert certify_matrix_chain(24, 8, 64, 1, arrays=(*arrays[:2], arrays[2][:, 0])).sound


def test_analytical_chain_cannot_claim_zero_observed_error():
    dims = (24, 8, 64, 4)
    cert = certify_matrix_chain(*dims)
    policy = EliminationPolicy(allow_bounded=True, max_ulp=0, max_kl_mbpb=0)
    assert cert.numcheck_digest is None and not policy.admits(cert)
    assert not select_elimination((cert,), allow_bounded=True)
    with pytest.raises(VerificationError):
        verify_elimination(cert, policy=policy)
    a, b, c = (np.zeros(shape, np.float32) for shape in ((24, 8), (8, 64), (64, 4)))
    a[0, :2] = c[:2, 0] = 1
    b[:2, 0], b[0, 1] = (2**26, -(2**26)), 1
    assert not lower_elimination(dims, cert, capabilities={cert.rule}, policy=policy, arrays=(a, b, c))
    measured = certify_matrix_chain(*dims, arrays=(a, b, c))
    assert measured.max_ulp > 0 and not policy.admits(measured)


def test_graph_fold():
    spec = models.llama3_8b(layers=1, d_model=64, n_heads=1, kv_heads=1, head_dim=64,
                            ffn_dim=128, vocab=128, codec="bf16")
    plan = specialize_causal_slice(spec, ObservableContract("prefill_chunk", 4, finite_scope="declared"))
    norm = spec.visits[0].ops[0]
    masters = {w.name: _readonly(np.ones(w.shape)) for w in spec.weight_packs[0].weights[:4]}
    masters[norm.op_id, "x_norm"] = np.ones((4, 64))
    cert, = plan_algebraic_elimination(spec, plan, masters=masters)
    assert cert.rule == "E.diagonal" and cert.source_ids[0] == norm.op_id
    verify_elimination(cert)
    assert plan_algebraic_elimination(spec, plan, masters=masters,
                                       policy=EliminationPolicy(default_on_exact_rules=())) == ()
    masters[norm.weights[0]] = _readonly(np.full(64, 2.))
    assert not plan_algebraic_elimination(spec, plan, masters=masters)
    variant, = plan_algebraic_elimination(spec, plan, masters=masters, policy=BOUNDED)
    assert variant.tier == "epsilon_bounded" and variant.max_ulp == 0

    # BF16(1.0035 * 1.25) is one ULP above BF16(1.0035) * 1.25.
    for w in spec.weight_packs[0].weights[:4]:
        masters[w.name] = _readonly(np.full(w.shape, 1.25 if w.name == norm.weights[0] else 1.0035))
    folded, direct = certify_rmsnorm_gamma_fold(
        masters[norm.weights[0]], masters[spec.weight_packs[0].weights[1].name],
        masters[norm.op_id, "x_norm"], allow_bounded=True)
    assert np.all(folded == 1.2578125) and direct.max_ulp == 1
    variant, = plan_algebraic_elimination(spec, plan, masters=masters, policy=BOUNDED)
    assert variant.max_ulp == 1
    assert not plan_algebraic_elimination(spec, plan, masters=masters, policy=replace(BOUNDED, max_ulp=0))


def test_masked_gradient_requires_bounded_policy():
    spec = models.training_decoder(tiny=True, max_batch=2, max_len=129)
    contract = ObservableContract("train_fwd_bwd", 128, streams=2, finite_scope="declared",
                                  labels=(1 << 128) - (1 << 64),
                                  safety=((spec.ops[0].outputs[0].name, (1 << 128) - 1),))
    plan = specialize_causal_slice(spec, contract)
    assert plan_algebraic_elimination(spec, plan) == ()
    certificates = plan_algebraic_elimination(spec, plan, policy=BOUNDED)
    assert len(certificates) == 4
    assert sum(c.flops_eliminated for c in certificates) == 13_631_488
    for cert in certificates:
        assert cert.rule == "F.masked_dot" and cert.tier == "epsilon_bounded"
        verify_elimination(cert, policy=BOUNDED)
