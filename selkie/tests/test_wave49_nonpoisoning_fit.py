"""CPU-only roof certification, non-poisoning and independent LOGO folds."""
from dataclasses import replace
import math

import numpy as np
import pytest

from selkie.backends.tpu_pallas import xprof_calibrate as xp
from selkie.learn_math import Design, Observation, digest_json, summarize
from selkie.runtime import learn_fit as lf
from selkie.runtime.learn_contracts import RoofPacket, SafetyProof, StaticDesignRow
from selkie.target import (CounterSample, LearnKey, SYNTHETIC_M5U_PROFILE, SkuFingerprint,
                           nvidia_profile_from_table)


K = LearnKey("0.3.0", "a"*64, "13.4.1", "b"*64)
M5 = SYNTHETIC_M5U_PROFILE
B300 = nvidia_profile_from_table("b300_mig1g_sm103")
PROBE = digest_json(404)


def packet_fixture(profile=M5, read_factor=1.):
    priors = lf.physical_priors(profile)
    d = Design(key_digest=K.digest, physical_priors=priors)
    sku = SkuFingerprint.from_target_profile(profile)
    q = 8*sku.l2_bytes
    work = [(8, 0, 0, 0), (32, 0, 0, 0), (32, 31, 0, 0), (2, 0, .75*q, .25*q),
            (2, 0, .25*q, .75*q), (2, 0, q/2, q/2), (2, 0, q, q)]
    samples = []
    for i, (l, b, r, w) in enumerate(work):
        attrs = dict(launches=l, barriers=b, read_bytes=r, write_bytes=w, flush_bytes=2*sku.l2_bytes)
        us = .3 + l*priors[2] + b*priors[3] + r/(1000*priors[0]*read_factor) + w/(1000*priors[1])
        samples.append(CounterSample("tier0_calibration", sku, "stream", str(i), "A", us,
                                     0., 0., .01, 1.02, static_attrs=attrs, parity_ok=True))
    safety = SafetyProof(True, True, 0, None, True, 0, True, True, True, True, K.digest)
    return RoofPacket(K.digest, d.design_digest, PROBE, tuple(samples[:5]), tuple(samples[5:]), safety), d


def posterior(rows, design, profile=M5, **kw):
    return lf.fit_posterior(summarize(rows, design=design), key=K, design=design, profile=profile, **kw)


@pytest.mark.parametrize("p, minimum", [(B300, 24.3546), (M5, 24.9015)])
def test_design_and_admission(p, minimum):
    packet, d = packet_fixture(p, .95)
    admission = lf.admit_roof_packet(packet, design=d, expected_context_digest=d.key_digest,
                                    allowlisted_probe_digests=frozenset([PROBE]),
                                    expected_sku=packet.training[0].sku)
    assert admission.accepted and admission.scope == "physical"
    assert admission.information_min == pytest.approx(minimum, abs=.001)
    assert admission.influence_bound <= .12 and len(admission.observations) == 4
    result = posterior(admission.observations, d, p)
    assert result.physical_accepted and result.physical.mean[0] < 0
    before = p.to_dict()
    updated = lf.apply_physical(p, result)
    assert updated is not p and updated.dram_read_gbs < p.dram_read_gbs and before == p.to_dict()
    assert updated.knowledge.sync.serial_drain_us-p.knowledge.sync.serial_drain_us == pytest.approx(
        updated.serial_drain_us-p.serial_drain_us)
    unseen = StaticDesignRow("gemm", (-1., 0., 0., 0.))
    assert 10. < lf.predict_local_us(10., unseen, result) < 10./.95
    blocked = posterior(admission.observations, d, p, physical_accepted=False)
    assert lf.apply_physical(p, blocked) == p and lf.predict_local_us(10., unseen, blocked) == 10.


def test_theorem22_projection_and_boundary(monkeypatch):
    x = np.random.default_rng(4904).normal(size=(7, 4))
    info, gamma = lf.nuisance_adjusted_fisher(x, x, np.eye(7), np.ones(4))
    assert gamma < 1e-10 and abs(info).max() < 1e-10
    packet, d = packet_fixture()
    for gap in [-1e-8, 1e-8]:
        monkeypatch.setattr(lf, "nuisance_adjusted_fisher", lambda *args: (np.eye(4), 1.+gap))
        assert lf.admit_roof_packet(packet, design=d, expected_context_digest=d.key_digest).accepted == (gap > 0)
    for gap in [-1e-8, 1e-8]:
        monkeypatch.setattr(lf, "INFLUENCE_BUDGET", .12+gap)
        assert lf.admit_roof_packet(packet, design=d, expected_context_digest=d.key_digest).accepted == (gap > 0)


def test_reject_nonpure_and_incomplete():
    packet, d = packet_fixture()
    def rejected(p, **kwargs):
        result = lf.admit_roof_packet(p, design=d, expected_context_digest=d.key_digest, **kwargs)
        assert not result.accepted and result.scope == "diagnostic" and not result.observations
    rejected(packet, allowlisted_probe_digests=frozenset())
    rejected(replace(packet, key_digest=digest_json(1)))
    rejected(replace(packet, safety=replace(packet.safety, context_digest=digest_json("wrong"))))
    rejected(replace(packet, design_digest=digest_json(2)))
    rejected(replace(packet, validation=packet.training))
    rejected(replace(packet, validation=(replace(packet.validation[0], duration_us=1.),)))
    for field in ("finite", "parity_ok", "wipe_ok", "isolation_ok", "resources_ok", "real_bindings",
                  "coverage_ok", "max_ulp", "leaked_bytes"):
        value = 1 if field in ("max_ulp", "leaked_bytes") else False
        rejected(replace(packet, safety=replace(packet.safety, **{field: value})))
    r = packet.training[3]
    for patch in (dict(kernel_class="moe"), dict(diagnostic_only=True), dict(tier="tier1_diagnostic"),
                  dict(perturbation_pct=2.01), dict(anchor_drift_pct=-2.01), dict(p95_over_median=1.061),
                  dict(iqr_over_median=.0301), dict(parity_ok=False), dict(perturbation_pct=None),
                  dict(static_attrs=dict(r.static_attrs, pure=False)),
                  dict(static_attrs=dict(r.static_attrs, provenance="diagnostic_only_synthetic_sync")),
                  dict(static_attrs=dict(r.static_attrs, flush_bytes=0)),
                  dict(static_attrs=packet.training[4].static_attrs)):
        training = list(packet.training)
        training[3] = replace(r, **patch)
        rejected(replace(packet, training=tuple(training)))


def test_repeated_packets_influence():
    packet, d = packet_fixture()
    direct = lf.admit_roof_packet(packet, design=d, expected_context_digest=d.key_digest).observations
    assert len(direct) == 4
    rows = [replace(r, response=sign*8.) for sign in (1, -1) for r in direct]
    for inputs in (rows[:4]*100, rows[4:]*100, rows*500):
        a, b = (posterior(order, d) for order in (inputs, reversed(inputs)))
        assert a == b and a.physical_accepted
        assert max(map(abs, a.physical.mean)) <= .06+1e-10
    assert min(posterior(rows[4:], d).physical.mean) == pytest.approx(-.06)


def op(family, i, response=.1):
    return Observation(family, digest_json(i), digest_json(1), (-.5, 0., .2, 0., 1.),
                       response, 100., math.log(10+i))


def test_operational_zero_poisoning_and_decisions():
    packet, d = packet_fixture(read_factor=.95)
    d = replace(d, max_groups_per_family=4)
    packet = replace(packet, design_digest=d.design_digest)
    direct = lf.admit_roof_packet(packet, design=d, expected_context_digest=d.key_digest).observations
    sibling = [op("f2", i) for i in range(4)]
    clean = posterior([*direct, *sibling], d)
    assert clean.physical_accepted and clean.families[0].decision == "enabled"
    for factor in (1e-6, 1e6):
        dirty = posterior([*direct, *sibling, *(op("f1", i, math.log(factor)) for i in range(400))], d)
        assert dirty.physical == clean.physical and dirty.families[1] == clean.families[0]
        for name in ("gemm", "f2"):
            row = StaticDesignRow(name, (-.5, 0., .2, 0.))
            assert lf.predict_local_us(10., row, dirty) == lf.predict_local_us(10., row, clean)
        for fit in dirty.families:
            for cov in (fit.posterior.covariance, fit.marginal_covariance, dirty.physical.covariance):
                assert np.max(abs(np.array(cov)-np.array(cov).T)) <= 1e-12
                assert np.linalg.eigvalsh(cov).min() >= -1e-10
            J = np.asarray(fit.physical_jacobian)
            assert np.allclose(fit.marginal_covariance, fit.conditional.covariance +
                               J@np.array(dirty.physical.covariance)@J.T)
    row = StaticDesignRow("f2")
    for decision in ("enabled", "prediction_only", "diagnostic"):
        f = replace(clean.families[0], decision=decision)
        modified = replace(clean, families=(f,))
        assert (lf.predict_local_us(10., row, modified) > 10.) == (decision == "enabled")
        assert (lf.predict_local_us(10., row, modified, scheduling=False) > 10.) == (decision != "diagnostic")
    mixed = posterior([op(f, i, 8.) for f in ("gdn_decode", "moe") for i in range(4)], d)
    assert lf.predict_local_us(10., StaticDesignRow("gemm"), mixed) == 10.


def records(families):
    return [dict(family=f, group_id=f"{f}-{i}", variant=str(j), dev_ms=(i+2)*(.3+.03*j),
                 bytes_accessed=1e7*(i+1), flops=1e8*(i+1)) for f in families for i in range(3)
            for j in range(2)]


def test_xprof_holdout_isolation_and_sharing():
    data = records(["gemm", "gqa", "gdn_prefill", "gdn_decode", "moe"])
    clean = xp.fit_local_logo_cv(data)
    changed = xp.fit_local_logo_cv([dict(r, dev_ms=r["dev_ms"]*1e4, sustained_dram_bw_gbs=1.)
                                    if r["family"] != "gemm" else r for r in data])
    assert clean["tier_b_rates"] == changed["global_rates"] == xp.STOCK
    assert clean["families"]["gemm"] == changed["families"]["gemm"]
    assert clean["cv_us"][:6] == changed["cv_us"][:6]
    for family in clean["families"].values():
        assert family["effective_hbm_gbs"] <= 1.05*xp.STOCK["bw_read_gbs"]
        assert family["effective_mxu_tflops"] <= 1.05*xp.STOCK["peak_mxu_tflops"]
    altered = xp.fit_local_logo_cv([dict(r, dev_ms=5e4, weighted_tensor_unit_pct=1.)
                                    if r["group_id"] == "gemm-0" else r for r in data])
    assert clean["cv_us"][:2] == altered["cv_us"][:2]
    prefill = records(["gdn_prefill"])
    solo = xp.fit_local_logo_cv(prefill)
    shared = xp.fit_local_logo_cv(prefill, allow_organ_sharing=True)
    decode = records(["gdn_decode"])[0]
    assert xp.predict_us(decode, shared) > xp.predict_us(decode, solo)
    assert xp.predict_us(data[0], shared) == xp.predict_us(data[0], solo)
    center = (1300., 700., 100.)
    roof = xp.fit_local_logo_cv(data[:6], physical_rates=center)
    assert tuple(roof["global_rates"].values()) == center
    with pytest.raises(ValueError):
        xp.fit_local_logo_cv(data, physical_rates=(0., 1., 2.))


def test_xprof_only_pure_roofs_update_center():
    roofs = records(["stream"])
    local = xp.fit_local_logo_cv(roofs)
    assert local["tier_b_rates"] != xp.STOCK
    mixed = xp.fit_local_logo_cv(roofs + records(["gdn_decode", "moe"]))
    assert local["tier_b_rates"] == mixed["tier_b_rates"]
    held = records(["gemm"])[0]
    assert xp.predict_us(held, mixed) == xp.predict_us(held, local)
