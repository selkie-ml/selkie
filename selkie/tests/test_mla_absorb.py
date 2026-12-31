"""Latent-cache planning, identity and lowering checks."""
from dataclasses import replace
import math

import numpy as np
import pytest

from selkie.algebraic_proof import EliminationPolicy
from selkie.contracts import VerificationError
from selkie.lower import fusion_cost as cost
from selkie.lower.algebraic_elim import (
    MLARegion, certify_mla_absorption, execute_mla_absorbed, lower_mla_absorption,
    plan_algebraic_elimination, plan_mla_absorption, verify_elimination,
)
from selkie.schedule import mla_flop_crossover, mla_hbm_ratio, select_mla_schedule
from selkie.tests.mla_fixture import MLA_DEFAULT_DIMS, MLA_REGISTRY, build_mla_spec, make_mla_tensors
from selkie.verifier import verify_model_spec


def test_isolated_plugin():
    spec = build_mla_spec()
    assert len(spec.visits) == 2
    verify_model_spec(spec, registry=MLA_REGISTRY)
    with pytest.raises(VerificationError, match="Unregistered"):
        verify_model_spec(spec)


def test_crossover():
    assert mla_flop_crossover(2048, 512, 128, 128) == 157.53846153846155
    assert mla_flop_crossover(10**20, 512, 128, 128) == 170.66666666666666
    assert mla_flop_crossover(64, 8, 16, 16) == math.inf
    assert mla_hbm_ratio(512, 128, 128, 64, 32) == 14.333333333333334
    for bad in (False, 0, -2, 1.5):
        with pytest.raises(ValueError):
            mla_flop_crossover(bad, 1, 1, 1)
    assert select_mla_schedule(2048, 157, 512, 128, 128, 64, 32) == "absorb"
    assert select_mla_schedule(2048, 158, 512, 128, 128, 64, 32) == "expand_latent"
    assert select_mla_schedule(2048, 10, 512, 128, 128, 64, 32,
                               shared_prefix_streams=16) == "expand_latent"


@pytest.mark.parametrize("batch", [1, 16, 64])
def test_probe_14(batch):
    p = plan_mla_absorption(MLARegion(B=batch, **MLA_DEFAULT_DIMS))
    assert p.choice == p.flop_choice == "absorb"
    assert (p.expanded_flops, p.absorbed_flops) == (batch * 17_221_812_224, batch * 150_994_944)
    assert p.flops_eliminated == batch * 17_070_817_280
    assert (p.latent_kv_bytes, p.expanded_kv_bytes) == (batch * 2_359_296, batch * 33_816_576)
    assert p.io_bytes_eliminated == batch * 31_457_280
    print(batch, p.choice, p.expanded_flops, p.absorbed_flops, p.expanded_flops / p.absorbed_flops,
          p.io_bytes_eliminated, p.crossover, p.hbm_ratio)
    if batch == 1:
        assert plan_mla_absorption(q=1024).choice == "expand_latent"


def test_residency():
    base = cost.KernelFootprint(160, 128, 16384, 32, 0, 0, 0, 1, True)
    cliff = cost.check_residency_cliff(base, replace(base, tg_mem_bytes=24576),
                                       cost.M5_ULTRA_CARBON_REFERENCE)
    assert cliff.crossed_cliff
    assert plan_mla_absorption(cache="both").choice == "absorb"
    assert plan_mla_absorption(cache="both", residency=cliff).choice == "expanded"
    assert plan_mla_absorption(q=1024, residency=cliff).choice == "absorb"


@pytest.mark.parametrize("options,reason", [({"fold_rope": True}, "RoPE"),
                                              ({"latent_dtype": np.float16}, "FP32_REASSOC")])
def test_guards(options, reason):
    with pytest.raises(ValueError, match=reason):
        execute_mla_absorbed(*make_mla_tensors(), **options)
    with pytest.raises(ValueError, match=reason):
        plan_mla_absorption(**options)


@pytest.mark.parametrize("batch,heads,queries", [(1, 1, 1), (2, 3, 4)])
def test_absorption_identity_and_policy(batch, heads, queries):
    dims = dict(B=batch, H=heads, q=queries, S=64, dc=16, dn=8, dr=4, dv=8)
    r = MLARegion(**dims)
    tensors = make_mla_tensors(**dims)
    qn, qr, c, kr, uk, uv = tensors
    if heads > 1:
        c, kr = c[:, None], kr[:, None]
    # Independent reference with explicit, additive causal mask.
    k = c @ uk.swapaxes(-1, -2)
    scores = (qn @ k.swapaxes(-1, -2) + qr @ kr.swapaxes(-1, -2)) / np.sqrt(r.dn + r.dr)
    mask = np.where(np.arange(r.S) > np.arange(r.S - queries, r.S)[:, None], -np.inf, 0.)
    scores += mask
    p = np.exp(scores - scores.max(-1, keepdims=True))
    ref = (p / p.sum(-1, keepdims=True)) @ (c @ uv.swapaxes(-1, -2))
    got = execute_mla_absorbed(*tensors, mask=mask)
    assert np.max(abs(got - ref)) <= 1e-12
    cert = certify_mla_absorption(r, tensors)
    assert cert.sound and cert.max_ulp <= 2 and cert.max_kl_mbpb < .01
    print("MLA parity", dict(cert.witnesses)["fp64_max_abs"], cert.max_ulp, cert.max_kl_mbpb)
    with pytest.raises(VerificationError):
        verify_elimination(cert)
    policy = EliminationPolicy(allow_bounded=True)
    verify_elimination(cert, policy=policy)
    assert not plan_algebraic_elimination(None, None, mla_regions=((r, tensors),))
    assert plan_algebraic_elimination(None, None, policy=policy, mla_regions=((r, tensors),)) == (cert,)
    kw = dict(policy=policy, capabilities={cert.rule})
    lowered = lower_mla_absorption(r, cert, **kw)
    assert lowered.region == r and lowered.execute(*tensors).shape == ref.shape
    with pytest.raises(VerificationError, match="bindings"):
        lowered.execute(*tensors, mask=mask)
    with pytest.raises(VerificationError, match="bindings"):
        lowered.execute(qn + 1, *tensors[1:])
    assert lower_mla_absorption(replace(r, H=9), cert, **kw) is None


def test_exactly_representable_mla():
    r = MLARegion(H=1, S=8, dc=4, dn=4, dr=2, dv=4)
    data = (np.zeros((1, 4)), np.zeros((1, 2)), np.arange(32).reshape(8, 4),
            np.zeros((8, 2)), 2 * np.eye(4), np.eye(4) * .5)
    cert = certify_mla_absorption(r, data)
    assert cert.sound and cert.max_ulp == cert.max_kl_mbpb == dict(cert.witnesses)["fp64_max_abs"] == 0
