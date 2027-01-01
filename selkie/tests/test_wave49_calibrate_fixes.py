"""Regression and numerical checks for opt-in calibration."""
from dataclasses import replace
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import pytest

from selkie import calibrate as cal
from selkie.learn_math import fit_affine
from selkie.target import CounterSample, SkuFingerprint, nvidia_profile_from_table


P = nvidia_profile_from_table("l4_24gb_sm89")
SKU = SkuFingerprint.from_target_profile(P)
ROW = CounterSample("tier0_calibration", SKU, "stream", "group", "A", 100., 0., 0.,
                    .01, 1.01, static_attrs={"read_bytes": 27_000_000}, parity_ok=True)


def test_stream_grid_four_dimensions_and_permutation():
    attrs = tuple(dict(read_bytes=10**6*(i+1), write_bytes=10**6*(i % 5+1),
                       launches=i % 4+1, barriers=i % 3) for i in range(12))
    model = cal._stream_model(attrs, P)
    A, lo, hi = cal.learning_stream_design(attrs, P)
    assert A.shape == (12, 4) and lo.shape == hi.shape == (4,) and np.linalg.matrix_rank(A) == 4
    assert np.array_equal(cal.learning_stream_prior_precision(), model.precision)
    times = model.predict(model.prior*[.97, .95, 1.03, 1.04])
    params = cal._map_search(model, np.log(times), np.ones(12), [0, 1, 2, 3])
    assert np.all(params != 0)
    rows = [replace(ROW, group_id=str(i), duration_us=float(t), static_attrs=a)
            for i, (a, t) in enumerate(zip(attrs, times))]
    calibrator = cal.PhysicalCalibrator()
    initial = calibrator.fit_learning(rows, SKU, P)
    assert initial.accepted and initial.tier_b_map() != cal._tier_b_priors(P)
    for seed in range(4901, 4921):
        random.Random(seed).shuffle(rows)
        assert calibrator.fit_learning(rows, SKU, P).to_dict() == initial.to_dict()


def test_fisher_crossing_continuity():
    def solve(t, continuous):
        work = [np.array([.5+t, 0., 0.]), np.array([0., .5-t, 0.])]
        fixed = 1.-sum(work)
        model = cal._PhysicalModel([(k, a, 1, 1., np.sqrt(10.), .5, 2.) for k, a in zip("xy", work)], fixed)
        rows = [replace(ROW, duration_us=float(np.exp(.1))) for _ in range(3)]
        params, _, clamped = cal._fit_physical(model, rows, continuous=continuous)
        if continuous:
            assert clamped == ()
        return np.log(list(params.values()))
    assert np.max(abs(solve(1e-8, False)-solve(-1e-8, False))) > .1
    for gap in (1e-4, 1e-6, 1e-8):
        assert np.max(abs(solve(gap, True)-solve(-gap, True))) < gap


def test_clamp_boundary_continuity_and_intervals():
    rows = [replace(ROW, duration_us=1.01) for _ in range(3)]
    def solve(t):
        work = np.full(3, np.sqrt((.25+t)/sum(cal._weights(rows))))
        model = cal._PhysicalModel([("x", work, 1, 1., 1., .5, 2.)], 1.-work)
        params, pinned, clamped = cal._fit_physical(model, rows, continuous=True)
        assert not clamped and not pinned
        dof, ci = cal._uncertainty(model, rows, params, pinned, True)
        assert ci[0][1][0] < params["x"] < ci[0][1][1] and dof <= 1
        return params["x"]
    minus, plus = solve(-1e-8), solve(1e-8)
    assert abs(plus-minus) < 1e-7 and min(plus, minus) > 1.


def test_decoupled_overlay_and_logo():
    rows = [replace(ROW, kernel_class="quant_gemm_w8a8", group_id=str(i//2),
                    duration_us=2.*i, static_attrs=dict(elems=i*100_000, ops=1, launches=0))
            for i in range(1, 13)]
    other = replace(ROW, kernel_class="fused_epilogue_elemwise")
    streams = [ROW, replace(ROW, duration_us=250.)]
    overlay = cal.PhysicalCalibrator().fit_learning(rows+[other]+streams, SKU, P)
    assert overlay.accepted and not overlay.rejection_reasons
    assert overlay.tier_b_map() == cal._tier_b_priors(P)
    assert overlay.regime(other.kernel_class).decision == "diagnostic"
    regime = overlay.regime(rows[0].kernel_class)
    assert regime.decision == "enabled" and regime.fisher_clamped == ()
    assert [name for name, _ in regime.ci90] == sorted(regime.params_map())
    assert all(0 < a <= regime.param(name) <= b for name, (a, b) in regime.ci90)
    X, baseline = cal.learning_regime_design(rows[0].kernel_class, tuple(r.static_attrs for r in rows), P)
    assert X.shape == (12, 3) and np.all(baseline > 0)
    rejected = cal.PhysicalCalibrator().fit_learning([replace(other, diagnostic_only=True)], SKU, P)
    assert not rejected.accepted
    groups = tuple((i,) for i in range(4))
    obs = np.ones(4)
    assert cal.learning_logo_decision(obs, obs*2, obs, groups)["decision"] == "enabled"
    assert cal.learning_logo_decision(obs, obs, obs, groups)["decision"] == "diagnostic"
    assert cal.learning_logo_decision(obs, obs*2, obs, ((0, 1), (2, 3)))["decision"] == "diagnostic"


def test_affine_independent_quadratic_oracle_and_limits():
    rng = np.random.default_rng(490103)
    for d in range(1, 12):
        A = rng.normal(size=(24, d))
        y = rng.normal(size=24)*.01
        w = rng.uniform(.2, 2., size=24)
        base = rng.normal(size=(d, d))
        P0 = base.T@base+np.eye(d)*.1
        lo, hi = -np.ones(d), np.ones(d)
        exact = np.linalg.solve(P0+(A.T*w)@A, A.T@(w*y))
        assert np.max(abs(A@exact-y)) < .12
        fit = fit_affine(A, y, w, P0, lo, hi)
        assert fit.certified and np.max(abs(fit.u-exact)) < 1e-10
        assert fit.strong_convexity_mu == pytest.approx(np.linalg.eigvalsh(P0)[0])
        perm = rng.permutation(len(y))
        replay = fit_affine(A[perm], y[perm], w[perm], P0, lo, hi)
        assert np.array_equal(replay.u, fit.u) and np.array_equal(replay.covariance, fit.covariance)
        assert np.linalg.eigvalsh(fit.covariance)[0] > 0
        robust = fit_affine(A, y*100, w*10, P0, .2*lo, .2*hi)
        assert robust.certified and robust.gradient_inf_norm <= 1e-12*max(1., np.linalg.norm(P0, np.inf))
    assert fit_affine([[1.]], [8.], [1.], [1.], [-1.], [1.]).u[0] == pytest.approx(.12)
    assert fit_affine([[1.]], [8.], [1.], [1.], [-1.], [.05]).u[0] == .05
    failed = fit_affine([[1.]], [8.], [1.], [1.], [-1.], [1.], max_iter=0)
    assert not failed.certified and failed.reasons == ("FIT_UNCERTIFIED",) and not failed.u.any()
    for precision in ([0.], [-1.], [float("nan")]):
        with pytest.raises(ValueError):
            fit_affine([[1.]], [0.], [1.], precision, [-1.], [1.])


def test_default_off_imports(tmp_path):
    tables = Path(cal.__file__).parent/"tables"
    before = {p: p.stat().st_mtime_ns for p in tables.rglob("*")}
    script = """
import sys
import selkie, selkie.learn_math, selkie.runtime.learn_contracts, selkie.runtime.learn_store, selkie.runtime.learn_fit
assert not {'torch', 'mlx', 'jax', 'jaxlib', 'cupy', 'triton', 'cuda'}.intersection(sys.modules)
"""
    env = dict(os.environ, HOME=str(tmp_path), PYTHONDONTWRITEBYTECODE="1")
    env.pop("SELKIE_LEARN_DIR", None)
    subprocess.run([sys.executable, "-c", script], env=env, check=True)
    assert not (tmp_path/".cache"/"selkie"/"learn").exists()
    assert {p: p.stat().st_mtime_ns for p in tables.rglob("*")} == before
