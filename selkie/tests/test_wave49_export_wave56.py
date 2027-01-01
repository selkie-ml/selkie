"""Closed, read-only Wave 56 and local physics exports."""
from dataclasses import replace
from hashlib import sha256
import json
import math

import pytest

from selkie.learn_math import Design, Observation, digest_json, summarize
from selkie.runtime.learn_contracts import Control, DecisionRecord, RegretCertificate
from selkie.runtime.learn_export import (export_local_physics_posterior, export_wave56, export_wave56_readonly,
                                         measured_regret, snapshot_from_json, snapshot_to_json)
from selkie.runtime.learn_fit import fit_posterior, physical_priors
from selkie.runtime.learn_store import LearnStore
from selkie.target import LearnKey, SYNTHETIC_M5U_PROFILE as PROFILE


KEY = LearnKey("0.3.0", digest_json(1), "13.4", digest_json(2))
MEASURED = DecisionRecord(1, digest_json(3), digest_json(4), digest_json(5), 12., 10.,
                          measured_regret(12., (10.,)), "measured", digest_json(6), "pending", 2, -.3)
OTHER = replace(MEASURED, index=2, comparison_kind="counterfactual", regret=.75)


@pytest.fixture
def posterior():
    design = Design(key_digest=KEY.digest, physical_priors=physical_priors(PROFILE))
    rows = [Observation(f, digest_json(i), digest_json(i), (1., 0., 0., 0., 1.), .1)
            for i, f in enumerate(("dense", "gemm"))]
    return fit_posterior(summarize(rows, design=design), profile=PROFILE, key=KEY, design=design)


def _files(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest() if p.is_file() else None)
            for p in (root, *root.rglob("*"))}


@pytest.fixture
def snapshot(tmp_path, posterior):
    with LearnStore.open(KEY, root=tmp_path) as store:
        assert store.reserve_comparison(digest_json(7)) == 1
        assert store.compare_exchange_control(0, Control(KEY.digest, 1, decisions=(MEASURED, OTHER)))
        before = _files(tmp_path)
        result = export_wave56(store, posterior)
        assert _files(tmp_path) == before
    assert export_wave56_readonly(KEY, posterior, root=tmp_path) == result
    assert _files(tmp_path) == before
    return result


def test_wire_and_local_exports(snapshot, posterior):
    payload = snapshot_to_json(snapshot)
    assert snapshot_to_json(snapshot_from_json(payload)) == payload
    data = json.loads(payload)
    assert data["schema"] == "selkie.learn.wave56.v1"
    assert data["key_digest"] == KEY.digest and data["evidence_digest"] == posterior.evidence_digest
    assert data["decisions"] == [MEASURED.to_dict(), OTHER.to_dict()]
    assert data["decisions"][0]["kink_digest"] == digest_json(6)
    for wire, fit in zip(data["families"], posterior.families, strict=True):
        assert wire["conditional"] == fit.conditional.to_dict()
        assert wire["marginal_covariance"] == list(map(list, fit.marginal_covariance))
        assert wire["physical_jacobian"] == list(map(list, fit.physical_jacobian))
        assert set(wire) == {"family", "decision", "conditional", "marginal_covariance", "physical_jacobian"}
    local = export_local_physics_posterior(posterior, decisions=snapshot.decisions,
                                          priors={"physical": physical_priors(PROFILE)})
    assert local.posteriors["physical"].theta_map == physical_priors(PROFILE)
    for fit in posterior.families:
        regime = local.posteriors[fit.family]
        assert regime.u_mean == fit.conditional.mean and regime.u_cov_spd == fit.marginal_covariance
        assert math.isfinite(regime.cond_num)
        assert regime.marginal_ci90[0][0] < regime.theta_map[0] < regime.marginal_ci90[0][1]
    assert local.regret_certificate.logo_realized_regret == MEASURED.regret
    assert local.regret_certificate.max_group_regret == MEASURED.regret
    assert export_local_physics_posterior(posterior, decisions=(OTHER,)).regret_certificate == RegretCertificate()
    cert = RegretCertificate(max_group_regret=.7)
    assert export_local_physics_posterior(posterior, regret_certificate=cert).regret_certificate is cert


def test_absent_mismatched_and_corrupt_store(tmp_path, posterior):
    root = tmp_path / "missing" / "store"
    assert not export_wave56_readonly(KEY, posterior, root=root).decisions
    with pytest.raises(ValueError):
        export_wave56_readonly(replace(KEY, driver_version="other"), posterior, root=root)
    assert not list(tmp_path.iterdir())
    with LearnStore.open(KEY, root=root) as store:
        assert not export_wave56(store, posterior).decisions
        assert store.compare_exchange_control(0, Control(KEY.digest, 1))
        path = root / KEY.digest / "control.v1.json"
        path.write_text(path.read_text().replace(KEY.digest, "f" * 64))
        before = _files(root)
        with pytest.raises(ValueError):
            export_wave56(store, posterior)
        assert before == _files(root)


def test_measured_regret():
    assert measured_regret(3., [4., 3., 2.]) == .5
    assert measured_regret(3., [3. + 1e-13]) == 0.
    assert measured_regret(3., [4.]) is None
    assert measured_regret(3., ()) is None
    for bad in (0., -1., math.nan, math.inf, -math.inf, True):
        with pytest.raises(ValueError):
            measured_regret(bad, ())
        with pytest.raises(ValueError):
            measured_regret(1., [1., bad])


def test_malformed_wire_and_revalidation(snapshot):
    payload = snapshot_to_json(snapshot)
    for bad in ('{"a":1,"a":2}', payload.replace('"index":1', '"index":1,"index":1'),
                " " * (4 * 1024 * 1024) + payload, "NaN", "Infinity", "-Infinity", "1e999"):
        with pytest.raises(ValueError):
            snapshot_from_json(bad)
    for field in ("families", "decisions"):
        for items in (snapshot.to_dict()[field][::-1], snapshot.to_dict()[field][:1] * 2):
            with pytest.raises(ValueError):
                snapshot_from_json(json.dumps(snapshot.to_dict() | {field: items}))
    for key, value in (("schema", "other"), ("key_digest", "x"), ("evidence_digest", "abc"),
                       ("extra", []), ("coordinate_system", "other")):
        with pytest.raises(ValueError):
            snapshot_from_json(json.dumps(snapshot.to_dict() | {key: value}))
    for row, col, value in ((0, 1, 1e-11), (0, 0, -1.1e-10), (0, 0, math.inf)):
        data = snapshot.to_dict()
        data["physical"]["covariance"][row][col] = value
        with pytest.raises(ValueError):
            snapshot_from_json(json.dumps(data))
    data = snapshot.to_dict()
    data["families"][0]["marginal_covariance"][0][0] = -1.
    with pytest.raises(ValueError):
        snapshot_from_json(json.dumps(data))
    object.__setattr__(snapshot.physical, "mean", (math.nan,) * 4)
    with pytest.raises(ValueError):
        snapshot_to_json(snapshot)


def test_no_user_payload(snapshot):
    sentinel = "SECRET_PROMPT_TOKEN_XYZ"
    payload = snapshot_to_json(snapshot)
    for i in range(1024):
        data = json.loads(payload)
        raw = f"{sentinel}_{i}"
        value = (raw, [1, 2, 3], "/home/" + raw, {"weights": [raw]}, {"nested": {"prompt": raw}},
                 "dcfa38b4-a607-4075-9f24-595252433622")[i % 6]
        targets = ((data, "tokens"), (data["physical"], "model_name"), (data["families"][0], "weights"),
                   (data["decisions"][0], "prompt_hash"), (data["families"][1]["conditional"], "device_uuid"),
                   (data["decisions"][1], "selected_digest"), (data["physical"]["names"], 0),
                   (data["families"][0]["conditional"]["names"], 0), (data["decisions"][0], "log_e"))
        target, field = targets[i % len(targets)]
        target[field] = value
        with pytest.raises(ValueError):
            snapshot_from_json(json.dumps(data))
    assert sentinel not in payload and payload == snapshot_to_json(snapshot)
