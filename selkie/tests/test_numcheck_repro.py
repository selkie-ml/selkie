"""Pin failures on the original inputs, then replay their reduced witnesses."""
from dataclasses import replace
import json
import subprocess
import sys

import numpy as np
import pytest

from selkie.numcheck.diagnose import find_worst_coord
from selkie.numcheck.registry import default_registry
from selkie.numcheck.report import dumps, format_report
from selkie.numcheck.runner import run_suite
from selkie.numcheck.shrink import read_recipe, shrink_recipe
from selkie.numcheck.types import FailureKey, ReproRecipe, Tier


def test_worst_prefers_nonfinite_even_on_later_output():
    got = (np.array([1e9, 2.]), np.array([[0., np.nan]]))
    ref = (np.zeros(2), np.zeros((1, 2)))
    w = find_worst_coord(got, ref, kl_mbpb=.3)
    assert w.output_index == 1 and w.index == (0, 1)
    assert np.isnan(w.candidate) and np.isinf(w.abs_err) and w.kl_mbpb == .3


@pytest.mark.parametrize("fault", ["tail_mask_off_by_1", "batch_cross_contamination"])
def test_shrink_keeps_original_evidence_and_cli_replays(fault, tmp_path):
    full = run_suite(mutation=fault, shrink=False)
    reduced = run_suite(mutation=fault)
    assert full.exit_code == reduced.exit_code == 1
    assert reduced.autopsies == full.autopsies
    assert reduced.failures == full.failures
    assert "worst_coord" in format_report(reduced)
    recipe, = reduced.repros
    assert recipe.failure_key == full.failures[0]
    assert recipe.cli_command.startswith("python3 -B -m selkie numcheck --repro ")
    assert len(recipe.lanes) < len(full.repros[0].lanes)
    assert sum(dict(recipe.shape).values()) < sum(dict(full.repros[0].shape).values())
    if recipe.boundary_class == "batch":
        assert dict(recipe.shape)["batch"] == 2
    else:
        coord = reduced.autopsies[0].worst_coord
        assert coord.output_index == 1
        assert coord.index[1] == dict(full.repros[0].shape)["tail"] - 1
    data = dumps(recipe)
    assert read_recipe(data, default_registry()) == recipe
    path = tmp_path / "witness.json"
    path.write_text(data)
    for source in ("-", str(path)):
        replay = subprocess.run([sys.executable, "-B", "-m", "selkie", "numcheck",
                                 "--repro", source, "--json"], input=data, text=True,
                                capture_output=True, timeout=5)
        assert replay.returncode == 1, replay.stderr
        result = json.loads(replay.stdout)
        assert result["failures"] == [json.loads(data)["failure_key"]]
        assert result["cases"][0]["shape"] == json.loads(data)["shape"]


def test_limits_key_and_structural_constraints():
    key = FailureKey("example", "forward", "mismatch", "prime", "cpu")
    original = ReproRecipe(1, "cpu", "example", Tier.STANDARD, 7,
                           (("flags", 1), ("B", 3), ("L", 19), ("K", 256), ("p_len", 5),
                            ("split_k", 4), ("pos_offset", 513), ("density", 8)),
                           (0, 1, 2), "forward", key, "prime", "")
    seen = []

    def reproduce(candidate):
        seen.append(candidate)
        shape = dict(candidate.shape)
        if shape["K"] < 128:
            return replace(key, check_name="different")
        return key

    result = shrink_recipe(original, reproduce, budget_trials=64, cap_s=5.,
                           alignment=(("K", 64),), clock=lambda: 0.)
    assert result.lanes == (0,)
    assert dict(result.shape) == dict(flags=0, B=1, L=2, K=128, p_len=0,
                                      split_k=1, pos_offset=0, density=1)
    assert any(dict(c.shape)["K"] == 64 for c in seen)
    assert all(dict(c.shape)["K"] % 64 == 0 for c in seen)
    seen.clear()
    shrink_recipe(original, reproduce, budget_trials=3, cap_s=5., clock=lambda: 0.)
    assert len(seen) == 3
    seen.clear()
    shrink_recipe(original, reproduce, budget_trials=512, cap_s=1., clock=lambda: .5 * len(seen))
    assert len(seen) == 2


def test_recipe_is_data_only(tmp_path):
    recipe, = run_suite(mutation="tail_mask_off_by_1", shrink=False).repros
    marker = tmp_path / "marker"
    data = json.loads(dumps(recipe))
    data["cli_command"] = f"touch {marker}"
    data["mutation"] = None
    result = run_suite(repro=read_recipe(json.dumps(data), default_registry()))
    assert result.ok and not marker.exists()
    for key, value in (("shape", [["n", 2**31]]), ("lanes", [-1]), ("version", 3),
                       ("unknown", "arbitrary"), ("backend", "unregistered")):
        with pytest.raises(ValueError):
            read_recipe(json.dumps({**data, key: value}), default_registry())
