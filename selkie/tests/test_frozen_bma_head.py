"""CPU contracts for prompt-frozen mixtures, generated plans and episode state."""
import ast
from dataclasses import FrozenInstanceError, replace
import math
from pathlib import Path
import re
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from selkie.cli import _imports
from selkie.lower.execution_plan import AccessMode, verify_execution_plan
from selkie.runtime import (
    DEFAULT_UNPADDED_VOCAB_SIZE, FREEZE_POLICY, FrozenBMAConfig, FrozenBMAResult,
    FrozenBMAState, bayes_worst_case_regret_bits, compute_exact_row_lse,
    compute_frozen_bma_state, frozen_bma, mix_frozen_bma_logits,
)


def test_portable_isolation():
    tree = ast.parse(Path(frozen_bma.__file__).read_text())
    for line, target in _imports(tree, frozen_bma.__package__):
        assert target.partition(".")[0] in sys.stdlib_module_names | {"numpy"}, (line, target)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"sku", "arch", "device_uuid", "chip"}
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert not node.value.lower().startswith(
                ("apple", "nvidia", "m5", "b200", "sm100", "tpu", "v6e"))


def test_portable_default_prior_and_prompt_only():
    config = FrozenBMAConfig()
    assert config.n_streams == 5 and config.prior_w0 == .8
    assert config.unpadded_vocab_size == DEFAULT_UNPADDED_VOCAB_SIZE == 200058
    assert config.frozen_after_conditioning and config.freeze_policy == FREEZE_POLICY
    assert FREEZE_POLICY == "frozen_after_prompt_cond"
    logs = config.log_prior()
    assert logs.dtype == np.float64 and not logs.flags.writeable
    np.testing.assert_allclose(np.exp(logs), [.8, .05, .05, .05, .05], atol=1e-15)
    empty = np.empty((5, 0), np.float32)
    state = compute_frozen_bma_state(config, empty)
    assert isinstance(state, FrozenBMAState) and state.verify_frozen() is True
    assert state.n_cond_tokens == 0
    np.testing.assert_allclose(state.log_weights, logs, atol=1e-15)
    assert state.worst_case_bayes_regret_bits == pytest.approx(-math.log2(.8))
    with pytest.raises(ValueError, match="question-likelihood conditioning is forbidden"):
        compute_frozen_bma_state(config, empty, is_question_tokens=True)
    with pytest.raises(FrozenInstanceError):
        config.frozen_after_conditioning = False
    with pytest.raises(FrozenInstanceError):
        state.weights = ()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_portable_probability_reference_and_frozen_reuse(dtype):
    config = FrozenBMAConfig(3, .6, 29)
    rng = np.random.default_rng(47)
    evidence = -rng.random((3, 17)).astype(dtype)
    weights = [.6, .2, .2] * np.exp(evidence.astype(float)).prod(axis=1)
    weights /= weights.sum()
    state = compute_frozen_bma_state(config, evidence)
    assert state.n_cond_tokens == 17
    snapshot = replace(state)
    evidence.fill(np.nan)
    np.testing.assert_allclose(state.weights, weights, atol=1e-12, rtol=0)
    for offset in (0., 500., -500.):
        logits = (rng.normal(size=(3, 32)) + offset).astype(dtype)
        exp = np.exp(logits[:, :29].astype(float))
        lse = np.log(exp.sum(axis=1))
        ref = (weights[:, None] * exp / exp.sum(axis=1, keepdims=True)).sum(axis=0)
        top = np.argsort(-ref)[:5]
        np.testing.assert_allclose(compute_exact_row_lse(logits, 29), lse, atol=1e-12, rtol=0)
        scalar = compute_exact_row_lse(logits[2], 29)
        assert scalar.shape == () and scalar.dtype == np.float64
        assert float(scalar) == pytest.approx(lse[2], abs=1e-12)
        for source, supplied in ((state, None), (state.log_weights, lse)):
            out = mix_frozen_bma_logits(config, logits, source, stream_lse=supplied, top_k=5)
            assert isinstance(out, FrozenBMAResult)
            assert out.argmax_token == top[0] and out.top_k_tokens == tuple(top)
            assert out.log_p_mix.dtype == np.float64 and not out.log_p_mix.flags.writeable
            assert out.log_p_mix.shape == (32,) and np.isneginf(out.log_p_mix[29:]).all()
            np.testing.assert_allclose(out.live_lse_by_stream, lse, atol=1e-12, rtol=0)
            np.testing.assert_allclose(out.log_p_mix[:29], np.log(ref), atol=1e-12, rtol=0)
            np.testing.assert_allclose(out.top_k_log_probs, np.log(ref[top]), atol=1e-12, rtol=0)
            assert out.max_log_prob == pytest.approx(math.log(ref.max()), abs=1e-12)
            assert out.mix_lse == pytest.approx(0., abs=1e-12)
            assert out.entropy_nats == pytest.approx(-sum(ref * np.log(ref)), abs=1e-12)
        assert state == snapshot and state.verify_frozen()
    # A supplied normalizer is consumed directly. Its error is visible in mix_lse.
    out = mix_frozen_bma_logits(config, logits, state, stream_lse=lse + .125)
    assert out.mix_lse == pytest.approx(-.125, abs=1e-12)


def test_portable_full_vocabulary_poison_and_prior_regret():
    config = FrozenBMAConfig()
    n = config.unpadded_vocab_size
    z = np.random.default_rng(19).normal(size=(5, 201024)).astype(np.float32)
    z[0, n - 1] = 30.
    z[1:, n - 1] = -1000.
    z[:, n:] = np.resize([np.nan, np.inf, -np.inf, 1e30], z.shape[1] - n)
    state = compute_frozen_bma_state(config, np.empty((5, 0)))
    out = mix_frozen_bma_logits(config, z, state)
    ref = np.exp(z[:, :n].astype(float))
    np.testing.assert_allclose(compute_exact_row_lse(z, n), np.log(ref.sum(axis=1)),
                               rtol=0, atol=1e-12)
    ref /= ref.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(out.log_p_mix[:n], np.log((np.array(state.weights)[:, None] * ref)
                                                        .sum(axis=0)), rtol=0, atol=1e-12)
    assert np.isneginf(out.log_p_mix[n:]).all() and out.argmax_token == n - 1
    assert out.top_k_tokens == out.top_k_log_probs == ()
    regret = (np.log(ref[0]) - out.log_p_mix[:n]) / math.log(2)
    assert regret.max() == pytest.approx(bayes_worst_case_regret_bits(.8), abs=1e-12)


@pytest.mark.parametrize("count", [1, 5, 32])
def test_portable_degenerate_prior_and_ties(count):
    config = FrozenBMAConfig(count, 1., 4)
    evidence = np.zeros((count, 2))
    evidence[0] = -1000.
    state = compute_frozen_bma_state(config, evidence)
    assert state.log_weights == (0.,) + (-math.inf,) * (count - 1)
    assert state.weights == (1.,) + (0.,) * (count - 1)
    z = np.tile([0., 1000., 0., 0., np.nan], (count, 1))
    z[0, :4] = (1., -2000., 1., 1.)
    out = mix_frozen_bma_logits(config, z, state, top_k=4)
    assert out.argmax_token == 0 and out.top_k_tokens == (0, 2, 3, 1)
    assert out.entropy_nats == pytest.approx(math.log(3), abs=1e-12)
    assert out.log_p_mix[1] == pytest.approx(-2001. - math.log(3), abs=1e-12)


@pytest.mark.parametrize("bad", [False, True, "1", None, 0, -.1, 1.1, np.nan, np.inf])
def test_portable_invalid_prior(bad):
    with pytest.raises(ValueError):
        bayes_worst_case_regret_bits(bad)
    with pytest.raises(ValueError):
        FrozenBMAConfig(prior_w0=bad)


@pytest.mark.parametrize("changes", [
    dict(n_streams=True), dict(n_streams=0), dict(n_streams=1), dict(n_streams=2.),
    dict(n_streams=33), dict(unpadded_vocab_size=0), dict(unpadded_vocab_size=True),
    dict(unpadded_vocab_size=2.), dict(frozen_after_conditioning=False),
    dict(frozen_after_conditioning=1), dict(freeze_policy="online"),
])
def test_portable_invalid_config(changes):
    with pytest.raises(ValueError):
        FrozenBMAConfig(**changes)


def test_portable_live_width_independent_of_conditioning_and_extreme_logits():
    state = compute_frozen_bma_state(FrozenBMAConfig(1, 1.), np.empty((1, 0)))
    config = replace(state.config, unpadded_vocab_size=2)
    for z in ([[2, 1, 999]], np.array([[2., 1.]], np.float16)):
        out = mix_frozen_bma_logits(config, z, state)
        assert out.argmax_token == 0 and out.mix_lse == pytest.approx(0., abs=1e-12)
    z = np.array([[1.e308, -1.e308]])
    out = mix_frozen_bma_logits(config, z, state)
    assert out.entropy_nats == 0. and out.log_p_mix[1] == -np.inf


def test_portable_state_and_input_validation():
    config = FrozenBMAConfig(2, .75, 3)
    z = np.zeros((2, 3))
    state = compute_frozen_bma_state(config, z)
    external = np.array(state.weights)
    copied = replace(state, weights=external)
    external[:] = 0
    assert copied == state and isinstance(copied.weights, tuple)
    for changes in (dict(weights=(.5, .5)), dict(log_weights=(0., 0.)), dict(weights=(1.,)),
                    dict(weights=(np.nan, .25)), dict(n_cond_tokens=-1), dict(n_cond_tokens=True),
                    dict(freeze_policy="online"), dict(worst_case_bayes_regret_bits=0.)):
        with pytest.raises(ValueError):
            replace(state, **changes)
    invalid = (z[0], z[:1], z[:, :, None], z + np.inf, z + np.nan)
    for x in (*invalid, z.astype(np.float16), z.astype(int)):
        with pytest.raises(ValueError):
            compute_frozen_bma_state(config, x)
    for x in invalid:
        with pytest.raises(ValueError):
            mix_frozen_bma_logits(config, x, state)
    for x in (z[:, :2], z[:, :, None], z + np.nan, z - np.inf, z.astype(complex)):
        with pytest.raises(ValueError):
            compute_exact_row_lse(x, 3)
    for logs in ((0., 0.), (-np.inf, 0.), (np.nan, 0.), (0., np.inf), (0.,), ((0., 0.),)):
        with pytest.raises(ValueError):
            mix_frozen_bma_logits(config, z, logs)
    for options in (dict(stream_lse=[0.]), dict(stream_lse=[0., np.inf]),
                    dict(top_k=True), dict(top_k=-1), dict(top_k=4), dict(top_k=1.)):
        with pytest.raises(ValueError):
            mix_frozen_bma_logits(config, z, state, **options)
    with pytest.raises(ValueError):
        mix_frozen_bma_logits(replace(config, n_streams=3), np.zeros((3, 3)), state)
    object.__setattr__(state, "log_weights", (0., 0.))
    with pytest.raises(ValueError):
        state.verify_frozen()
    with pytest.raises(ValueError):
        mix_frozen_bma_logits(config, z, state)
