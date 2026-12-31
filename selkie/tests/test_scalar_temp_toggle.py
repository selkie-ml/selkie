"""CPU contracts for scalar temperature in generated Metal heads and frozen BMA."""
from dataclasses import replace

import numpy as np
import pytest

from selkie.runtime import (
    FrozenBMAConfig, compute_exact_row_lse, compute_frozen_bma_state, mix_frozen_bma_logits,
)
_TEMPERATURES = (.94, .9508239925024098)
def _stock_lse(values):
    peak = values.max(axis=-1)
    return peak + np.log(np.exp(values - peak[..., None]).sum(axis=-1))


@pytest.mark.parametrize("options", [{}, dict(logit_temperature=1.), dict(logit_temperature=1)],
                         ids=["default", "float", "int"])
def test_unit_temperature_matches_unscaled_fp64_math(options):
    cfg = FrozenBMAConfig(3, .6, 43, **options)
    assert cfg.logit_temperature == 1.
    logits = np.random.default_rng(67).normal(size=(3, 47))
    logits[:, 43:] = [np.inf, -np.inf, np.nan, 1e30]
    live = logits[:, :43]
    logs = np.log([.6, .3, .1])
    # Preserve stock centering and summation order, with no temperature arithmetic.
    peaks = live.max(axis=1)
    centered = live - peaks[:, None]
    centered_lse = _stock_lse(centered)
    expected_lse = peaks + centered_lse
    terms = centered - centered_lse[:, None] + logs[:, None]
    expected = np.full(logits.shape[1], -np.inf)
    expected[:43] = _stock_lse(terms.T)
    assert np.array_equal(compute_exact_row_lse(logits, 43, **options), expected_lse)
    result = mix_frozen_bma_logits(cfg, logits, logs)
    assert np.array_equal(result.live_lse_by_stream, expected_lse)
    assert np.array_equal(result.log_p_mix, expected)
    assert result.argmax_token == np.argmax(expected)
    assert result.mix_lse == _stock_lse(expected[:43])


def _two_sum(x, y):
    total = x + y
    b = total - x
    return total, (x - (total - b)) + (y - b)


def _scale(hi, lo, k):
    product = hi * k
    # FP64 holds an exact FP32 product, emulating fma(hi, k, -product).
    residual = (hi.astype(np.float64) * k - product).astype(np.float32)
    return _two_sum(product, residual + lo * k)


def _merge(x, y):
    """Metal lse_merge on parallel (peak, mass.hi, mass.lo) states."""
    peak = np.maximum(x[0], y[0])
    # Empty lanes have zero mass. Avoid subtracting -inf from itself.
    anchor = np.where(np.isneginf(peak), np.float32(0), peak)
    xh, xl = _scale(x[1], x[2], np.exp(x[0] - anchor))
    yh, yl = _scale(y[1], y[2], np.exp(y[0] - anchor))
    hi, lo = _two_sum(xh, yh)
    hi, lo = _two_sum(hi, lo + (xl + yl))
    return peak, hi, lo


def _shuffle(state):
    delta = state[0].shape[-1] // 2
    while delta:
        state = _merge(tuple(x[..., :delta] for x in state),
                       tuple(x[..., delta:] for x in state))
        delta //= 2
    return tuple(x[..., 0] for x in state)


def _lse_value(state):
    peak, hi, lo = state
    return peak + np.log(hi + lo)


def _head_lse(logits, live):
    # ms_head_kt2 pairs columns 32 apart in each lane, then sums the 32 lanes.
    panels = np.pad(logits[:, :live], ((0, 0), (0, -live % 64)), constant_values=-np.inf)
    tiles = panels.reshape(len(logits), -1, 64)
    peak = tiles.max(axis=-1)
    exp = np.exp(tiles - peak[..., None])
    mass = exp[..., :32] + exp[..., 32:]
    for delta in (16, 8, 4, 2, 1):
        mass = mass[..., :delta] + mass[..., delta:]
    # ms_pack reduces strided tiles per thread, then 32 lanes and 8 warps.
    pad = ((0, 0), (0, -peak.shape[1] % 256))
    peaks = np.pad(peak, pad, constant_values=-np.inf)
    masses = np.pad(mass[..., 0], pad)
    state = None
    for start in range(0, peaks.shape[1], 256):
        p = peaks[:, start:start + 256]
        m = masses[:, start:start + 256]
        stripe = (p, m, np.zeros_like(m))
        state = stripe if state is None else _merge(state, stripe)
    warps = _shuffle(tuple(x.reshape(len(logits), 8, 32) for x in state))
    return _lse_value(_shuffle(warps))


def _mix_fp32(logits, live, lse, logs):
    # ms_bma_mix_stage1 accumulates members in order for each live token.
    result = np.full(logits.shape[1], -np.inf, dtype=np.float32)
    acc = None
    for row, lw in enumerate(np.asarray(logs, dtype=np.float32)):
        if np.isneginf(lw):
            continue
        term = lw + (logits[row, :live] - lse[row])
        member = (term, np.ones_like(term), np.zeros_like(term))
        acc = member if acc is None else _merge(acc, member)
    result[:live] = _lse_value(acc)
    return result


def _raw_rows(case, live, width):
    rng = np.random.default_rng(172)
    raw = rng.normal(0, 4, size=(5, width)).astype(np.float32)
    if case == "near-ties":
        raw[:, :live] = -np.abs(raw[:, :live])
        raw[:, [0, live - 1]] = [1., 1.000012]
    elif case == "saturation":
        raw[:, [0, 63, live - 1]] = [-500., 500., 500.]
    elif case == "zero":
        raw.fill(0)
    elif case == "tiny":
        raw[:, :live] = rng.uniform(-1e-5, 1e-5, (5, live))
        raw[:, [32, live - 1]] = [5e-5, 7e-5]
    elif case == "full":
        raw[1] = -np.abs(raw[1])
        raw[1, [0, live - 1]] = [1., 1.000012]
        raw[2, [0, 63, live - 1]] = [-500., 500., 500.]
        raw[3] = 0.
        raw[4] = rng.uniform(-1e-5, 1e-5, width)
        raw[4, live - 1] = 7e-5
    raw[:, live:] = np.resize([np.inf, -np.inf, np.nan, 1e30], width - live)
    return raw


@pytest.mark.parametrize("temperature", _TEMPERATURES)
@pytest.mark.parametrize("case", ["random", "near-ties", "saturation", "zero", "tiny", "full"])
def test_fp32_head_lse_and_mixture_against_fp64(temperature, case):
    live, width = (200058, 201024) if case == "full" else (443, 512)
    raw = _raw_rows(case, live, width)
    soft = 30.0
    # UNPAD is enforced by the LSE-enabled head, which also selects greedy tokens.
    activation = np.tanh(np.clip(raw[:, :live] / np.float32(soft), -15, 15))
    stock = np.float32(soft) * activation
    folded = np.full_like(raw, -np.inf)
    folded[:, :live] = np.float32(soft / temperature) * activation
    reference = raw.astype(np.float64)
    reference[:, :live] = soft * np.tanh(np.clip(reference[:, :live] / soft, -15, 15))
    assert np.isfinite(folded[:, :live]).all() and np.isneginf(folded[:, live:]).all()
    assert np.max(np.abs(folded[:, :live] - reference[:, :live] / temperature)) < 1e-5
    assert np.array_equal(folded.argmax(axis=1), stock.argmax(axis=1))
    assert np.array_equal(folded.argmax(axis=1), reference[:, :live].argmax(axis=1))

    lse = _head_lse(folded, live)
    expected_lse = compute_exact_row_lse(reference, live, logit_temperature=temperature)
    assert lse.dtype == np.float32 and np.isfinite(lse).all()
    np.testing.assert_allclose(lse, expected_lse, rtol=0, atol=2e-5)
    for prior in (.8, 1.):  # A unit prior masks all secondary members with -inf.
        cfg = FrozenBMAConfig(5, prior, live, logit_temperature=temperature)
        weights = cfg.log_prior()
        actual = _mix_fp32(folded, live, lse, weights)
        expected = mix_frozen_bma_logits(cfg, reference, weights)
        assert np.isfinite(actual[:live]).all() and np.isneginf(actual[live:]).all()
        assert np.isneginf(expected.log_p_mix[live:]).all()
        np.testing.assert_allclose(actual, expected.log_p_mix, rtol=0, atol=5e-5)
        assert actual.argmax() == expected.argmax_token


@pytest.mark.parametrize("bad", [0, 0., -0., -.5, np.nan, np.inf, -np.inf, True, False,
                                 np.bool_(True), np.timedelta64(10, "ns"), "0.94", None,
                                 1e-45, 1e39, 1e45])
@pytest.mark.parametrize("entry", [FrozenBMAConfig, compute_exact_row_lse])
def test_invalid_temperature(entry, bad):
    args = ()
    if entry is compute_exact_row_lse:
        args = (np.zeros((2, 4)), 4)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="logit_temperature"):
        entry(*args, logit_temperature=bad)

@pytest.mark.parametrize("bad", [1, "yes"])
def test_pre_scaled_must_be_boolean(bad):
    cfg = FrozenBMAConfig(2, .8, 3, logit_temperature=.94)
    z = np.zeros((2, 3))
    with pytest.raises(ValueError, match="pre_scaled"):
        compute_exact_row_lse(z, 3, pre_scaled=bad)
    with pytest.raises(ValueError, match="pre_scaled"):
        mix_frozen_bma_logits(cfg, z, cfg.log_prior(), pre_scaled=bad)


def test_conflicting_source_or_frozen_temperature():
    cfg = FrozenBMAConfig(2, .8, 3, logit_temperature=.94)
    z = np.zeros((2, 3))
    state = compute_frozen_bma_state(cfg, np.empty((2, 0)))
    with pytest.raises(ValueError, match="conflicting"):
        mix_frozen_bma_logits(cfg, z, state, source_logit_temperature=.94)
    for source in (.8, 1.):
        with pytest.raises(ValueError, match="pre_scaled"):
            mix_frozen_bma_logits(cfg, z, state, source_logit_temperature=source,
                                  pre_scaled=True)
    mismatched = compute_frozen_bma_state(replace(cfg, logit_temperature=1.), np.empty((2, 0)))
    with pytest.raises(ValueError, match="frozen state disagrees"):
        mix_frozen_bma_logits(cfg, z, mismatched)


def test_single_scaling_paths_are_identical():
    plain = FrozenBMAConfig(3, .7, 43)
    cfg = replace(plain, logit_temperature=.94)
    z = np.random.default_rng(83).normal(size=(3, 47))
    scaled = z / .94
    evidence = np.array([[-.5, -.8], [-.2, -.1], [-.9, -.6]])
    plain_state = compute_frozen_bma_state(plain, evidence)
    scaled_state = compute_frozen_bma_state(cfg, evidence)
    assert plain_state.log_weights == scaled_state.log_weights
    expected = mix_frozen_bma_logits(plain, scaled, plain_state, top_k=5)
    assert len(expected.top_k_tokens) == len(expected.top_k_log_probs) == 5
    for config, logits, source, pre_scaled in (
        (plain, scaled, .94, False), (cfg, z, 1., False), (cfg, scaled, .94, True),
    ):
        state = plain_state if config is plain else scaled_state
        result = mix_frozen_bma_logits(config, logits, state, source_logit_temperature=source,
                                       pre_scaled=pre_scaled, top_k=5)
        assert np.array_equal(result.log_p_mix, expected.log_p_mix)
        assert np.array_equal(result.live_lse_by_stream, expected.live_lse_by_stream)
        assert result.argmax_token == expected.argmax_token
        assert result.max_log_prob == expected.max_log_prob
        assert result.mix_lse == expected.mix_lse
        assert result.entropy_nats == expected.entropy_nats
        assert result.top_k_tokens == expected.top_k_tokens
        assert result.top_k_log_probs == expected.top_k_log_probs
        lse = compute_exact_row_lse(logits, 43, logit_temperature=config.logit_temperature,
                                    pre_scaled=pre_scaled)
        assert np.array_equal(lse, expected.live_lse_by_stream)


def test_p1_stale_stream_lse_rejected_when_rescaling():
    cfg = FrozenBMAConfig(2, 0.43, 2, logit_temperature=0.94)
    logits = np.array([[4., 0.], [0., 2.]], dtype=np.float64)
    state = compute_frozen_bma_state(cfg, np.empty((2, 0)))
    stock_lse = compute_exact_row_lse(logits, 2, logit_temperature=1.0)
    with pytest.raises(ValueError, match="stream_lse"):
        mix_frozen_bma_logits(cfg, logits, state, stream_lse=stock_lse)
    # Pre-scaled path with matching scaled LSE succeeds and matches unscaled recomputation.
    scaled = logits / 0.94
    scaled_lse = compute_exact_row_lse(logits, 2, logit_temperature=0.94)
    ref = mix_frozen_bma_logits(cfg, logits, state)
    got = mix_frozen_bma_logits(cfg, scaled, state, stream_lse=scaled_lse,
                                pre_scaled=True, source_logit_temperature=0.94)
    assert got.argmax_token == ref.argmax_token
    assert got.mix_lse == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(got.log_p_mix, ref.log_p_mix, rtol=0, atol=1e-12)


def test_p2_review_regressions():
    # Relative tolerance on pre_scaled temperature match rejects 1e-16 vs 1e-14.
    cfg_small = FrozenBMAConfig(2, 0.8, 3, logit_temperature=1e-14)
    st_small = compute_frozen_bma_state(cfg_small, np.empty((2, 0)))
    with pytest.raises(ValueError, match="matching"):
        mix_frozen_bma_logits(cfg_small, np.zeros((2, 3)), st_small,
                              pre_scaled=True, source_logit_temperature=1e-16)
