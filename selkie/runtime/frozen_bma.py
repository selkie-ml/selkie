"""Prompt-conditioned Bayesian model averaging with immutable stream weights."""
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np


FREEZE_POLICY = "frozen_after_prompt_cond"
DEFAULT_UNPADDED_VOCAB_SIZE = 200058


def bayes_worst_case_regret_bits(prior_w0: float) -> float:
    """Bound regret against stream zero for prior prediction or joint evidence.

    Once the prompt changes the weights, the per-token bound uses the posterior
    mass of stream zero and can be larger than this prior-based bound.
    """
    if (isinstance(prior_w0, bool) or not isinstance(prior_w0, Real)
            or not 0 < prior_w0 <= 1 or not 0 < float(prior_w0) <= 1):
        raise ValueError("prior_w0 must be a finite real in (0, 1]")
    return -math.log2(prior_w0)


def _check_policy(policy):
    if type(policy) is not str or policy != FREEZE_POLICY:
        raise ValueError("freeze_policy must be frozen_after_prompt_cond to prevent "
                         "question-likelihood poisoning and online self-reinforcement")


def _validate_logit_temperature(value) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Real):
        raise ValueError("logit_temperature must be a finite positive real number")
    temp = float(value)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("logit_temperature must be a finite positive real number")
    tiny = float(np.finfo(np.float32).tiny)
    with np.errstate(over="ignore", under="ignore"):
        temp_f32 = float(np.float32(temp))
        inv_f32 = float(np.float32(1.0 / temp))
    if not (math.isfinite(temp_f32) and temp_f32 >= tiny
            and math.isfinite(inv_f32) and inv_f32 >= tiny):
        raise ValueError("logit_temperature must be representable as a normal float32 with normal inverse")
    return temp


def validate_single_point_temperature(head_temperature: float, bma_temperature: float, *,
                                      pre_scaled: bool = False) -> float:
    """Enforce single-point temperature scaling across head and mixture stages.

    Returns the effective temperature to apply in the mixture stage (1.0 when
    logits are already scaled by the head or pre_scaled=True).
    """
    if type(pre_scaled) is not bool:
        raise ValueError("pre_scaled must be a bool")
    head_t = _validate_logit_temperature(head_temperature)
    bma_t = _validate_logit_temperature(bma_temperature)
    if head_t != 1.0 and bma_t != 1.0:
        if not pre_scaled:
            raise ValueError(
                "conflicting non-1.0 logit_temperature on both source logits and "
                "FrozenBMAConfig; apply temperature at a single point or pass "
                "pre_scaled=True with matching temperatures"
            )
        if not math.isclose(head_t, bma_t, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(
                "pre_scaled=True requires matching source and FrozenBMAConfig logit_temperature"
            )
        return 1.0
    if pre_scaled:
        if head_t == 1.0 and bma_t != 1.0:
            raise ValueError(
                "pre_scaled=True contradicts unscaled source logits (temperature=1.0) "
                "with non-1.0 FrozenBMAConfig.logit_temperature"
            )
        return 1.0
    return bma_t


@dataclass(frozen=True, slots=True)
class FrozenBMAConfig:
    n_streams: int = 5
    prior_w0: float = 0.8
    unpadded_vocab_size: int = DEFAULT_UNPADDED_VOCAB_SIZE
    frozen_after_conditioning: bool = True
    freeze_policy: str = FREEZE_POLICY
    logit_temperature: float = 1.0

    def __post_init__(self):
        if type(self.n_streams) is not int or not 1 <= self.n_streams <= 32:
            raise ValueError("n_streams must be an integer in [1, 32]")
        bayes_worst_case_regret_bits(self.prior_w0)
        if self.n_streams == 1 and self.prior_w0 != 1:
            raise ValueError("a single stream requires prior_w0=1")
        if type(self.unpadded_vocab_size) is not int or self.unpadded_vocab_size < 1:
            raise ValueError("unpadded_vocab_size must be a positive integer")
        if self.frozen_after_conditioning is not True:
            raise ValueError("frozen_after_conditioning must be True to prevent "
                             "question-likelihood poisoning and online self-reinforcement")
        _check_policy(self.freeze_policy)
        object.__setattr__(self, "logit_temperature",
                           _validate_logit_temperature(self.logit_temperature))

    def log_prior(self) -> np.ndarray:
        result = np.full(self.n_streams, -np.inf, dtype=np.float64)
        result[0] = math.log(self.prior_w0)
        if self.prior_w0 < 1:
            result[1:] = math.log1p(-float(self.prior_w0)) - math.log(self.n_streams - 1)
        result.setflags(write=False)
        return result


def _vector(values, size, name):
    vector = np.asarray(values)
    if vector.shape != (size,) or vector.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real vector of length {size}")
    return vector.astype(np.float64, copy=False)


def _lse(x):
    peak = np.max(x, axis=-1)
    # A token can have zero representable mass in every active stream.
    shift = np.where(np.isneginf(peak), 0., peak)
    with np.errstate(divide="ignore", over="ignore"):
        return shift + np.log(np.exp(x - shift[..., None]).sum(axis=-1))


def _checked_log_weights(config, values, tolerance):
    logs = _vector(values, config.n_streams, "log_weights")
    if config.prior_w0 == 1:
        if not np.isfinite(logs[0]) or not np.isneginf(logs[1:]).all():
            raise ValueError("prior_w0=1 requires -inf for every secondary stream")
    elif not np.isfinite(logs).all():
        raise ValueError("log_weights must be finite")
    if abs(_lse(logs)) > tolerance:
        raise ValueError("log_weights must be normalized")
    return logs


@dataclass(frozen=True, slots=True)
class FrozenBMAState:
    config: FrozenBMAConfig
    log_weights: tuple[float, ...]
    weights: tuple[float, ...]
    n_cond_tokens: int
    freeze_policy: str
    worst_case_bayes_regret_bits: float

    def __post_init__(self):
        if not isinstance(self.config, FrozenBMAConfig):
            raise ValueError("expected a FrozenBMAConfig")
        for name in ("log_weights", "weights"):
            values = _vector(getattr(self, name), self.config.n_streams, name)
            object.__setattr__(self, name, tuple(map(float, values)))
        self.verify_frozen()

    def verify_frozen(self) -> bool:
        """Recheck the snapshot at the boundary where it is used for mixing."""
        if not isinstance(self.config, FrozenBMAConfig):
            raise ValueError("expected a FrozenBMAConfig")
        self.config.__post_init__()
        _check_policy(self.freeze_policy)
        if type(self.n_cond_tokens) is not int or self.n_cond_tokens < 0:
            raise ValueError("n_cond_tokens must be a nonnegative integer")
        if type(self.log_weights) is not tuple or type(self.weights) is not tuple:
            raise ValueError("weight snapshots must be tuples")
        logs = _checked_log_weights(self.config, self.log_weights, 1e-6)
        weights = _vector(self.weights, self.config.n_streams, "weights")
        if (not np.isfinite(weights).all() or np.any(weights < 0)
                or abs(weights.sum() - 1) > 1e-6
                or not np.allclose(weights, np.exp(logs), rtol=0., atol=1e-6)):
            raise ValueError("weights must be normalized and agree with log_weights")
        regret = self.worst_case_bayes_regret_bits
        if (not isinstance(regret, Real) or isinstance(regret, bool)
                or not math.isclose(regret, bayes_worst_case_regret_bits(self.config.prior_w0),
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError("inconsistent worst_case_bayes_regret_bits")
        return True


def _float_array(data, name):
    x = np.asarray(data)
    if x.dtype not in (np.float32, np.float64):
        raise ValueError(f"{name} must have dtype float32 or float64")
    return x


def compute_frozen_bma_state(config: FrozenBMAConfig, cond_log_probs: np.ndarray, *,
                             is_question_tokens: bool = False) -> FrozenBMAState:
    """Condition once on a stream-by-token matrix of prompt log likelihoods."""
    if is_question_tokens is not False:
        raise ValueError("question-likelihood conditioning is forbidden under frozen_after_prompt_cond")
    if not isinstance(config, FrozenBMAConfig):
        raise ValueError("expected a FrozenBMAConfig")
    values = _float_array(cond_log_probs, "cond_log_probs")
    if values.ndim != 2 or values.shape[0] != config.n_streams or not np.isfinite(values).all():
        raise ValueError("cond_log_probs must be a finite (n_streams, K) matrix")
    logs = config.log_prior().copy()
    if config.prior_w0 < 1:
        values_f64 = values.astype(np.float64, copy=False)
        centered = values_f64 - values_f64.max(axis=0, keepdims=True)
        likelihood = centered.sum(axis=1, dtype=np.float64)
        # Center per token and across streams so shared large offsets cannot cancel evidence.
        logs += likelihood - likelihood.max()
        logs -= _lse(logs)
    return FrozenBMAState(config, tuple(logs), tuple(np.exp(logs)), values.shape[1],
                          config.freeze_policy, bayes_worst_case_regret_bits(config.prior_w0))


def _live_logits(logits, size):
    values = np.asarray(logits)
    if values.dtype.kind not in "fiu":
        raise ValueError("logits must be real numbers")
    if values.ndim not in (1, 2) or type(size) is not int or not 1 <= size <= values.shape[-1]:
        raise ValueError("expected one or more rows with valid unpadded_vocab_size")
    live = values[..., :size].astype(np.float64, copy=False)
    if not np.isfinite(live).all():
        raise ValueError("nonfinite live logits")
    return live


def _scaled_live_logits(logits, size, temperature: float = 1.0, *, pre_scaled: bool = False):
    live = _live_logits(logits, size)
    if pre_scaled or temperature == 1.0:
        return live
    scaled = live / temperature
    if not np.isfinite(scaled).all():
        raise ValueError("nonfinite scaled live logits")
    return scaled


def compute_exact_row_lse(logits: np.ndarray, unpadded_vocab_size: int, *,
                          logit_temperature: float = 1.0, pre_scaled: bool = False) -> np.ndarray:
    """Reduce only live tokens in float64, preserving all leading dimensions."""
    if type(pre_scaled) is not bool:
        raise ValueError("pre_scaled must be a bool")
    temp = _validate_logit_temperature(logit_temperature)
    return np.asarray(_lse(_scaled_live_logits(logits, unpadded_vocab_size, temp,
                                               pre_scaled=pre_scaled)))


@dataclass(frozen=True, slots=True)
class FrozenBMAResult:
    argmax_token: int
    max_log_prob: float
    mix_lse: float
    entropy_nats: float
    live_lse_by_stream: tuple[float, ...]
    log_p_mix: np.ndarray
    top_k_tokens: tuple[int, ...] = ()
    top_k_log_probs: tuple[float, ...] = ()


def mix_frozen_bma_logits(config: FrozenBMAConfig, logits: np.ndarray,
                          state_or_log_weights, *, stream_lse=None,
                          top_k: int = 0, pre_scaled: bool = False,
                          source_logit_temperature: float | None = None) -> FrozenBMAResult:
    """Average stream probabilities in log space without updating the posterior."""
    if not isinstance(config, FrozenBMAConfig):
        raise ValueError("expected a FrozenBMAConfig")
    if type(pre_scaled) is not bool:
        raise ValueError("pre_scaled must be a bool")
    if source_logit_temperature is not None:
        eff_temp = validate_single_point_temperature(
            source_logit_temperature, config.logit_temperature, pre_scaled=pre_scaled)
    else:
        eff_temp = 1.0 if pre_scaled else config.logit_temperature
    size = config.unpadded_vocab_size
    if type(top_k) is not int or not 0 <= top_k <= size:
        raise ValueError("top_k must be an integer within the live vocabulary")
    values = np.asarray(logits)
    live = _scaled_live_logits(values, size, eff_temp)
    if live.shape != (config.n_streams, size):
        raise ValueError("logits must have shape (n_streams, V)")
    if isinstance(state_or_log_weights, FrozenBMAState):
        state_or_log_weights.verify_frozen()
        if (state_or_log_weights.config.n_streams != config.n_streams
                or state_or_log_weights.config.prior_w0 != config.prior_w0
                or state_or_log_weights.freeze_policy != config.freeze_policy
                or state_or_log_weights.config.logit_temperature != config.logit_temperature):
            raise ValueError("frozen state disagrees with config")
        logs = np.asarray(state_or_log_weights.log_weights)
    else:
        logs = _checked_log_weights(config, state_or_log_weights, 1e-5)
    active = np.isfinite(logs)
    if stream_lse is None:
        row_max = live.max(axis=-1)
        with np.errstate(over="ignore"):
            centered = live - row_max[:, None]
            centered_lse = _lse(centered)
            normalizers = row_max + centered_lse
            terms = centered[active] - centered_lse[active, None]
            terms += logs[active, None]
    else:
        if eff_temp != 1.0:
            raise ValueError(
                "cannot supply precomputed stream_lse when mix_frozen_bma_logits rescales "
                "logits (logit_temperature != 1.0 and pre_scaled=False); omit stream_lse "
                "or pass pre-scaled logits with pre_scaled=True"
            )
        normalizers = _vector(stream_lse, config.n_streams, "stream_lse")
        if not np.isfinite(normalizers).all():
            raise ValueError("stream_lse must be finite")
        with np.errstate(over="ignore"):
            terms = live[active] - normalizers[active, None]
            terms += logs[active, None]
    mixed = _lse(terms.T)
    probs = np.exp(mixed)
    positive = np.isfinite(probs) & (probs > 0)
    entropy = -np.sum(probs[positive] * mixed[positive])
    result = np.full(values.shape[1], -np.inf, dtype=np.float64)
    result[:size] = mixed
    result.setflags(write=False)
    winner = int(np.argmax(mixed))
    order = np.argsort(-mixed, kind="stable")[:top_k] if top_k else ()
    return FrozenBMAResult(
        winner, float(mixed[winner]), float(_lse(mixed)), float(entropy),
        tuple(map(float, normalizers)), result, tuple(map(int, order)),
        tuple(float(mixed[i]) for i in order),
    )
