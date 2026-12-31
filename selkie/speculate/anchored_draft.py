"""NumPy references for anchored draft training, deployment and evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Protocol

import numpy as np

from selkie.contracts import StaticIsolationProof
from selkie.speculate.types import RoundCostModel, WipeReceipt, _legacy_alias


def _positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite(value: object, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer))
            or not bool(np.isfinite(value))):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _require_exact_zero(value: object, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (float, int, np.floating, np.integer))
            or not bool(np.isfinite(value))):
        raise ValueError(f"{name} must be a finite real number")
    if value != 0:
        raise ValueError(f"{name} must be zero")
    return 0.0


def _array(value: object, name: str, dtype=np.float32) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real")
    with np.errstate(over="raise", invalid="raise"):
        arr = arr.astype(dtype, copy=False)
    if not np.isfinite(arr).all():
        raise FloatingPointError(f"Nonfinite {name}")
    return arr


def _frozen(arr: np.ndarray) -> np.ndarray:
    """Detach from caller-owned storage and prohibit re-enabling writes."""
    return np.frombuffer(arr.tobytes(), dtype=arr.dtype).reshape(arr.shape)


@dataclass(frozen=True)
class AnchoredDraftConfig:
    d_model: int = 2304
    rank: int = 256
    unpadded_vocab_size: int = 200058
    softcap: float = 30.0
    temp_nucleus: float = 0.8
    temp_sharp: float = 0.25
    top_p: float = 0.95
    tv_weight: float = 0.65
    kl_nucleus_weight: float = 0.25
    kl_sharp_weight: float = 0.10
    anchor_kl_prose: float = 0.03
    anchor_kl_code: float = 0.08
    l2_anchor: float = 1e-3
    depth_weights: tuple[float, ...] = (1.0, 0.78, 0.56, 0.18, 0.13, 0.09, 0.06)

    def __post_init__(self) -> None:
        for name in ("d_model", "rank", "unpadded_vocab_size"):
            _positive_int(getattr(self, name), name)
            object.__setattr__(self, name, int(getattr(self, name)))
        for name in ("softcap", "temp_nucleus", "temp_sharp", "top_p"):
            value = _finite(getattr(self, name), name)
            if value <= 0 or (name == "top_p" and value > 1):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, value)
        for name in ("tv_weight", "kl_nucleus_weight", "kl_sharp_weight",
                     "anchor_kl_prose", "anchor_kl_code", "l2_anchor"):
            value = _finite(getattr(self, name), name)
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
            object.__setattr__(self, name, value)
        weights = tuple(_finite(w, "depth weight") for w in self.depth_weights)
        if not weights or min(weights) < 0 or max(weights) == 0:
            raise ValueError("Expected nonnegative depth weights with positive total mass")
        object.__setattr__(self, "depth_weights", weights)


def bf16_round(arr: np.ndarray) -> np.ndarray:
    """Round FP32 to nearest BF16, ties to even, storing the result in FP32."""
    x = np.asarray(arr, dtype=np.float32)
    bits = x.view(np.uint32)
    odd = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = (bits + np.uint32(0x7fff) + odd) & np.uint32(0xffff0000)
    return np.where(np.isnan(x), np.uint32(0x7fc00000), rounded).view(np.float32)


def softcap_logits(raw: np.ndarray, cap: float = 30.0) -> np.ndarray:
    """Apply the clipped tanh readout, marking any nonfinite input as NaN."""
    cap = _finite(cap, "cap")
    if cap <= 0:
        raise ValueError("cap must be positive")
    x = np.asarray(raw)
    if x.dtype.kind not in "iuf":
        raise ValueError("Expected real logits")
    out_dtype = np.float32 if x.dtype == np.float32 else np.float64
    if out_dtype == np.float32 and cap > float(np.finfo(np.float32).max):
        raise ValueError("cap exceeds float32 representable range")
    x64 = x.astype(np.float64, copy=False)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = np.where(np.isfinite(x64), np.clip(x64 / cap, -15.0, 15.0), np.nan)
        out = np.where(np.isfinite(x64), cap * np.tanh(scaled), np.nan)
    return out.astype(out_dtype, copy=False)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    centered = x - x.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def _check_distribution(p: np.ndarray) -> None:
    if np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Target probabilities must be nonnegative and sum to one")


def _teacher_loss_grad(
    logits: np.ndarray, ids: np.ndarray, p: np.ndarray, temperature: float,
    kl_weight: float, tv_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate the bin softmax, then distribute the tail gradient conditionally."""
    _check_distribution(p)
    # Center logits before dividing by temperature so translation invariance holds at tiny T.
    centered = logits - logits.max(axis=-1, keepdims=True)
    scores = centered / temperature
    bins = np.take_along_axis(scores, ids, axis=-1)
    has_tail = ids.shape[-1] < scores.shape[-1]
    if has_tail:
        # logsumexp over omitted tokens avoids cancellation in 1 - sum(q_selected).
        np.put_along_axis(scores, ids, -np.inf, axis=-1)
        peak = scores.max(axis=-1, keepdims=True)
        conditional = np.exp(scores - peak)
        total = conditional.sum(axis=-1, keepdims=True)
        conditional /= total
        bins = np.concatenate((bins, peak + np.log(total)), axis=-1)
    else:
        if np.any(p[..., -1] > 1e-6):
            raise ValueError("A full vocabulary leaves no tail")
        p = p[..., :-1]

    log_q = _log_softmax(bins)
    q = np.exp(log_q)
    diff = q - p
    tv = 0.5 * np.abs(diff).sum(axis=-1)
    kl = (p * (np.log(np.where(p > 0, p, 1.0)) - log_q)).sum(axis=-1)
    loss = tv_weight * tv + kl_weight * temperature**2 * kl
    sign = np.sign(diff)
    grad = 0.5 * tv_weight / temperature * q * (sign - (q * sign).sum(axis=-1, keepdims=True))
    grad += kl_weight * temperature * (q * p.sum(axis=-1, keepdims=True) - p)
    result = conditional * grad[..., -1:] if has_tail else np.empty_like(scores)
    np.put_along_axis(result, ids, grad[..., :ids.shape[-1]], axis=-1)
    return loss, result


def anchored_tv_kl_loss_grad(
    logits: np.ndarray, ids: np.ndarray, p_nuc: np.ndarray, p_tail: np.ndarray,
    p_sharp: np.ndarray, q0_logits: np.ndarray, domain_is_code: bool | np.ndarray,
    config: AnchoredDraftConfig = AnchoredDraftConfig(),
) -> tuple[float, np.ndarray]:
    """Return mean loss and its FP64 gradient for post-cap logits [..., depth, vocab].

    The teacher supplies the nucleus support and mass. The student keeps the
    whole vocabulary. Sharp probabilities on the same ids may include a final
    tail bin or leave its mass implicit. A dense sharp target is also accepted
    when unambiguous. K and K+1 always mean id order, even if either equals V.
    Only the two teacher KLs get temperature-squared scaling. The stock anchor
    is a full-vocabulary KL. Depth weights are normalized over the active prefix.
    A single [vocab] vector uses the first depth. L2 on parameters belongs
    outside this logit-only objective.
    """
    x = _array(logits, "logits", np.float64)
    stock = _array(q0_logits, "q0_logits", np.float64)
    if x.ndim < 1 or not x.size or stock.shape != x.shape:
        raise ValueError("Expected matching nonempty logits [..., depth, vocab]")
    if x.ndim == 1:
        value, grad = anchored_tv_kl_loss_grad(
            x[None], np.asarray(ids)[None], np.asarray(p_nuc)[None], np.asarray(p_tail)[None],
            np.asarray(p_sharp)[None], stock[None], domain_is_code, config,
        )
        return value, grad[0]
    depth, vocab = x.shape[-2:]
    active_vocab = config.unpadded_vocab_size
    if vocab < active_vocab:
        raise ValueError(
            f"Logits vocabulary width ({vocab}) is smaller than unpadded_vocab_size ({active_vocab})"
        )
    weights = np.asarray(config.depth_weights[:depth], dtype=np.float64)
    if weights.size != depth or weights.max() == 0:
        raise ValueError("Expected a depth weight for each row with positive total mass")
    weights /= weights.max()
    weights /= weights.sum() * math.prod(x.shape[:-2])

    ids = np.asarray(ids)
    if (ids.ndim != x.ndim or ids.shape[:-1] != x.shape[:-1] or ids.dtype.kind not in "iu"
            or not 0 < ids.shape[-1] <= active_vocab or np.any(ids < 0)
            or np.any(ids >= active_vocab)
            or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)):
        raise ValueError("Expected distinct in-range active integer token ids per row")
    nucleus = _array(p_nuc, "p_nuc", np.float64)
    tail = _array(p_tail, "p_tail", np.float64)
    sharp = _array(p_sharp, "p_sharp", np.float64)
    if tail.shape == x.shape[:-1]:
        tail = tail[..., None]
    if nucleus.shape != ids.shape or tail.shape != (*x.shape[:-1], 1):
        raise ValueError("Expected a nucleus probability per id and one tail mass per row")
    target = np.concatenate((nucleus, tail), axis=-1)
    x_active = x[..., :active_vocab]
    stock_active = stock[..., :active_vocab]
    sharp_ids = ids
    if sharp.shape == ids.shape:
        residual = np.maximum(0.0, 1.0 - sharp.sum(axis=-1, keepdims=True))
        sharp = np.concatenate((sharp, residual), axis=-1)
    elif sharp.shape == x_active.shape and sharp.shape != target.shape:
        sharp_ids = np.broadcast_to(np.arange(active_vocab), x_active.shape)
        sharp = np.concatenate((sharp, np.zeros_like(tail)), axis=-1)
    elif sharp.shape != target.shape:
        raise ValueError("Invalid sharp probability shape")

    code = np.asarray(domain_is_code)
    if code.dtype.kind not in "biuf" or not np.all((code == 0) | (code == 1)):
        raise ValueError("Expected boolean domain flags")
    if code.shape == x.shape[:-2]:
        code = code[..., None]
    code = np.broadcast_to(code, x.shape[:-1])
    anchor = np.where(code, config.anchor_kl_code, config.anchor_kl_prose)
    temp = config.temp_nucleus
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        loss, grad_active = _teacher_loss_grad(
            x_active, ids, target, temp, config.kl_nucleus_weight, config.tv_weight,
        )
        sharp_loss, sharp_grad = _teacher_loss_grad(
            x_active, sharp_ids, sharp, config.temp_sharp, config.kl_sharp_weight,
        )
        loss += sharp_loss
        grad_active += sharp_grad
        log_q0 = _log_softmax((stock_active - stock_active.max(axis=-1, keepdims=True)) / temp)
        log_q = _log_softmax((x_active - x_active.max(axis=-1, keepdims=True)) / temp)
        q0 = np.exp(log_q0)
        loss += anchor * (q0 * (log_q0 - log_q)).sum(axis=-1)
        grad_active += (anchor / temp)[..., None] * (np.exp(log_q) - q0)
        grad_active = grad_active * weights[:, None]
        if vocab == active_vocab:
            return float((weights * loss).sum()), grad_active
        full_grad = np.zeros_like(x, dtype=np.float64)
        full_grad[..., :active_vocab] = grad_active
        return float((weights * loss).sum()), full_grad


@dataclass(frozen=True)
class FoldedReadout:
    """An immutable row-scaled latent projection with precomputed vocabulary bias."""

    w_i8: np.ndarray
    scale_f32: np.ndarray
    bias_f32: np.ndarray
    d_model: int
    rank: int
    vocab_size: int
    softcap: float = 30.0

    def __post_init__(self) -> None:
        for name in ("d_model", "rank", "vocab_size"):
            _positive_int(getattr(self, name), name)
        if _finite(self.softcap, "softcap") <= 0:
            raise ValueError("softcap must be positive")
        for name, dtype, shape in (
            ("w_i8", np.int8, (self.vocab_size, self.rank)),
            ("scale_f32", np.float32, (self.vocab_size,)),
            ("bias_f32", np.float32, (self.vocab_size,)),
        ):
            arr = np.asarray(getattr(self, name))
            if arr.dtype != dtype or arr.shape != shape:
                raise ValueError(f"Invalid dtype or shape for {name}")
            object.__setattr__(self, name, _frozen(_array(arr, name, dtype)))
        if np.any(self.scale_f32 <= 0):
            raise ValueError("Expected positive row scales")

    def __deepcopy__(self, memo: dict) -> FoldedReadout:
        return FoldedReadout(
            self.w_i8, self.scale_f32, self.bias_f32,
            self.d_model, self.rank, self.vocab_size, self.softcap,
        )


def quantize_rows_i8_unrotated(mat_bf16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize each row symmetrically, returning codes and one FP32 scale per row."""
    mat = _array(mat_bf16, "mat_bf16")
    if mat.ndim != 2 or not mat.size:
        raise ValueError("Expected a nonempty matrix")
    peak = np.maximum(np.max(np.abs(mat), axis=1), np.float32(1e-8))
    # Widen at or above the FP32 multiplication boundary to prevent overflow.
    if float(peak.max()) >= float(np.finfo(np.float32).max) / 127.0:
        mat64 = mat.astype(np.float64)
        peak64 = np.maximum(np.max(np.abs(mat64), axis=1), 1e-8)
        codes = np.rint(np.clip(mat64 * (127.0 / peak64[:, None]), -127.0, 127.0))
        return codes.astype(np.int8), (peak64 / 127.0).astype(np.float32)
    codes = np.rint(np.clip(mat * np.float32(127.0) / peak[:, None], -127.0, 127.0))
    return codes.astype(np.int8), (peak / np.float32(127.0)).astype(np.float32)


def _float_array(value: object, name: str, dtype=np.float32) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind != "f":
        raise ValueError(f"{name} must be a decoded floating-point tensor (raw integer/BF16 bit storage is rejected)")
    with np.errstate(over="raise", invalid="raise"):
        arr = arr.astype(dtype, copy=False)
    if not np.isfinite(arr).all():
        raise FloatingPointError(f"Nonfinite {name}")
    return arr


def fold_hidden_out_i8(
    lm_head: np.ndarray, w_out: np.ndarray, b_out: np.ndarray, *, softcap: float = 30.0,
) -> FoldedReadout:
    """Fold the rounded hidden projection and bias into the frozen FP32 head."""
    head = _float_array(lm_head, "lm_head")
    w = bf16_round(_float_array(w_out, "w_out"))
    b = bf16_round(_float_array(b_out, "b_out"))
    if (head.ndim != 2 or w.ndim != 2 or not head.size or not w.size
            or w.shape[0] != head.shape[1] or b.shape != (head.shape[1],)):
        raise ValueError("Expected lm_head [V, d_model], w_out [d_model, rank], b_out [d_model]")
    with np.errstate(over="raise", invalid="raise"):
        codes, scales = quantize_rows_i8_unrotated(bf16_round(head @ w))
        bias = head @ b
    return FoldedReadout(codes, scales, bias, head.shape[1], w.shape[1], head.shape[0], softcap)


def eval_folded_logits(
    base_logits: np.ndarray, z: np.ndarray, folded: FoldedReadout,
) -> np.ndarray:
    """Evaluate the latent correction in the vocabulary readout before softcapping."""
    base = _float_array(base_logits, "base_logits")
    latent = _float_array(z, "z")
    if (base.shape[-1:] != (folded.vocab_size,) or latent.shape[-1:] != (folded.rank,)
            or base.shape[:-1] != latent.shape[:-1]):
        raise ValueError("Expected matching leading dims with base_logits [..., vocab] and z [..., rank]")
    with np.errstate(over="raise", invalid="raise"):
        correction = (latent @ folded.w_i8.astype(np.float32).T) * folded.scale_f32
        return softcap_logits((base + folded.bias_f32) + correction, folded.softcap)


def verify_zero_overhead_fold(
    lm_head: np.ndarray, w_out: np.ndarray, b_out: np.ndarray, h_hidden: np.ndarray,
    z_latents: np.ndarray, *, softcap: float = 30.0, max_abs_tol: float = 0.15,
    min_top1_agree: float = 1.0,
) -> dict[str, float | int | bool]:
    """Compare the deployed layout to the unfused rounded projection.

    Zero incremental cost denotes reuse of the existing latent readout with
    no new runtime operands or projections. It is an accounting assumption,
    independent of the wall time of this NumPy comparison.
    """
    if _finite(max_abs_tol, "max_abs_tol") < 0:
        raise ValueError("max_abs_tol must be nonnegative")
    min_top1 = _finite(min_top1_agree, "min_top1_agree")
    if not 0.0 <= min_top1 <= 1.0:
        raise ValueError("min_top1_agree must be in [0, 1]")
    head = _float_array(lm_head, "lm_head")
    folded = fold_hidden_out_i8(head, w_out, b_out, softcap=softcap)
    h = _float_array(h_hidden, "h_hidden")
    z = _float_array(z_latents, "z_latents")
    if (not h.size or not z.size or h.shape[-1:] != (folded.d_model,)
            or z.shape[-1:] != (folded.rank,) or h.shape[:-1] != z.shape[:-1]):
        raise ValueError("Expected matching nonempty hidden [..., d_model] and latent [..., rank] rows")
    with np.errstate(over="raise", invalid="raise"):
        got = eval_folded_logits(h @ head.T, z, folded)
        hidden = h + z @ bf16_round(w_out).T + bf16_round(b_out)
        expected = softcap_logits(hidden @ head.T, softcap)
        diff = np.abs(got - expected)
    # FoldedReadout checks each operand's exact dtype and dimensions at construction.
    nbytes = folded.w_i8.nbytes + folded.scale_f32.nbytes + folded.bias_f32.nbytes
    layout_ok = (got.shape == expected.shape and got.dtype == np.float32
                 and nbytes == folded.vocab_size * (folded.rank + 8))
    maximum = float(diff.max())
    top1 = float(np.mean(got.argmax(axis=-1) == expected.argmax(axis=-1)))
    numeric_passed = bool(layout_ok and maximum <= max_abs_tol)
    top1_passed = bool(top1 >= min_top1)
    return {
        "max_abs_diff": maximum,
        "mean_abs_diff": float(diff.mean(dtype=np.float64)),
        "top1_agree": top1,
        "folded_bytes": nbytes,
        "runtime_overhead_ms": 0.0,
        "numeric_passed": numeric_passed,
        "top1_passed": top1_passed,
        "passed": bool(numeric_passed and top1_passed),
    }


@dataclass(frozen=True)
class LoopVelocityConfig:
    d_model: int = 2304
    rank: int = 256
    align_rank: int = 64
    eps: float = 1e-6
    unpadded_vocab_size: int = 200058

    def __post_init__(self) -> None:
        for name in ("d_model", "rank", "align_rank", "unpadded_vocab_size"):
            value = getattr(self, name)
            _positive_int(value, name)
            object.__setattr__(self, name, int(value))
        if max(self.rank, self.align_rank) > self.d_model:
            raise ValueError("rank and align_rank must not exceed d_model")
        if _finite(self.eps, "eps") <= 0:
            raise ValueError("eps must be positive")
        object.__setattr__(self, "eps", float(self.eps))


@dataclass(frozen=True)
class LoopVelocityWeights:
    """Immutable residual pass maps and parent-conditioned projections."""

    v23: np.ndarray
    u23: np.ndarray
    v41: np.ndarray
    u41: np.ndarray
    v_t48: np.ndarray
    v_dv: np.ndarray
    v_parent: np.ndarray
    b_vel: np.ndarray
    u_vel: np.ndarray

    def __post_init__(self) -> None:
        for field in fields(self):
            name = field.name
            object.__setattr__(self, name, _frozen(_array(getattr(self, name), name)))
        if self.v23.ndim != 2 or self.b_vel.ndim != 1:
            raise ValueError("Expected v23[align_rank, d_model] and b_vel[rank]")
        a, d = self.v23.shape
        r = self.b_vel.size
        if min(a, d, r) == 0 or max(a, r) > d:
            raise ValueError("Invalid projection dimensions")
        for name, shape in (("u23", (d, a)), ("v41", (a, d)), ("u41", (d, a)),
                            ("v_t48", (r, d)), ("v_dv", (r, d)),
                            ("v_parent", (r, r)), ("u_vel", (r, r))):
            if getattr(self, name).shape != shape:
                raise ValueError(f"Expected {name} with shape {shape}")

    def __deepcopy__(self, memo: dict) -> LoopVelocityWeights:
        return LoopVelocityWeights(*(getattr(self, f.name) for f in fields(self)))

    @classmethod
    def init_zero_residual(cls, config: LoopVelocityConfig, *, seed: int = 0) -> LoopVelocityWeights:
        """Initialize identity maps with full-row-rank inputs to the residual MLP."""
        d, r, a = config.d_model, config.rank, config.align_rank
        rng = np.random.default_rng(seed)

        def projection(width: int) -> np.ndarray:
            q, _ = np.linalg.qr(rng.standard_normal((width, r)), mode="reduced")
            return q.T

        zero_map = np.zeros((a, d), dtype=np.float32)
        return cls(zero_map, zero_map.T, zero_map, zero_map.T,
                   projection(d), projection(d), projection(r),
                   np.zeros(r, dtype=np.float32), np.zeros((r, r), dtype=np.float32))


def _pass_norm(x: np.ndarray, eps: float, *, temps: list[np.ndarray] | None = None) -> np.ndarray:
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        sq = np.square(x, dtype=np.float64)
        if temps is not None and sq.flags.writeable:
            temps.append(sq)
        mean_sq = np.mean(sq, axis=-1, keepdims=True)
        if temps is not None and isinstance(mean_sq, np.ndarray) and mean_sq.flags.writeable:
            temps.append(mean_sq)
        scale = np.sqrt(mean_sq + eps)
        if temps is not None and isinstance(scale, np.ndarray) and scale.flags.writeable:
            temps.append(scale)
        ratio = x / scale
        if temps is not None and ratio.dtype != x.dtype and ratio.flags.writeable:
            temps.append(ratio)
        return ratio.astype(x.dtype, copy=False)


def fit_detached_pass_alignment(
    t23: np.ndarray, t41: np.ndarray, t48: np.ndarray, *,
    align_rank: int = 64, ridge: float = 1e-2, eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Fit frozen rank-limited ridge corrections on [training rows, width] taps.

    For normalized rows X and target Y, minimize ||X B - (Y - X)||² + ridge ||B||²
    with B = V.T @ U.T. Truncate in ridge-whitened coordinates, then undo the
    whitening. Thin decompositions also handle fewer training rows than columns.
    """
    _positive_int(align_rank, "align_rank")
    ridge, eps = _finite(ridge, "ridge"), _finite(eps, "eps")
    if ridge <= 0 or eps <= 0:
        raise ValueError("ridge and eps must be positive")
    taps = [_array(t, name) for t, name in ((t23, "t23"), (t41, "t41"), (t48, "t48"))]
    shape = taps[0].shape
    if len(shape) != 2 or not all(shape) or any(t.shape != shape for t in taps):
        raise ValueError("Expected three matching nonempty [training rows, width] matrices")
    if align_rank > shape[1]:
        raise ValueError("align_rank must not exceed tap width")
    target = _pass_norm(taps[2].astype(np.float64), eps)
    diagnostics: dict[str, float] = {}

    def fit(tap: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
        x = _pass_norm(tap.astype(np.float64), eps)
        residual = target - x
        p, s, qt = np.linalg.svd(x, full_matrices=False)
        scale = np.hypot(s, math.sqrt(ridge))
        whitened = (s / scale)[:, None] * (p.T @ residual)
        left, singular, right = np.linalg.svd(whitened, full_matrices=False)
        k = min(align_rank, len(singular))
        v = np.zeros((align_rank, x.shape[1]), dtype=np.float64)
        u = np.zeros_like(v.T)
        v[:k] = ((left[:, :k] * singular[:k]).T / scale) @ qt
        u[:, :k] = right[:k].T
        v, u = _frozen(_array(v, "alignment V")), _frozen(_array(u, "alignment U"))
        aligned = _pass_norm(x + (x @ v.T) @ u.T, eps)
        diagnostics[f"{name}_mse_before"] = float(np.mean(residual ** 2))
        diagnostics[f"{name}_mse_after"] = float(np.mean((target - aligned) ** 2))
        return v, u

    return *fit(taps[0], "t23"), *fit(taps[1], "t41"), diagnostics


def _scrub_owned_arrays(arrays: list[np.ndarray]) -> None:
    """Zero every owned temporary in place and verify bitwise OR == 0."""
    bits = 0
    for buf in arrays:
        raw = buf.view(np.uint8).reshape(-1)
        raw.fill(0)
        end = raw.size - raw.size % 8
        bits |= int(np.bitwise_or.reduce(raw[:end].view(np.uint64), initial=0))
        bits |= int(np.bitwise_or.reduce(raw[end:], initial=0))
    arrays.clear()
    if bits != 0:
        raise AssertionError("Temporary episode buffer failed raw zero verification")


class LoopVelocityDraftHead:
    """A single round of detached velocity features shared by all parent steps."""

    def __init__(self, config: LoopVelocityConfig, weights: LoopVelocityWeights):
        if (weights.v23.shape != (config.align_rank, config.d_model)
                or weights.v_t48.shape != (config.rank, config.d_model)):
            raise ValueError("Loop velocity weights disagree with config")
        if any(getattr(weights, f.name).flags.writeable for f in fields(weights)):
            raise ValueError("LoopVelocityWeights arrays must be read-only")
        self.config = config
        self.weights = weights
        self._root_ctx: np.ndarray | None = None
        self._t48_norm: np.ndarray | None = None
        self._dv_norm: np.ndarray | None = None
        self._last_delta_z: np.ndarray | None = None

    def _assert_weights_readonly(self) -> None:
        if any(getattr(self.weights, f.name).flags.writeable for f in fields(self.weights)):
            raise RuntimeError("LoopVelocityWeights mutated to writable")

    def prepare_round(self, t23: np.ndarray, t41: np.ndarray, t48: np.ndarray, *,
                      zero_velocity: bool = False) -> None:
        """Detach committed taps and precompute the parent-independent context."""
        self.wipe()
        c, w = self.config, self.weights
        temps: list[np.ndarray] = []
        caller_arrays: list[np.ndarray] = [
            src for src in (t23, t41, t48) if isinstance(src, np.ndarray)
        ]

        def track(arr: np.ndarray) -> np.ndarray:
            if arr.flags.writeable and not any(np.shares_memory(arr, src) for src in caller_arrays):
                temps.append(arr)
            return arr

        try:
            self._assert_weights_readonly()
            if not isinstance(zero_velocity, (bool, np.bool_)):
                raise ValueError("zero_velocity must be boolean")
            raw_inputs = []
            for src, name in zip((t23, t41, t48), ("t23", "t41", "t48"), strict=True):
                arr = np.asarray(src)
                if not isinstance(src, np.ndarray) and arr.flags.writeable:
                    temps.append(arr)
                raw_inputs.append((arr, name))
            # Validate shapes, dtypes, and finiteness BEFORE allocating owned copies.
            for arr, name in raw_inputs:
                if arr.dtype.kind not in "iuf":
                    raise ValueError(f"{name} must be real")
                if arr.shape != (c.d_model,):
                    raise ValueError(f"Expected three tap vectors of length {c.d_model}")
                if not np.isfinite(arr).all():
                    raise FloatingPointError(f"Nonfinite {name}")
            taps = [track(_array(arr, name)) for arr, name in raw_inputs]

            def aligned(tap: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
                x = track(_pass_norm(tap, c.eps, temps=temps))
                proj = track(v @ x)
                delta = track(u @ proj)
                summed = track(x + delta)
                return track(_pass_norm(summed, c.eps, temps=temps))

            with np.errstate(over="raise", invalid="raise", under="ignore"):
                self._t48_norm = _pass_norm(taps[2], c.eps, temps=temps)
                if zero_velocity:
                    self._dv_norm = np.zeros_like(self._t48_norm)
                else:
                    z23 = aligned(taps[0], w.v23, w.u23)
                    z41 = aligned(taps[1], w.v41, w.u41)
                    diff = track(z41 - z23)
                    self._dv_norm = _pass_norm(diff, c.eps, temps=temps)
                p_t48 = track(w.v_t48 @ self._t48_norm)
                p_dv = track(w.v_dv @ self._dv_norm)
                root_ctx = track(p_t48 + p_dv)
                self._root_ctx = root_ctx + w.b_vel
                if not np.isfinite(self._root_ctx).all():
                    raise FloatingPointError("Nonfinite root context")
                self._last_delta_z = np.zeros(c.rank, dtype=np.float32)
        except BaseException:
            self.wipe()
            raise
        finally:
            _scrub_owned_arrays(temps)

    def step_residual(self, e_parent: np.ndarray) -> np.ndarray:
        """Compute a new parent vector without exposing a scratch alias."""
        if self._root_ctx is None or self._last_delta_z is None:
            raise RuntimeError("Call prepare_round before step_residual")
        temps: list[np.ndarray] = []
        caller_parent = e_parent if isinstance(e_parent, np.ndarray) else None

        def track(arr: np.ndarray) -> np.ndarray:
            if arr.flags.writeable and (caller_parent is None or not np.shares_memory(arr, caller_parent)):
                temps.append(arr)
            return arr

        try:
            self._assert_weights_readonly()
            raw_parent = np.asarray(e_parent)
            if caller_parent is None and raw_parent.flags.writeable:
                temps.append(raw_parent)
            if raw_parent.dtype.kind not in "iuf":
                raise ValueError("e_parent must be real")
            if raw_parent.shape != (self.config.rank,):
                raise ValueError(f"Expected e_parent of length {self.config.rank}")
            if not np.isfinite(raw_parent).all():
                raise FloatingPointError("Nonfinite e_parent")
            dtype = np.float64 if raw_parent.dtype == np.float64 else np.float32
            parent = track(_array(raw_parent, "e_parent", dtype=dtype))
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                vp = track(self.weights.v_parent @ parent)
                h = track(self._root_ctx + vp)
                neg_h = track(-h)
                log_den = track(np.logaddexp(0.0, neg_h))
                sig = track(np.exp(-log_den))
                silu = track(h * sig)
                np.matmul(self.weights.u_vel, silu, out=self._last_delta_z)
                out = (parent + self._last_delta_z).astype(dtype, copy=False)
                if not np.isfinite(out).all():
                    track(out)
                    raise FloatingPointError("Nonfinite parent residual")
                return out
        except BaseException:
            self.wipe()
            raise
        finally:
            _scrub_owned_arrays(temps)

    def _buffers(self) -> tuple[tuple[str, np.ndarray], ...]:
        names = ("_root_ctx", "_t48_norm", "_dv_norm", "_last_delta_z")
        return tuple((name, buf) for name in names if (buf := getattr(self, name)) is not None)

    def verify_zero_u64(self) -> int:
        """OR the raw words and any trailing bytes, including floating sign bits."""
        bits = 0
        for _, buf in self._buffers():
            raw = buf.view(np.uint8).reshape(-1)
            end = raw.size - raw.size % 8
            bits |= int(np.bitwise_or.reduce(raw[:end].view(np.uint64), initial=0))
            bits |= int(np.bitwise_or.reduce(raw[end:], initial=0))
        return bits

    def wipe(self) -> WipeReceipt:
        manifest = []
        size = 0
        for name, buf in self._buffers():
            buf.view(np.uint8).fill(0)
            manifest.append((name, size, buf.nbytes))
            size += buf.nbytes
        if self.verify_zero_u64() != 0:
            raise AssertionError("Loop velocity scratch failed raw zero verification")
        self._root_ctx = self._t48_norm = self._dv_norm = self._last_delta_z = None
        # Erase scratch unconditionally before asserting weight immutability!
        self._assert_weights_readonly()
        proof = StaticIsolationProof(
            ephemeral_only=True, readonly_weights=True, complete_wipe_plan=True,
            zero_persistent_handles=True, passive_ops_only=True, causal_active_m_closed=True,
            wipe_manifest=tuple(manifest), episode_slot_bytes=size, round_temp_bytes=0)
        return WipeReceipt(wiped_bytes=size, all_zero=True, cross_episode_matches=0, proof=proof)

    def __enter__(self) -> LoopVelocityDraftHead:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.wipe()


def expected_accepted_from_survival(survival: Sequence[float], max_m: int) -> float:
    """Count one guaranteed token and the surviving draft prefixes that fit."""
    _positive_int(max_m, "max_m")
    values = tuple(_finite(s, "survival") for s in survival)
    if any(not 0 <= s <= 1 for s in values) or any(
            b > a + 1e-12 for a, b in zip(values, values[1:])):
        raise ValueError("Expected non-increasing survival probabilities in [0, 1]")
    return 1.0 + sum(values[:int(max_m) - 1])


@dataclass(frozen=True)
class B1SpeedupEstimate:
    width_m: int
    expected_accepted: float
    round_ms: float
    head_overhead_ms: float
    effective_tok_s: float
    m1_baseline_tok_s: float
    speedup_vs_m1: float
    target_kl_mbpb: float


def estimate_b1_throughput(
    expected_accepted: float, width_m: int, cost_model: RoundCostModel, *,
    head_overhead_ms: float = 0.0, target_kl_mbpb: float = 0.0,
) -> B1SpeedupEstimate:
    """Model speculative rounds relative to serial verification without a draft head."""
    _positive_int(width_m, "width_m")
    width_m = int(width_m)
    accepted = _finite(expected_accepted, "expected_accepted")
    overhead = _finite(head_overhead_ms, "head_overhead_ms")
    _require_exact_zero(target_kl_mbpb, "target_kl_mbpb")
    if not 1 <= accepted <= width_m or overhead < 0:
        raise ValueError("Invalid expected_accepted or head_overhead_ms")
    if width_m not in cost_model.verify_ms or 1 not in cost_model.verify_ms:
        raise ValueError("Missing verification cost for requested width or serial baseline")
    serial = _finite(cost_model.verify_ms[1], "serial verify_ms")
    verify = _finite(cost_model.verify_ms[width_m], "verify_ms")
    if width_m == 1:
        draft = overhead = 0.0
    else:
        if width_m not in cost_model.draft_ms:
            raise ValueError(f"Missing draft cost for speculative width {width_m}")
        draft = _finite(cost_model.draft_ms[width_m], "draft_ms")
    if serial <= 0 or verify <= 0 or draft < 0:
        raise ValueError("Invalid verification or draft cost")
    total = _finite(verify + draft + overhead, "round_ms")
    rate = _finite(1000.0 * accepted / total, "effective_tok_s")
    baseline = _finite(1000.0 / serial, "serial throughput")
    return B1SpeedupEstimate(width_m, accepted, total, overhead, rate, baseline,
                             _finite(rate / baseline, "relative speedup"), 0.0)


def choose_best_b1_width(
    survival_by_depth: Sequence[float], cost_model: RoundCostModel, *,
    candidate_widths: Sequence[int] = (1, 4, 8), head_overhead_ms: float = 0.0,
) -> B1SpeedupEstimate:
    """Choose the highest expected throughput, breaking ties toward smaller widths."""
    estimates = [
        estimate_b1_throughput(expected_accepted_from_survival(survival_by_depth, width),
                               width, cost_model, head_overhead_ms=head_overhead_ms)
        for width in candidate_widths
    ]
    if not estimates:
        raise ValueError("Expected at least one candidate width")
    return max(estimates, key=lambda estimate: (estimate.effective_tok_s, -estimate.width_m))


class TargetConfig(Protocol):
    """Structural subset of the target configuration needed for draft validation."""

    @property
    def d_model(self) -> int: ...

    @property
    def effective_vocab_size(self) -> int: ...

    @property
    def final_logit_softcap(self) -> float: ...


def required_manifest_tensor_shapes(
    arm: str, d_model: int, rank: int, align_rank: int = 64,
) -> dict[str, tuple[int, ...]]:
    """Canonical tensor names and exact shapes required for each supported draft arm."""
    shapes: dict[str, tuple[int, ...]] = {
        "markov_head.hidden_out.weight": (d_model, rank),
        "markov_head.hidden_out.bias": (d_model,),
    }
    if arm == "anchored_592k":
        return shapes
    if arm == "velocity_shortlist_head":
        shapes.update({
            "velocity.v23": (align_rank, d_model),
            "velocity.u23": (d_model, align_rank),
            "velocity.v41": (align_rank, d_model),
            "velocity.u41": (d_model, align_rank),
            "velocity.v_t48": (rank, d_model),
            "velocity.v_dv": (rank, d_model),
            "velocity.v_parent": (rank, rank),
            "velocity.b_vel": (rank,),
            "velocity.u_vel": (rank, rank),
        })
        return shapes
    raise ValueError(f"Unsupported draft arm: {arm}")


@dataclass(frozen=True)
class AnchoredDraftManifest:
    """Draft provenance with detached, name-sorted digest pairs."""

    arm: str
    schema_version: str = "selkie.anchored_draft.v1"
    d_model: int = 2304
    rank: int = 256
    align_rank: int = 64
    unpadded_vocab_size: int = 200058
    final_logit_softcap: float = 30.0
    fold_mode: str = "i8_unrotated"
    head_mode: str = "q4_g64"
    target_kl_mbpb: float = 0.0
    overlap_13gram_count: int = 0
    tensor_sha256: Mapping[str, str] | tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        hashes = self.tensor_sha256
        pairs = tuple(hashes.items()) if isinstance(hashes, Mapping) else hashes
        if not isinstance(pairs, tuple) or any(
                not isinstance(pair, tuple) or len(pair) != 2
                or not all(isinstance(part, str) for part in pair) for pair in pairs):
            raise ValueError("Expected tensor_sha256 name and digest pairs")
        object.__setattr__(self, "tensor_sha256", tuple(sorted(pairs)))

    def __getattr__(self, name):
        if name.startswith("validate_against_") and name.removeprefix("validate_against_").isalpha():
            _legacy_alias(name, "validate_against_target")
            return self.validate_against_target
        raise AttributeError(name)

    def validate_against_target(self, config: TargetConfig | None = None) -> None:
        """Reject incompatible geometry, unsupported formats and incomplete provenance."""
        if self.schema_version != "selkie.anchored_draft.v1":
            raise ValueError("Unsupported manifest schema_version")
        if self.arm not in ("anchored_592k", "velocity_shortlist_head"):
            raise ValueError("Unsupported draft arm")
        if self.fold_mode != "i8_unrotated" or self.head_mode != "q4_g64":
            raise ValueError("Unsupported fold_mode or head_mode")
        for name in ("d_model", "rank", "align_rank", "unpadded_vocab_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid {name}")
        if (self.d_model != (self.d_model if config is None else config.d_model)
                or self.rank > self.d_model or self.align_rank > self.d_model):
            raise ValueError("Incompatible d_model, rank, or align_rank")
        if config is not None and self.unpadded_vocab_size != config.effective_vocab_size:
            raise ValueError("Incompatible unpadded_vocab_size or effective_vocab_size")
        cap = _finite(self.final_logit_softcap, "final_logit_softcap")
        if cap <= 0 or cap != (cap if config is None else config.final_logit_softcap):
            raise ValueError("Incompatible final_logit_softcap")
        _require_exact_zero(self.target_kl_mbpb, "target_kl_mbpb")
        if type(self.overlap_13gram_count) is not int or self.overlap_13gram_count != 0:
            raise ValueError("overlap_13gram_count must be zero")
        if not self.tensor_sha256 or len(dict(self.tensor_sha256)) != len(self.tensor_sha256):
            raise ValueError("Expected nonempty tensor_sha256 with unique names")
        expected_names = set(required_manifest_tensor_shapes(
            self.arm, self.d_model, self.rank, self.align_rank,
        ))
        if set(dict(self.tensor_sha256)) != expected_names:
            raise ValueError("Manifest tensor_sha256 names do not match required tensors for arm")
        for name, digest in self.tensor_sha256:
            if not name.strip() or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError("Invalid tensor name or SHA-256 digest")


def tensor_digest_sha256(arr: np.ndarray) -> str:
    """Bind a finite numeric tensor's shape and dtype to its logical C-order bytes."""
    tensor = np.asarray(arr)
    _array(tensor, "tensor", dtype=tensor.dtype)
    header = json.dumps([tensor.shape, tensor.dtype.str], separators=(",", ":"))
    digest = hashlib.sha256(header.encode("ascii"))
    digest.update(np.ascontiguousarray(tensor).view(np.uint8))
    return digest.hexdigest()


def save_anchored_draft_manifest(manifest: AnchoredDraftManifest, path: str | Path) -> None:
    """Atomically replace the manifest with validated metadata only."""
    manifest.validate_against_target()
    payload = asdict(manifest)
    payload["tensor_sha256"] = dict(manifest.tensor_sha256)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, delete=False,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, sort_keys=True, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_anchored_draft_manifest(
    path: str | Path, *, target_config: TargetConfig | None = None,
    expected_tensors: Mapping[str, np.ndarray] | None = None,
    **legacy,
) -> AnchoredDraftManifest:
    """Validate an exact JSON schema and optionally bind all named tensor contents."""
    if legacy:
        key = next(iter(legacy))
        if (target_config is not None or len(legacy) != 1 or not key.endswith("_config")
                or not key.removesuffix("_config").isalpha()):
            raise TypeError("Expected a single target_config keyword")
        target_config, = legacy.values()
        family = key.removesuffix("_config")
        if target_config is not None and type(target_config).__name__.lower() != family + "config":
            raise TypeError("Use target_config for a structural target configuration")
        _legacy_alias(key, "target_config")

    def unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate manifest key")
        return result

    def parse_float(token: str) -> float:
        value = float(token)
        if value == 0.0 and re.search("[1-9]", token.lower().partition("e")[0]):
            raise ValueError("Manifest number underflowed to zero")
        return value

    payload = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys,
                         parse_float=parse_float)
    required = {field.name for field in fields(AnchoredDraftManifest)}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("Unknown or missing manifest fields")
    if not isinstance(payload["tensor_sha256"], dict):
        raise ValueError("Expected a tensor_sha256 JSON object")
    manifest = AnchoredDraftManifest(**payload)
    manifest.validate_against_target(target_config)
    if expected_tensors is not None:
        hashes = dict(manifest.tensor_sha256)
        required_shapes = required_manifest_tensor_shapes(
            manifest.arm, manifest.d_model, manifest.rank, manifest.align_rank,
        )
        if not isinstance(expected_tensors, Mapping) or set(expected_tensors) != set(hashes):
            raise ValueError("Manifest tensor names disagree with expected tensors")
        for name, value in expected_tensors.items():
            tensor = np.asarray(value)
            if tensor.shape != required_shapes[name]:
                raise ValueError(
                    f"Tensor shape mismatch for {name}: got {tensor.shape}, expected {required_shapes[name]}"
                )
            if tensor.dtype not in (np.float32, np.float16):
                raise ValueError(
                    f"Unsupported tensor dtype for {name}: {tensor.dtype} (require decoded float32/float16)"
                )
            if tensor_digest_sha256(tensor) != hashes[name].lower():
                raise ValueError(f"Tensor digest mismatch for {name}")
    return manifest
