"""Rotary embedding contracts shared by decoder builders and offline lowering."""
from dataclasses import dataclass, replace
from hashlib import sha256
import json
import math
from typing import Literal

import numpy as np


def _positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


@dataclass(frozen=True, slots=True)
class RoPESpec:
    layout: Literal["neox", "interleaved"]
    head_dim: int
    rotary_dim: int
    theta: float = 10000.
    schedule_kind: Literal["base", "linear", "llama3", "yarn", "mrope"] = "base"
    schedule_params: tuple[float, ...] = ()
    mrope_sections: tuple[int, ...] = ()
    trig_mode: Literal["inline_f32", "step_f32_table"] = "inline_f32"
    truncate: bool = True
    frequency_version: int = 1
    attention_factor: float | None = None

    def __post_init__(self):
        if self.layout not in ("neox", "interleaved"):
            raise ValueError("explicit RoPE layout required")
        if type(self.head_dim) is not int or self.head_dim <= 0 or self.head_dim % 2:
            raise ValueError("invalid head_dim")
        if (type(self.rotary_dim) is not int or self.rotary_dim % 2
                or not 2 <= self.rotary_dim <= self.head_dim):
            raise ValueError("invalid rotary_dim")
        if not _positive(self.theta):
            raise ValueError("invalid theta")
        if self.attention_factor is not None and not _positive(self.attention_factor):
            raise ValueError("invalid attention_factor")
        if self.trig_mode not in ("inline_f32", "step_f32_table"):
            raise ValueError("invalid trig_mode")
        if (type(self.truncate) is not bool or type(self.frequency_version) is not int
                or self.frequency_version < 1):
            raise ValueError("invalid frequency policy")
        p = self.schedule_params
        lengths = dict(base=(0,), linear=(1,), llama3=(4,), yarn=(2, 4), mrope=(0,))
        if (not isinstance(p, tuple) or not isinstance(self.schedule_kind, str)
                or len(p) not in lengths.get(self.schedule_kind, ()) or not all(map(_positive, p))):
            raise ValueError("invalid schedule_kind or schedule_params")
        if self.schedule_kind == "llama3" and p[2] <= p[1]:
            raise ValueError("invalid llama3 frequency bounds")
        if self.schedule_kind == "yarn":
            _yarn_bounds(self)
        sections = self.mrope_sections
        if (not isinstance(sections, tuple) or any(type(n) is not int or n <= 0 for n in sections)
                or sum(sections) != (self.rotary_dim // 2 if self.schedule_kind == "mrope" else 0)):
            raise ValueError("invalid mrope_sections")
        object.__setattr__(self, "schedule_params", tuple(map(float, p)))
        object.__setattr__(self, "theta", float(self.theta))
        if self.attention_factor is not None:
            object.__setattr__(self, "attention_factor", float(self.attention_factor))

    def digest(self) -> str:
        fields = (self.layout, self.head_dim, self.rotary_dim, self.theta.hex(), self.schedule_kind,
                  tuple(x.hex() for x in self.schedule_params), self.mrope_sections, self.trig_mode,
                  self.truncate, self.frequency_version,
                  None if self.attention_factor is None else self.attention_factor.hex())
        h = sha256(json.dumps(fields, separators=(",", ":")).encode())
        h.update(compute_inv_freq_f32(self).astype("<f4", copy=False).tobytes())
        return h.hexdigest()


def _yarn_bounds(spec):
    _, context, *betas = spec.schedule_params
    fast, slow = betas or (32., 1.)
    if fast < slow or spec.theta == 1:
        raise ValueError("invalid yarn betas or theta")

    def correction(beta):
        return spec.rotary_dim * math.log(context / (2 * math.pi * beta)) / (2 * math.log(spec.theta))

    lo, hi = correction(fast), correction(slow)
    if spec.truncate:
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(0, lo), min(spec.rotary_dim - 1, hi)
    if hi < lo:
        raise ValueError("reversed yarn ramp")
    return lo, hi if hi != lo else hi + .001


def compute_inv_freq_f32(spec: RoPESpec) -> np.ndarray:
    i = np.arange(spec.rotary_dim // 2, dtype=np.float64)
    w = spec.theta ** (-2 * i / spec.rotary_dim)
    p = spec.schedule_params
    if spec.schedule_kind == "linear":
        w /= p[0]
    elif spec.schedule_kind == "llama3":
        factor, low, high, context = p
        u = np.clip((context * w / (2 * math.pi) - low) / (high - low), 0., 1.)
        w *= u + (1 - u) / factor
    elif spec.schedule_kind == "yarn":
        lo, hi = _yarn_bounds(spec)
        t = np.clip((i - lo) / (hi - lo), 0., 1.)
        w *= 1 - t + t / p[0]
    return np.ascontiguousarray(w, dtype=np.float32)


def compute_rope_mscale_f32(spec: RoPESpec) -> float:
    scale = spec.attention_factor
    if scale is None:
        scale = 1.
        if spec.schedule_kind == "yarn" and spec.schedule_params[0] > 1.:
            scale += .1 * math.log(spec.schedule_params[0])
    return float(np.float32(scale))


def apply_rope_reference(x, pos, spec: RoPESpec, *, q_scale=1., phase_precision="f32"):
    """Rotate flattened heads. A section-major mRoPE position selects one row per section."""
    x = np.asarray(x)
    if not x.ndim or not x.shape[-1] or x.shape[-1] % spec.head_dim:
        raise ValueError("expected whole heads")
    if phase_precision not in ("f32", "f64"):
        raise ValueError("invalid phase_precision")
    precision = np.float32 if phase_precision == "f32" else np.float64
    pos = np.asarray(pos, dtype=precision)
    leading = x.shape[:-1]

    def rows(p):
        try:
            return np.broadcast_to(p, leading)[..., None]
        except ValueError:
            # Also accept a prefix of the leading axes before explicit heads.
            if p.ndim >= len(leading) or p.shape != leading[:p.ndim]:
                raise
            return p.reshape(p.shape + (1,) * (len(leading) - p.ndim + 1))

    if spec.mrope_sections and pos.ndim:
        if pos.shape[0] != len(spec.mrope_sections):
            raise ValueError("expected one position per mRoPE section")
        positions = np.repeat(np.concatenate([rows(p) for p in pos], axis=-1),
                              spec.mrope_sections, axis=-1)
    else:
        positions = rows(pos)
    phase = positions[..., None, :] * compute_inv_freq_f32(spec)
    scale = np.float32(compute_rope_mscale_f32(spec))
    c, s = scale * np.cos(phase).astype(np.float32), scale * np.sin(phase).astype(np.float32)
    r = spec.rotary_dim
    first, second = ((slice(r // 2), slice(r // 2, r)) if spec.layout == "neox"
                     else (slice(0, r, 2), slice(1, r, 2)))
    heads = x.reshape(*leading, x.shape[-1] // spec.head_dim, spec.head_dim)
    a, b = (heads[..., part].astype(np.float32) for part in (first, second))
    out = heads.copy() if q_scale == 1 and x.dtype.kind == "f" else heads.astype(np.float32)
    out[..., first], out[..., second] = a * c - b * s, a * s + b * c
    if q_scale != 1:
        out *= np.float32(q_scale)
    return out.reshape(x.shape)


def rope_layout_divergence(spec, *, pos=7):
    x = np.arange(1, spec.head_dim + 1, dtype=np.float32)
    a, b = (apply_rope_reference(x, pos, replace(spec, layout=k)) for k in ("neox", "interleaved"))
    return float(np.max(np.abs(a - b)))


def rope_canary_check(spec, candidate_fn=None, *, pos=7, max_abs_tol=1e-3, reject_threshold=10.):
    if candidate_fn is None:
        return rope_layout_divergence(spec, pos=pos)
    x = np.arange(1, spec.head_dim + 1, dtype=np.float32)
    ref = apply_rope_reference(x, pos, spec)
    got = np.asarray(candidate_fn(x, pos), dtype=np.float32)
    err = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else math.inf
    if not math.isfinite(err) or err > max_abs_tol:
        raise ValueError(f"RoPE canary failed for layout={spec.layout}: max_abs_err={err:.4f} "
                         f"(tol={max_abs_tol}, reject_threshold={reject_threshold})")
    return err


def rope_spec_from_scaling(scaling, *, head_dim, rotary_dim, theta, layout, **kwargs):
    if isinstance(scaling, tuple):
        kind, params = "llama3", scaling
    elif _positive(scaling) and scaling == 1:
        kind, params = "base", ()
    else:
        kind, params = "linear", (scaling,)
    return RoPESpec(layout, head_dim, rotary_dim, theta, kind, params, **kwargs)


def rope_spec_from_op(op_or_attrs, *, layout=None, default_layout=None):
    p = dict(getattr(op_or_attrs, "attrs", op_or_attrs))
    if p.get("mode", "rope") != "rope":
        raise ValueError("expected rotary positional encoding")
    explicit = [v for v in (layout, p.get("rope_layout"), p.get("rope_pairing")) if v is not None]
    if "rope_traditional" in p:
        if type(p["rope_traditional"]) is not bool:
            raise ValueError("rope_traditional must be boolean")
        explicit.append("interleaved" if p["rope_traditional"] else "neox")
    if len(set(explicit)) > 1:
        raise ValueError("conflicting rotary layouts")
    hd = p.get("head_dim")
    options = {k: p[k] for k in ("trig_mode", "attention_factor", "frequency_version", "truncate",
                                 "mrope_sections") if k in p}
    spec = rope_spec_from_scaling(p.get("scaling", 1.), head_dim=hd,
                                 rotary_dim=p.get("rotary_dim", hd), theta=p.get("theta", 10000.),
                                 layout=explicit[0] if explicit else default_layout, **options)
    for key in ("schedule_kind", "rope_type"):
        if key in p and p[key] != spec.schedule_kind:
            raise ValueError(f"inconsistent RoPE {key}={p[key]!r}")
    if "schedule_params" in p and p["schedule_params"] != spec.schedule_params:
        raise ValueError("inconsistent RoPE schedule_params")
    return spec
