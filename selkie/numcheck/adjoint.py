"""Directional derivative checks for continuous primals and explicit surrogates."""
from __future__ import annotations

from math import inf

import numpy as np

from selkie.numcheck.types import CheckRecord


def recommended_fd_step(dtype_name: str) -> float:
    steps = {"fp64": 2e-6, "fp32": 5e-3, "fp16": 2.**-4,
             "tf32": 2.**-4, "bf16": 2.**-2}
    key = dtype_name.lower().replace("bfloat", "bf").replace("float", "fp")
    if key not in steps:
        raise ValueError(f"unsupported finite difference dtype {dtype_name}")
    return steps[key]


def _continuous(x):
    value = np.asarray(x)
    if value.dtype.kind != "f":
        raise TypeError("finite differences require continuous floating point values")
    return value.astype(np.float64, copy=False)


def _inner(x, y):
    if x.shape != y.shape:
        raise ValueError(f"derivative shape mismatch {x.shape} vs {y.shape}")
    return float(x.ravel() @ y.ravel())


def _directions(x, v, u):
    x, v, u = map(_continuous, (x, v, u))
    if x.shape != v.shape or not np.any(v) or not np.any(u):
        raise ValueError("expected nonzero tangent and cotangent with compatible shapes")
    return x, v, u


def _threshold(atol, rtol, scale):
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    return float(atol + rtol * max(1., scale))


def check_surrogate_fd(surrogate, vjp, x, v, u, *, h=2e-6, cell=None,
                       atol=1e-8, rtol=1e-6) -> CheckRecord:
    """Compare a pullback to centered FP64 differences of the surrogate.

    The callback cell returns discrete labels only for membership tests.
    Neither labels nor the rounded primal are differentiated.
    """
    x, v, u = _directions(x, v, u)
    gradient = _continuous(vjp(x, u)).copy()
    return _fd_anchor(surrogate, x, v, u, gradient, h=h, cell=cell, atol=atol, rtol=rtol)


def _fd_anchor(surrogate, x, v, u, gradient, *, h, cell, atol, rtol, tangent=None):
    if not np.isfinite(h) or h <= 0:
        raise ValueError("expected positive finite step")
    center = None if cell is None else np.array(cell(x), copy=True)
    for quarters in range(11):
        points = [x + shift * v for shift in (h, -h, h / 2, -h / 2)]
        if cell is None or all(np.array_equal(cell(z), center) for z in points):
            break
        h *= .25
    else:
        return CheckRecord("surrogate_fd", inf, 0., False, inf, "fp64",
                           (("cell_preserved", False), ("quarterings", 10)))

    def central(plus, minus, span):
        if np.any((v != 0) & (plus == minus)):
            return np.full_like(u, inf)
        a = _continuous(surrogate(plus)).copy()
        b = _continuous(surrogate(minus))
        if a.shape != b.shape or a.shape != u.shape:
            raise ValueError("surrogate output and cotangent shapes must match")
        return (a - b) / span

    coarse = central(*points[:2], 2 * h)
    fine = central(*points[2:], h)
    details = (("h", h), ("quarterings", quarters), ("cell_preserved", True))
    if not np.isfinite(coarse).all() or not np.isfinite(fine).all():
        return CheckRecord("surrogate_fd", inf, 0., False, inf, "fp64", details)
    # Projection can annihilate a shared JVP/VJP error when u is orthogonal to it.
    convergence = float(np.linalg.norm(fine - coarse))
    jvp_error = 0. if tangent is None else float(np.linalg.norm(fine - tangent))
    scale = float(np.linalg.norm(fine if tangent is None else tangent))
    limit = _threshold(atol, rtol, scale)
    projected = _inner(fine, u)
    pullback = _inner(v, gradient)
    error = max(convergence, jvp_error, abs(projected - pullback))
    if not np.isfinite([convergence, jvp_error, scale, projected, pullback]).all():
        error = inf
    details += (("fd", projected), ("pullback", pullback), ("convergence_error", convergence))
    if tangent is not None:
        details += (("jvp_error", jvp_error),)
    return CheckRecord("surrogate_fd", error, limit, error <= limit and error < inf,
                       error, "fp64", details)


def check_anchored_adjoint(jvp, vjp, x, v, u, *, ref_vjp=None, surrogate=None,
                           atol=1e-9, rtol=1e-7, cell=None, candidate_primal=None) -> CheckRecord:
    """Check transposition and an independent anchor, catching shared scaling bugs.

    A constant offset is invisible to derivatives. For continuous functions,
    supply candidate_primal to also compare values against the independent surrogate.
    """
    if ref_vjp is None and surrogate is None:
        raise ValueError("an independent reference VJP or surrogate is required")
    if candidate_primal is not None and surrogate is None:
        raise ValueError("primal comparison requires a surrogate")
    x, v, u = _directions(x, v, u)
    tangent = _continuous(jvp(x, v)).copy()
    gradient = _continuous(vjp(x, u)).copy()
    mismatch = abs(_inner(tangent, u) - _inner(v, gradient))
    scale = max(1., np.linalg.norm(tangent))
    limit = _threshold(atol, rtol, scale)
    ok = mismatch <= limit and np.isfinite([mismatch, scale]).all()
    details = [("adjoint_error", mismatch), ("adjoint_scale", float(scale))]
    anchor = 0.
    if ref_vjp is not None:
        reference = _continuous(ref_vjp(x, u))
        if gradient.shape != reference.shape:
            raise ValueError("reference VJP shape mismatch")
        anchor = float(np.linalg.norm(gradient - reference))
        ref_limit = _threshold(atol, rtol, np.linalg.norm(reference))
        ok = ok and np.isfinite([anchor, ref_limit]).all() and anchor <= ref_limit
        details.extend((("vjp_error", anchor), ("vjp_threshold", ref_limit)))
    if surrogate is not None:
        fd = _fd_anchor(surrogate, x, v, u, gradient, tangent=tangent, h=2e-6,
                        cell=cell, atol=atol, rtol=rtol)
        ok = ok and fd.passed
        anchor = max(anchor, fd.max_error)
        details.extend(fd.details)
        if candidate_primal is not None:
            actual = _continuous(candidate_primal(x)).copy()
            expected = _continuous(surrogate(x))
            if actual.shape != expected.shape:
                raise ValueError("primal shape mismatch")
            error = float(np.linalg.norm(actual - expected))
            tolerance = _threshold(atol, rtol, np.linalg.norm(expected))
            ok = ok and np.isfinite(error) and error <= tolerance
            anchor = max(anchor, error)
            details.append(("primal_error", error))
    details.append(("anchor_error", anchor))
    return CheckRecord("anchored_adjoint", mismatch, limit, bool(ok),
                       max(mismatch, anchor), "fp64", tuple(details))
