"""Black-box perturbations for support, isolation, replay and recurrent state."""
from __future__ import annotations

import numpy as np

from selkie.numeric import EnvResolution, FPEnv, IEEE_F32, UNRESOLVED_ENV_STATUS, env_resolution_status
from selkie.numcheck.bank import make_two_pass_inputs
from selkie.numcheck.oracle import compare_tensors, condition_bound, storage_error
from selkie.numcheck.types import CheckRecord


def _exact(name, got, ref, *, counters=None, **controls):
    values = compare_tensors(got, ref, bit_exact=True)
    details = ()
    if counters is not None:
        before, after = counters
        dc, dr = after[0] - before[0], after[1] - before[1]
        controls.update(no_compile=dc == 0, no_recapture=dr == 0)
        details = (("delta_compiles", dc), ("delta_recaptures", dr))
    ok = values["passed"] and all(controls.values())
    return CheckRecord(name, float(not ok), 0., bool(ok), values["max_abs"],
                       "byte_exact", tuple(controls.items()) + details)


def _changed(a, b):
    return bool(np.isfinite(a).all() and np.isfinite(b).all() and not np.array_equal(a, b))


def _perturb(x, axis, index):
    altered = np.array(x, copy=True)
    rows = np.moveaxis(altered, axis, 0)
    rows[index] = np.where(rows[index] == 0, 1, 0)
    return altered


def check_causality(fn, x, t, *, axis=0) -> CheckRecord:
    """Require exact prefix support and a detectable response to a live change."""
    if not 0 <= t < np.shape(x)[axis] - 1:
        raise ValueError("causal probe needs a live position and its successor")

    def run(value):
        return np.moveaxis(np.array(fn(value), copy=True), axis, 0)

    ref = run(np.copy(x))
    future = run(_perturb(x, axis, t + 1))
    live = run(_perturb(x, axis, t))
    return _exact("causality", future[:t+1], ref[:t+1],
                  positive_control=_changed(live[t:], ref[t:]))


def check_backward_support(vjp, x, u, cut, *, axis=0) -> CheckRecord:
    """A prefix cotangent must give exactly zero gradient on future inputs."""
    if not 0 < cut < min(np.shape(x)[axis], np.shape(u)[axis]):
        raise ValueError("cut must leave a nonempty prefix and suffix")
    prefix = np.copy(u)
    np.moveaxis(prefix, axis, 0)[cut:] = 0
    grad = np.asarray(vjp(x, prefix))
    if grad.shape != np.shape(x):
        raise ValueError("gradient shape mismatch")
    suffix = np.moveaxis(grad, axis, 0)[cut:]
    error = float(np.max(abs(suffix), initial=0.)) if np.isfinite(grad).all() else np.inf
    return CheckRecord("backward_support", error, 0., error == 0. and bool(np.any(prefix)),
                       error, "zero")


def check_batch_independence(fn, x) -> CheckRecord:
    if len(x) < 2:
        raise ValueError("at least two batch items required")
    baseline = np.copy(fn(np.copy(x)))
    changed = fn(_perturb(x, 0, 0))
    return _exact("batch_independence", changed[1:], baseline[1:])


def _unresolved(name):
    return CheckRecord(name, np.inf, 0., False, tol_class=UNRESOLVED_ENV_STATUS,
                       details=(("status", "UNKNOWN"), ("reason", UNRESOLVED_ENV_STATUS)))


def check_split_k(fn, x, *, atol=None, rtol=0., env: FPEnv | None = None) -> CheckRecord:
    """Check scalar reductions against the independent sum at every split.

    For general contractions the caller can supply the two-schedule dot bound.
    """
    env = env or IEEE_F32
    if env_resolution_status(env) is EnvResolution.UNRESOLVED_ENV:
        return _unresolved("split_k")
    values = np.asarray(x, np.float64)
    k = values.shape[-1]
    original = np.copy(fn(x, split_k=1))
    reduction = atol is None and original.shape == values.shape[:-1]
    ref = values.sum(axis=-1) if reduction else original
    results = []
    for split in (1, 2, 4):
        got = original if split == 1 else fn(x, split_k=split)
        limit = atol
        if limit is None:
            operands = values if reduction else np.abs(ref[..., None])
            limit = condition_bound(operands, np.ones(operands.shape[-1]), bits=env.accumulator_bits,
                                    split_k=split if split > 1 else None,
                                    e_fence=storage_error(ref, env),
                                    eta_subnormal=(k + split)*env.subnormal_quantum)
        results.append(compare_tensors(got, ref, atol=limit, rtol=rtol))
    return CheckRecord("split_k", max(r["ratio"] for r in results), 1.,
                       all(r["passed"] for r in results), max(r["max_abs"] for r in results),
                       "condition_bound" if atol is None else "atol_rtol")


def execution_counts(fn):
    """Read cumulative compilation and capture counters where exposed."""
    return int(getattr(fn, "compile_count", 0)), int(getattr(fn, "graph_recaptures", 0))


def check_pad_poison(fn, inputs, inactive, *, live=None) -> CheckRecord:
    """Run the same operator before and after poisoning only inactive storage."""
    clean, poisoned = make_two_pass_inputs(inputs, inactive)
    ref = np.copy(fn(clean))
    counts = execution_counts(fn)
    got = np.copy(fn(poisoned))
    after = execution_counts(fn)
    if live is not None:
        mask = np.broadcast_to(live, ref.shape)
        if mask.dtype.kind != "b" or not mask.any():
            raise ValueError("expected a nonempty live mask")
        got, ref = got[mask], ref[mask]
    return _exact("pad_poison", got, ref, counters=(counts, after))


def wipe_succeeded(reset):
    """Accept in-place resets returning None. Any explicit failure is binding."""
    try:
        result = reset()
        return result is None or bool(result)
    except Exception:
        return False


def check_episode_wipe(fn, reset, dirty, clean) -> CheckRecord:
    """Compare a clean episode after reset to a fresh execution."""
    resets = [wipe_succeeded(reset)]
    try:
        fresh = np.copy(fn(clean))
        resets.append(wipe_succeeded(reset))
        fn(dirty)
        resets.append(wipe_succeeded(reset))
        recovered = np.copy(fn(clean))
    finally:
        resets.append(wipe_succeeded(reset))
    return _exact("episode_wipe", recovered, fresh, resets_ok=all(resets))


def check_replay(fn, a, b, c, d, *, recaptures=None, compiles=None) -> CheckRecord:
    """Mutate one input buffer, then rebind storage. Snapshot aliased outputs."""
    def counts():
        compiled, captured = execution_counts(fn)
        return (compiles() if compiles else compiled, recaptures() if recaptures else captured)

    start = counts()
    buf = np.copy(a)
    initial = np.copy(fn(buf))
    np.copyto(buf, b)
    changed = np.copy(fn(buf))
    np.copyto(buf, a)
    restored = np.copy(fn(buf))
    np.copyto(buf, c)
    control = np.copy(fn(buf))
    rebound = np.copy(fn(np.copy(d)))
    fresh = np.copy(fn(np.copy(a)))
    end = counts()
    return _exact("replay", restored, initial, counters=(start, end),
                  same_storage_changed=_changed(changed, initial),
                  control_changed=_changed(control, initial),
                  new_storage_changed=_changed(rebound, initial) and _changed(rebound, control),
                  fresh_recovered=compare_tensors(fresh, initial, bit_exact=True)["passed"])


def check_multistep_drift(step, ref_step, state, g, *, steps=4, atol=None,
                          rtol=0., env: FPEnv | None = None) -> CheckRecord:
    """Compare every prefix of the alternating update schedule, including cancellations."""
    if steps not in (2, 4, 16):
        raise ValueError("use 2, 4 or 16 steps")
    actual, ref = np.copy(state), np.array(state, np.float64, copy=True)
    env = env or IEEE_F32
    if env_resolution_status(env) is EnvResolution.UNRESOLVED_ENV:
        return _unresolved("multistep_drift")
    magnitudes = [abs(ref)]
    peak = error = 0.
    worst = 1
    first_failure = None
    for i in range(steps):
        direction = np.asarray(g) * (1., -1., 0., .125)[i % 4]
        actual = step(actual, direction.copy())
        ref = ref_step(ref, direction.astype(np.float64))
        limit = atol
        if limit is None:
            magnitudes.append(np.abs(ref))
            limit = condition_bound(np.stack(magnitudes, axis=-1), np.ones(len(magnitudes)),
                                    bits=env.accumulator_bits,
                                    e_fence=storage_error(ref, env),
                                    eta_subnormal=(i+1)*env.subnormal_quantum)
        result = compare_tensors(actual, ref, atol=limit, rtol=rtol)
        if not result["passed"] and first_failure is None:
            first_failure = i + 1
        error = max(error, result["max_abs"])
        if result["ratio"] > peak:
            peak, worst = result["ratio"], i + 1
    return CheckRecord("multistep_drift", peak, 1., peak <= 1., error,
                       "condition_bound" if atol is None else "atol_rtol",
                       (("steps", steps), ("worst_step", worst), ("first_failure", first_failure)))


def check_delta_stability(step, state, k, beta, *, steps=16, atol=1e-6) -> CheckRecord:
    """Probe the negative eigenvalue of I − βkkᵀ with zero value input.

    The component parallel to k changes sign on every step. Its magnitude
    contracts only while β‖k‖² is below two. Orthogonal components persist.
    """
    key = np.asarray(k, np.float64)
    if key.ndim != 1 or steps <= 0:
        raise ValueError("expected a key vector and positive step count")
    norm2 = float(key @ key)
    eigenvalue = 1. - beta * norm2
    if not eigenvalue < 0:
        raise ValueError("expected a key beyond the sign change")
    initial = np.array(state, np.float64, copy=True)
    parallel = (initial @ key)[..., None] * key / norm2
    if not np.any(parallel):
        raise ValueError("state must excite the parallel component")
    actual = np.copy(state)
    peak = 0.
    for i in range(1, steps + 1):
        actual = step(actual, k, beta)
        expected = initial + (eigenvalue ** i - 1.) * parallel
        peak = max(peak, compare_tensors(actual, expected)["max_abs"])
    ok = bool(-1. <= eigenvalue and peak <= atol)
    return CheckRecord("delta_stability", peak, atol, ok, peak, "spectral",
                       (("eigenvalue", float(eigenvalue)), ("steps", steps)))
