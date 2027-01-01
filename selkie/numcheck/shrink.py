"""Bounded, deterministic reduction of a declarative replay."""
from dataclasses import asdict, dataclass, replace
import json
import math
import time

import numpy as np

from .bank import ALL_LANES
from .types import FailureKey, ReproRecipe, Tier


def _prime(n):
    return n >= 2 and all(n % i for i in range(2, math.isqrt(n) + 1))


def _preserves(n, old, boundary):
    if boundary == "prime":
        return _prime(n)
    if boundary == "odd":
        return n % 2 == 1
    if boundary.startswith("tile"):
        return n % 16 == old % 16
    return True


def _proposals(recipe, minimum, alignment):
    # Within each step try the cheapest possible witness before larger ones.
    lanes = recipe.lanes
    if len(lanes) > 1:
        yield replace(recipe, lanes=lanes[:1])
        yield replace(recipe, lanes=lanes[len(lanes)//2:])
        yield replace(recipe, lanes=lanes[:len(lanes)//2])
        for lane in reversed(lanes):
            yield replace(recipe, lanes=tuple(x for x in lanes if x != lane))

    stages = (("flags", "optional"), ("b", "batch"), ("l", "t", "n", "tail"),
              ("d", "k", "width", "experts"), ("p_len", "s_len", "split_k", "pos_offset", "window"),
              ("poison", "mask", "outliers", "density"))
    for stage, keys in enumerate(stages):
        for key, old in recipe.shape:
            if key.lower() not in keys:
                continue
            floor = minimum.get(key, 0 if stage == 0 or key in ("p_len", "s_len", "pos_offset") else 1)
            if stage == 1 and recipe.boundary_class == "batch":
                floor = max(floor, 2)
            group = alignment.get(key, 1)
            start = (floor + group - 1) // group * group
            for value in range(start, old, group):
                if stage == 2 and not _preserves(value, old, recipe.boundary_class):
                    continue
                if key == "pos_offset" and recipe.boundary_class == "odd" and value % 2 == 0:
                    continue
                shape = dict(recipe.shape)
                shape[key] = value
                yield replace(recipe, shape=tuple(shape.items()))


def with_command(recipe):
    # The inline recipe omits the command itself to avoid recursive expansion.
    body = json.dumps(asdict(replace(recipe, cli_command="")), allow_nan=False)
    return replace(recipe, cli_command="python3 -B -m selkie numcheck --repro - <<'JSON'\n"
                   + body + "\nJSON")


def shrink_recipe(recipe, reproduce, *, budget_trials, cap_s, clock=time.monotonic,
                  minimum=(), alignment=()):
    """reproduce must recompute and return a FailureKey, or None on a pass."""
    deadline = clock() + cap_s
    best = recipe
    seen = set()
    while len(seen) < budget_trials and clock() < deadline:
        for trial in _proposals(best, dict(minimum), dict(alignment)):
            if trial in seen:
                continue
            if len(seen) >= budget_trials or clock() >= deadline:
                return with_command(best)
            seen.add(trial)
            key = reproduce(trial)
            if clock() >= deadline:
                return with_command(best)
            if key == recipe.failure_key:
                best = trial
                break
        else:
            break
    return with_command(best)


def read_recipe(data, registry):
    """Decode only schema fields. No imports, file references or commands are resolved."""
    try:
        obj = json.loads(data)
        if not isinstance(obj, dict):
            raise ValueError("expected recipe object")
        obj["failure_key"] = FailureKey(**obj["failure_key"])
        obj["tier"] = Tier(obj["tier"])
        shape = obj["shape"]
        obj["shape"] = tuple(shape.items()) if isinstance(shape, dict) else tuple(
            (key, value) for key, value in shape)
        obj["lanes"] = tuple(obj["lanes"])
        obj["checks"] = tuple(obj.get("checks", ()))
        recipe = ReproRecipe(**obj)
        spec = registry.get_case(recipe.op_name)
        defaults = dict(spec.default_shape)
        meta = dict(spec.metadata)
        mins, align = dict(meta.get("minimum", ())), dict(meta.get("alignment", ()))
        key = recipe.failure_key
        if (type(recipe.version) is not int or recipe.version != 1
                or recipe.backend not in registry.list_backends()
                or not set(recipe.checks).issubset(spec.check_kinds)
                or type(recipe.seed) is not int or recipe.seed < 0
                or key.op_name != recipe.op_name or key.check_name != recipe.check_name
                or key.boundary_class != recipe.boundary_class
                or not all(isinstance(v, str) for v in asdict(key).values())
                or not isinstance(recipe.cli_command, str)
                or recipe.arch is not None and not isinstance(recipe.arch, str)
                or recipe.mutation is not None and not isinstance(recipe.mutation, str)
                or not recipe.lanes or len(set(recipe.lanes)) != len(recipe.lanes)
                or any(type(i) is not int or i not in ALL_LANES for i in recipe.lanes)
                or len(recipe.shape) != len(defaults) or dict(recipe.shape).keys() != defaults.keys()
                or any(type(v) is not int or not mins.get(k, min(1, defaults[k])) <= v <= defaults[k]
                       or v % align.get(k, 1) for k, v in recipe.shape)):
            raise ValueError("invalid recipe parameters")
        return recipe
    except (TypeError, KeyError, ValueError, RecursionError) as exc:
        raise ValueError(f"invalid repro: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ShrunkWitness:
    value: object
    failure_key: object
    minimal: str
    trials: int
    exhausted: bool


def _fp_cost(arrays):
    elements = nonzeros = ranks = weight = 0
    for x in arrays:
        elements += x.size
        nonzeros += np.count_nonzero(x)
        mask = (1 << (8*x.itemsize-1)) - 1
        for word in x.view(f"u{x.itemsize}").flat:
            ranks += int(word) & mask
            weight += int(word).bit_count()
    return elements, nonzeros, ranks, weight


def _fp_proposals(x):
    for axis, size in enumerate(x.shape):
        if size > 1:
            for i in range(size):
                yield np.delete(x, i, axis=axis)
    word = np.dtype(f"u{x.itemsize}")
    fraction = np.finfo(x.dtype).nmant
    for i, v in enumerate(x.flat):
        def values():
            yield 0.
            yield -0.
            if np.isfinite(v) and v != 0:
                mantissa, exponent = np.frexp(v)
                yield np.ldexp(mantissa, exponent // 2)
                yield np.ldexp(mantissa, exponent - 1)
                yield np.copysign(np.finfo(x.dtype).smallest_subnormal, v)
                yield np.copysign(1., v)
            raw = int(v.view(word))
            for bit in reversed(range(fraction)):
                if raw & (1 << bit):
                    yield word.type(raw ^ (1 << bit)).view(x.dtype)
            yield np.nextafter(v, x.dtype.type(0))
        with np.errstate(under="ignore", invalid="ignore", over="ignore"):
            for value in values():
                trial = x.copy()
                trial.flat[i] = value
                yield trial


def shrink_fp_witness(witness, failure_key, reproduce, *, budget_trials=256,
                      cap_s=5.0, clock=time.monotonic) -> ShrunkWitness:
    """Shrink a nonempty floating tensor or named tensors with a fixed key.

    Each replay receives a private snapshot. Only the all-positive-zero
    singleton for each mandatory input attains the global lower bound.
    """
    deadline = clock() + cap_s
    named = isinstance(witness, dict)
    best = [np.array(x, copy=True) for x in (witness.values() if named else (witness,))]
    if (not best or failure_key is None or any(not x.size or x.dtype.kind != "f"
            or not x.dtype.isnative or x.itemsize not in (2, 4, 8) for x in best)):
        raise ValueError("expected a failure key and nonempty native floating tensors")

    def snapshot(arrays):
        return dict(zip(witness, (x.copy() for x in arrays))) if named else arrays[0].copy()

    trials = 0
    seen = set()
    cost = _fp_cost(best)
    while True:
        if trials >= budget_trials or clock() >= deadline:
            return ShrunkWitness(snapshot(best), failure_key, "unshrunk", trials, True)
        if not trials:
            trials += 1
            if reproduce(snapshot(best)) != failure_key:
                raise ValueError("original witness did not reproduce the failure key")
            if clock() >= deadline:
                return ShrunkWitness(snapshot(best), failure_key, "unshrunk", trials, True)
        if cost == (len(best), 0, 0, 0):
            return ShrunkWitness(snapshot(best), failure_key, "global", trials, False)
        for i, x in enumerate(best):
            for proposal in _fp_proposals(x):
                if trials >= budget_trials or clock() >= deadline:
                    return ShrunkWitness(snapshot(best), failure_key, "unshrunk", trials, True)
                candidate = [*best[:i], proposal, *best[i+1:]]
                score = _fp_cost(candidate)
                if score >= cost:
                    continue
                key = tuple((a.shape, a.tobytes()) for a in candidate)
                if key in seen:
                    continue
                seen.add(key)
                trials += 1
                try:
                    observed = reproduce(snapshot(candidate))
                except (ValueError, IndexError, TypeError, ArithmeticError):
                    continue
                if observed == failure_key:
                    best, cost = candidate, score
                    break
            else:
                continue
            break
        else:
            return ShrunkWitness(snapshot(best), failure_key, "local", trials, False)
