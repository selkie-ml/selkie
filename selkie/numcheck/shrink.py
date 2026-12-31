"""Bounded, deterministic reduction of a declarative replay."""
from dataclasses import asdict, replace
import json
import math
import time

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
