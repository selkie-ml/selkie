"""Exact proof replay and bounded refinement of floating-point comparisons.

Opaque callbacks consume a binary64 vector. A box is a sequence of inclusive
(lower, upper) pairs. Only a checked transfer or exhaustive coverage can
discharge a cell. An unsuccessful witness search never discharges a cell.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from importlib import import_module
from math import isfinite
import time
from typing import Literal

import numpy as np

from selkie.algebraic_proof import digest_payload
from selkie.numeric import (
    EnvResolution, FPEnv, IEEE_F32, Stage, UNRESOLVED_ENV_STATUS, _dyadic, _round_dyadic_rne,
    _units, env_resolution_status, exact_fraction, precision_env_key, propagate,
)

from .bank import _box, synthesize_witnesses
from .shrink import shrink_fp_witness
from .types import FailureKey


class CheckStatus(str, Enum):
    PROVED = "PROVED"
    REFUTED = "REFUTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class SafetyMask:
    no_overflow: bool = False
    no_unmodeled_ftz: bool = False
    signed_zero_policy: bool = False
    nan_payload_policy: bool = False
    zero_mul_nan_guarded: bool = False
    no_indeterminate_arith: bool = False
    no_clamp_saturation: bool = False
    single_rounding_fidelity: bool = False
    padding_identity_exact: bool = False


@dataclass(frozen=True, slots=True)
class Op:
    tag: str
    args: tuple[int, ...]
    attrs: bytes
    typ: bytes
    effect: bytes


@dataclass(frozen=True, slots=True)
class Goal:
    dag: tuple[Op, ...]
    src: tuple[int, ...]
    dst: tuple[int, ...]
    contract: bytes
    env: bytes
    facts: bytes


@dataclass(frozen=True, slots=True)
class Step:
    rule: str
    lhs: int
    rhs: int
    deps: tuple[int, ...]
    witness: bytes


Proof = tuple[Step, ...]


@dataclass(frozen=True, slots=True)
class Cert:
    src: bytes
    dst: bytes
    contract: bytes
    mode: str
    eps: Fraction
    cost: Fraction
    proof: Proof


@dataclass(frozen=True, slots=True)
class Bound:
    mode: Literal["BIT", "BOUND"]
    rel: Fraction
    kl_mbpb: Fraction
    ulp: int


@dataclass(frozen=True, slots=True)
class Result:
    status: CheckStatus
    receipt: bytes


def _api():
    name = "selkie.w53_api"
    try:
        return import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None


# Imported lazily by the runner only for proof-bearing cases. Never mask an
# import failure inside an installed API. Permit a separately supplied kernel.
_api_module = _api()
for _name in ("CheckStatus", "Cert", "SafetyMask", "Op", "Goal", "Step", "Bound", "Result", "Proof"):
    globals()[_name] = getattr(_api_module, _name, globals()[_name])


@dataclass(frozen=True, slots=True)
class Verification:
    status: CheckStatus
    reason: str = ""
    receipt: bytes = b""
    scope: tuple = ()
    numerical_calls: int = 0
    seed: int = 0
    witness: np.ndarray | None = None
    failure_key: FailureKey | None = None
    minimal: str | None = None
    cells: int = 0


def _replay(goal, proof, kernel):
    try:
        from selkie.epsilon import valid_bound
        from selkie.proof_kernel import ProofKernel
        from selkie.w53_api import ALL_SAFETY_MASK
    except ImportError:
        return None
    if kernel is None:
        api = _api()
        factory = getattr(api, "Kernel", None)
        if not callable(factory) or getattr(factory, "_is_protocol", False):
            factory = ProofKernel
        kernel = factory()
    if (kernel is None or not isinstance(goal, Goal) or not goal.contract or not goal.env
            or not goal.src or not goal.dst or not goal.dag or not proof):
        return None
    steps = getattr(proof, "steps", proof)
    if (type(steps) is not tuple or not steps or any(
            type(step) is not Step or type(step.rule) is not str
            or step.rule.strip().upper().startswith("RESTRICT")
            or type(step.lhs) is not int or not 0 <= step.lhs < len(goal.dag)
            or type(step.rhs) is not int or not 0 <= step.rhs < len(goal.dag)
            or type(step.deps) is not tuple or any(type(d) is not int or not 0 <= d < i
                                                  for d in step.deps)
            for i, step in enumerate(steps))):
        return None
    if hasattr(proof, "digest") and proof.digest != digest_payload(goal, steps):
        return None
    # The kernel is the authority on semantic witnesses, premise digests,
    # effects, root coverage and the live goal. A truthy flag is insufficient.
    bound = kernel.replay(goal, proof)
    if not valid_bound(bound) or bound.safety != ALL_SAFETY_MASK:
        return None
    return bound


def _resolved(goal, env):
    encoded = getattr(goal, "env", None)
    if env_resolution_status(encoded) is EnvResolution.UNRESOLVED_ENV:
        return False
    if env is None:
        return True
    # The portable kernel names the IEEE format. A machine-specific contract
    # must still match its full precision key, even at the same bit width.
    if env_resolution_status(env) is EnvResolution.UNRESOLVED_ENV:
        return False
    if isinstance(env, FPEnv) and encoded in (b"f32", b"fp32"):
        return env == IEEE_F32
    return encoded == (precision_env_key(env) if isinstance(env, FPEnv) else env)


def verify_tier_a(goal, proof, *, kernel=None, env=None) -> Verification:
    """Only a kernel-replayed, zero-budget BIT result enables the bypass."""
    try:
        if not _resolved(goal, env):
            return Verification(CheckStatus.UNKNOWN, UNRESOLVED_ENV_STATUS)
        bound = _replay(goal, proof, kernel)
        if (bound is not None and bound.mode == "BIT"
                and bound.rel == bound.kl_mbpb == bound.ulp == 0):
            return Verification(CheckStatus.PROVED, receipt=digest_payload("BIT", goal, proof, bound))
    except (TypeError, ValueError, AttributeError, IndexError, KeyError, ArithmeticError, AssertionError):
        pass
    return Verification(CheckStatus.UNKNOWN, "missing or rejected exact proof")


def verify_tier_a_bypass(goal, proof, *, kernel=None, env=None) -> bool:
    return verify_tier_a(goal, proof, kernel=kernel, env=env).status == CheckStatus.PROVED


def check_goal_two_tier(goal, proof, seed=0, trials=8, *, kernel=None, lower=None, env=None) -> Result:
    """A0 Checker.check. A trusted lowering may supply a numerical subgoal
    (pair, domain, env) for a kernel-approved BOUND and its contract.
    """
    try:
        if not _resolved(goal, env):
            return Result(CheckStatus.UNKNOWN, UNRESOLVED_ENV_STATUS.encode())
        bound = _replay(goal, proof, kernel)
        if bound is not None:
            key = digest_payload(goal, proof, bound, seed, trials)
            if bound.mode == "BIT" and bound.rel == bound.kl_mbpb == bound.ulp == 0:
                return Result(CheckStatus.PROVED, key)
            if lower is not None and bound.mode == "BOUND" and trials > 0:
                pair, domain, env = lower(goal, bound)
                if isinstance(env, FPEnv) and _resolved(goal, env):
                    spec = dict(domain, goal_digest=digest_payload(goal), proof_digest=key,
                                contract=goal.contract)
                    result = run_cegar(pair, spec, env, seed=seed, max_rounds=trials)
                    return Result(result.status, result.receipt)
    except (TypeError, ValueError, AttributeError, IndexError, KeyError, ArithmeticError, AssertionError):
        pass
    return Result(CheckStatus.UNKNOWN, b"")


@dataclass(frozen=True, slots=True)
class Checker:
    kernel: object
    lower: object = None

    def check(self, g, p, seed, trials):
        return check_goal_two_tier(g, p, seed, trials, kernel=self.kernel, lower=self.lower)


_BANK_VERSION = 1
_receipts = {}


def _program(fn):
    if isinstance(fn, Stage):
        return digest_payload(fn)
    code = getattr(fn, "__code__", None)
    if code is None:
        return digest_payload(type(fn).__qualname__, repr(fn))
    closed = tuple(c.cell_contents for c in fn.__closure__ or ())
    return digest_payload(fn.__module__, fn.__qualname__, code.co_code, code.co_consts,
                          code.co_names, fn.__defaults__, closed)


def _evaluate(fn, x, env, p):
    """Exact finite arithmetic, followed by accumulator and storage fences."""
    if not isinstance(fn, Stage):
        return np.copy(fn(x.copy()))
    operands = x[list(fn.args)] if fn.args else x
    tiny = 2.**env.emin
    if env.input_ftz:
        operands = np.where(abs(operands) < tiny, np.copysign(0., operands), operands)
    elif env.subnormal_quantum > 2.**(env.emin-env.mbits):
        operands = np.array([_round_dyadic_rne(v, env) if abs(v) < tiny else v
                             for v in operands])
    if fn.op in ("identity", "cast") and len(operands) == 1:
        value = operands[0]
    elif fn.op in ("add", "sub", "mul") and len(operands) == 2:
        a, b = map(exact_fraction, operands)
        value = a*b if fn.op == "mul" else a+b if fn.op == "add" else a-b
        if not value:
            # IEEE zero signs are lost by rational arithmetic.
            value = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[fn.op](*operands)
        elif fn.rounded and env.machine:
            n, e = _dyadic(value)
            step = max(abs(n).bit_length()+e-1, env.emin) + 1 - p
            units = _units(n, e-step)
            value = units*Fraction(2)**step if units else (-0. if n < 0 else 0.)
    else:
        raise ValueError("unsupported concrete stage")
    if not fn.rounded:
        if exact_fraction(float(value)) != value:
            raise ValueError("unrepresentable real stage")
        return np.asarray(value, dtype=float)
    # DAZ is an input policy only. The final projection applies output FTZ.
    storage = replace(env, input_ftz=False, machine=None)
    return np.asarray(_round_dyadic_rne(value, storage), np.float32)


def _matches(got, ref, exact, limit):
    if exact:
        return got.dtype == ref.dtype and got.tobytes() == ref.tobytes()
    if ref.dtype.kind in "iub":
        if got.dtype.kind not in ("b" if ref.dtype.kind == "b" else "iu"):
            return False
        limit = 0
    return all(abs(exact_fraction(a)-exact_fraction(b)) <= limit
               for a, b in zip(got.flat, ref.flat))


def _covered(pair, box, env, limit, exact):
    """Only built-in stages have trusted real semantics. Opaque functions
    have the top (unbounded) error enclosure on non-singleton cells.
    """
    a, b = pair
    if not isinstance(a, Stage) or not isinstance(b, Stage):
        return False
    bounds = [propagate(stage, box, env=env) for stage in pair]
    if any(e.status != "PROVED" for e in bounds):
        return False
    if a == b:
        return True
    if env.machine or exact or a.args != b.args or not {a.op, b.op} <= {"identity", "cast"}:
        return False
    # Both scalar stages have the very same real function. Their absolute
    # errors add. Directed rounding of the comparison avoids losing a low bit.
    return sum(Fraction(e.error) for e in bounds) <= Fraction(limit)


def _split(box, env):
    """Partition binary64 inputs without a gap, preferring a rounding cliff."""
    i = max((j for j, (l, h) in enumerate(box) if l != h),
            key=lambda j: box[j][1]/2-box[j][0]/2)
    lo, hi = box[i]
    mid = lo/2 + hi/2
    tiny = 2.**env.emin
    cuts = (0., -tiny, tiny, -env.max_finite, env.max_finite, 1.+2.**(-env.mbits-1))
    cut = min((c for c in cuts if lo < c < hi), default=mid, key=lambda c: abs(c-mid))
    if not lo <= cut < hi:
        cut = lo
    right = float(np.nextafter(cut, np.inf))
    return (box[:i] + (part,) + box[i+1:] for part in ((lo, cut), (right, hi)))


def _singletons(box):
    """A numeric zero in an interval admits both IEEE encodings."""
    from itertools import product
    for point in product(*[(-0., 0.) if l == 0. else (l,) for l, _ in box]):
        yield np.array(point)


def run_cegar(fn_or_pair, spec_or_domain, env, *, oracle_fn=None, max_rounds=8, max_cells=64,
              seed=0, budget_s=10.0, clock=time.monotonic) -> Verification:
    """Compare (candidate, oracle) over a binary64 box or explicit finite points.

    The mapping form accepts box or points, atol (absolute policy, default
    zero), bit_exact, and optional receipt provenance. Only immutable built-in
    stages reuse proofs. Arbitrary Python callbacks can close over mutable data.
    """
    start = clock()
    calls = cells = 0
    scope = ()

    def unknown(reason):
        return Verification(CheckStatus.UNKNOWN, reason, scope=scope, numerical_calls=calls,
                            seed=seed, cells=cells)

    if env_resolution_status(env) is EnvResolution.UNRESOLVED_ENV:
        return unknown(UNRESOLVED_ENV_STATUS)
    try:
        env_key = precision_env_key(env)
    except ValueError:
        return unknown("unmodeled environment")
    if not isfinite(budget_s) or budget_s <= 0:
        return unknown("budget_s")
    if max_rounds <= 0 or max_cells <= 0:
        return unknown("max_rounds" if max_rounds <= 0 else "max_cells")
    deadline = start + budget_s
    pair = fn_or_pair if isinstance(fn_or_pair, tuple) else (fn_or_pair, oracle_fn)
    if len(pair) != 2 or not all(callable(f) or isinstance(f, Stage) for f in pair):
        return unknown("missing candidate or oracle")
    machine = env.machine
    if machine and (machine.U or machine.C or machine.A.spills or machine.A.chunk != 1
                    or len(machine.F) > 1 or (machine.G and machine.G != (pair[0],))):
        return unknown("unmodeled machine")
    for stage in pair:
        if isinstance(stage, Stage) and (stage.local_error or stage.op not in
                                        ("identity", "cast", "add", "sub", "mul")):
            return unknown("unmodeled stage")
    opaque = env != IEEE_F32 and not all(isinstance(f, Stage) for f in pair)
    if opaque and not isinstance(pair[0], Stage):
        return unknown("opaque machine semantics")
    precisions = (range(machine.A.p + machine.Theta[0], machine.A.p + machine.Theta[1]+1)
                  if machine else (env.accumulator_bits,))
    spec = dict(spec_or_domain) if isinstance(spec_or_domain, Mapping) else {"box": spec_or_domain}
    if ("points" in spec) == ("box" in spec):
        return unknown("specify exactly one domain")
    if spec.keys() - {"box", "points", "atol", "bit_exact", "policy", "name", "boundary_class",
                      "goal_digest", "proof_digest", "contract", "graph"}:
        return unknown("unsupported policy")
    if spec.get("policy", "ABS") not in ("ABS", "BIT"):
        return unknown("unsupported policy")
    try:
        limit = exact_fraction(spec.get("atol", 0.))
    except (ValueError, TypeError, OverflowError):
        return unknown("invalid bound")
    exact = spec.get("policy") == "BIT" or spec.get("bit_exact", False)
    if limit < 0 or type(exact) is not bool:
        return unknown("invalid policy")
    finite = "points" in spec
    # Binary64 partitioning cannot cover coordinates silently rounded while
    # reading the domain, e.g. consecutive integers just beyond 2**53.
    try:
        domain = np.asarray(spec["points" if finite else "box"], dtype=object)
        if any(exact_fraction(v) != exact_fraction(float(v)) for v in domain.flat):
            return unknown("unrepresentable domain")
        domain = domain.astype(float)
    except (ArithmeticError, ValueError, TypeError):
        return unknown("invalid domain")
    if finite:
        points = domain
        if points.ndim == 1:
            points = points[:, None]
        if points.ndim != 2 or not points.size or not np.isfinite(points).all():
            return unknown("invalid finite domain")
        scope = tuple(tuple(map(float, row)) for row in points)
        pending = deque((tuple((x, x) for x in row), 0) for row in scope)
        members = {row.tobytes() for row in points}
    else:
        lo, hi = _box(domain)
        scope = tuple(zip(map(float, lo), map(float, hi)))
        pending = deque([(scope, 0)])
    if len(pending) > max_cells:
        return unknown("max_cells")
    key = digest_payload(tuple(map(_program, pair)), spec, scope, env_key, _BANK_VERSION, seed)
    cacheable = all(type(f) is Stage for f in pair)
    if clock() >= deadline:
        return unknown("budget_s")
    if cacheable and key in _receipts:
        return replace(_receipts[key], numerical_calls=0)
    trace = key

    def check_binding(x, p):
        nonlocal calls, trace
        outputs = []
        for fn in pair:
            if clock() >= deadline:
                raise TimeoutError
            calls += 1
            outputs.append(_evaluate(fn, x, env, p))
        if clock() >= deadline:
            raise TimeoutError
        got, ref = outputs
        if any(y.dtype.kind not in "fiub" for y in outputs):
            raise ValueError("unsupported output representation")
        trace = digest_payload(trace, p, x, got, ref)
        if not ref.size:
            raise ValueError("empty reference")
        if got.shape != ref.shape:
            reason = "shape"
        elif not np.isfinite(ref).all():
            raise ValueError("nonfinite reference")
        elif not np.isfinite(got).all():
            reason = "nonfinite"
        elif _matches(got, ref, exact, limit):
            return None
        else:
            reason = "bits" if exact else "absolute"
        return FailureKey(spec.get("name", "cegar"), "parity", reason,
                          spec.get("boundary_class", "box"), f"{env_key.hex()}/p{p}")

    def replay(x):
        width = len(scope[0]) if finite else len(scope)
        if x.shape != (width,):
            return None
        if finite:
            if x.tobytes() not in members:
                return None
        elif (x < lo).any() or (x > hi).any():
            return None
        for p in precisions:
            failure = check_binding(x, p)
            if failure is not None:
                return failure
        return None

    try:
        while pending:
            if clock() >= deadline:
                return unknown("budget_s")
            box, depth = pending.popleft()
            if depth >= max_rounds:
                return unknown("max_rounds")
            cells += 1
            if _covered(pair, box, env, limit, exact):
                trace = digest_payload(trace, box, "envelope")
                continue
            singleton = all(l == h for l, h in box)
            if finite:
                probes = (np.array([l for l, _ in box]),)
            elif singleton:
                if (1 << sum(l == 0 for l, _ in box)) > max_cells:
                    return unknown("max_cells")
                probes = _singletons(box)
            else:
                graph = spec.get("graph")
                if callable(graph):
                    def evaluate_graph(x, fn=graph):
                        if clock() >= deadline:
                            raise TimeoutError
                        return fn(x)
                    graph = evaluate_graph
                probes = synthesize_witnesses(graph, box, env, seed+cells-1)
            for x in probes:
                failure = replay(x)
                if failure is None:
                    continue
                if replay(x) != failure:
                    return unknown("unstable replay")
                shrunk = shrink_fp_witness(x, failure, replay, cap_s=deadline-clock(), clock=clock)
                if clock() >= deadline:
                    return unknown("budget_s")
                if replay(shrunk.value) != failure:
                    return unknown("unstable shrink")
                return Verification(CheckStatus.REFUTED, receipt=digest_payload(trace, failure),
                                    scope=scope, numerical_calls=calls, seed=seed, cells=cells,
                                    witness=shrunk.value, failure_key=failure, minimal=shrunk.minimal)
            if not singleton:
                if cells + len(pending) + 2 > max_cells:
                    return unknown("max_cells")
                pending.extend((child, depth+1) for child in _split(box, env))
    except TimeoutError:
        return unknown("budget_s")
    except (ArithmeticError, IndexError, TypeError, ValueError) as exc:
        return unknown(str(exc) or "unsupported replay")
    if clock() >= deadline:
        return unknown("budget_s")
    if opaque:
        return unknown("opaque machine semantics")
    result = Verification(CheckStatus.PROVED, receipt=digest_payload(trace, "covered"),
                          scope=scope, numerical_calls=calls, seed=seed, cells=cells)
    if cacheable:
        if len(_receipts) >= 128:
            _receipts.pop(next(iter(_receipts)))
        _receipts[key] = result
    return result
