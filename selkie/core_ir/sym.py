"""Integer dimensions, conservative interval proofs and sparse integer polynomials."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from math import gcd, inf, lcm, prod
from typing import TypeAlias

import numpy as np

from selkie.contracts import require


@dataclass(frozen=True, slots=True)
class SymExpr:
    pass


D: TypeAlias = int | SymExpr


@dataclass(frozen=True, slots=True)
class SymConst(SymExpr):
    value: int


@dataclass(frozen=True, slots=True)
class SymVar(SymExpr):
    name: str
    lo: int = 0
    hi: int | None = None
    divisibility: int = 1
    provenance_ssa: str | None = None


@dataclass(frozen=True, slots=True)
class SymSum(SymExpr):
    counts_id: int
    lo: int = 0
    hi: int | None = None
    provenance_ssa: str | None = None


@dataclass(frozen=True, slots=True)
class Binary(SymExpr):
    a: D
    b: D


@dataclass(frozen=True, slots=True)
class Add(Binary):
    pass


@dataclass(frozen=True, slots=True)
class Sub(Binary):
    pass


@dataclass(frozen=True, slots=True)
class Mul(Binary):
    pass


@dataclass(frozen=True, slots=True)
class FloorDiv(Binary):
    pass


@dataclass(frozen=True, slots=True)
class CeilDiv(Binary):
    pass


@dataclass(frozen=True, slots=True)
class Min(Binary):
    pass


@dataclass(frozen=True, slots=True)
class Max(Binary):
    pass


@dataclass(frozen=True, slots=True)
class SymAssumptions:
    equalities: tuple[tuple[D, D], ...] = ()
    divisibilities: tuple[tuple[D, int], ...] = ()
    bounds: tuple[tuple[D, int | None, int | None], ...] = ()


_TAG = {Add: "add", Sub: "sub", Mul: "mul", FloorDiv: "floor", CeilDiv: "ceil",
        Min: "min", Max: "max"}


def _key(x, identity=False):
    if type(x) is int:
        return ("int", x)
    if isinstance(x, (SymVar, SymSum)):
        require(x.provenance_ssa is None or type(x.provenance_ssa) is str, "invalid provenance")
        tag = ("var", x.name) if isinstance(x, SymVar) else ("sum", x.counts_id)
        key = (*tag, (x.provenance_ssa,) if x.provenance_ssa is not None else ())
        return key if identity else (*key, x.lo, () if x.hi is None else (x.hi,),
                                     getattr(x, "divisibility", 1))
    return (_TAG[type(x)], _key(x.a, identity), _key(x.b, identity))


def canonical_key(expr: D) -> tuple:
    return _key(dim(expr))


def sym_hash(expr: D) -> str:
    return sha256(dumps(canonical_key(expr), separators=(",", ":")).encode()).hexdigest()


def _parts(x, op):
    if type(x) is op:
        yield from _parts(x.a, op)
        yield from _parts(x.b, op)
    else:
        yield x


def _total(x, assumptions=None):
    """A discarded subtree must have no outstanding divisor checks."""
    if not isinstance(x, Binary):
        return True
    if not (_total(x.a, assumptions) and _total(x.b, assumptions)):
        return False
    if isinstance(x, (FloorDiv, CeilDiv)):
        # Resolution requires positive divisors, even for negative numerators.
        lo, _ = sym_bounds(x.b, assumptions)
        return lo is not None and lo > 0
    return True


def _combine(op, parts):
    literals, terms = [], []
    for x in parts:
        (literals if type(x) is int else terms).append(x)
    if op in (Add, Mul):
        constant = sum(literals) if op is Add else prod(literals)
        if not terms or (op is Mul and constant == 0 and all(map(_total, terms))):
            return constant
        if constant != (0 if op is Add else 1):
            terms.append(constant)
    else:
        if literals:
            terms.append((min if op is Min else max)(literals))
        terms = list(set(terms))
    terms.sort(key=_key)
    result = terms[0]
    for term in terms[1:]:
        result = op(result, term)
    return result


def _divide(op, a, b):
    if type(b) is int:
        require(b > 0, "nonpositive divisor")
    if not _total(a) or not _total(b):
        return op(a, b)
    if type(b) is int:
        if b == 1:
            return a
        if type(a) is int:
            return a // b if op is FloorDiv else -(-a // b)
        if isinstance(a, (Add, Sub)) and prove_divisible(a.a, b) and prove_divisible(a.b, b):
            return dim(type(a)(_divide(op, a.a, b), _divide(op, a.b, b)))
    numerator = list(_parts(a, Mul))
    denominator = []
    for factor in _parts(b, Mul):
        if type(factor) is int:
            require(factor > 0, "nonpositive divisor factor")
            for i, n in enumerate(numerator):
                if type(n) is int:
                    common = gcd(n, factor)
                    numerator[i], factor = n // common, factor // common
            if factor != 1:
                denominator.append(factor)
        elif factor in numerator and (sym_bounds(factor)[0] or 0) > 0:
            numerator.remove(factor)
        else:
            denominator.append(factor)
    top = _combine(Mul, numerator)
    return op(top, _combine(Mul, denominator)) if denominator else top


def dim(x: D) -> D:
    if type(x) is int:
        return x
    if isinstance(x, SymConst):
        require(type(x.value) is int, "expected integer literal")
        return x.value
    if isinstance(x, (SymVar, SymSum)):
        require(type(x.lo) is int and (x.hi is None or type(x.hi) is int and x.hi >= x.lo),
                "invalid symbol bounds")
        if isinstance(x, SymVar):
            require(isinstance(x.name, str) and x.name and type(x.divisibility) is int
                    and x.divisibility > 0, "invalid variable or divisibility")
        else:
            require(type(x.counts_id) is int and x.counts_id >= 0, "invalid counts id")
        return x
    op = type(x)
    require(op in _TAG, "expected integer or symbolic dimension")
    if op in (Add, Mul, Min, Max):
        return _combine(op, (part for term in _parts(x, op) for part in _parts(dim(term), op)))
    a, b = dim(x.a), dim(x.b)
    if op is Sub:
        if a == b and _total(a):
            return 0
        if b == 0:
            return a
        return a - b if type(a) is type(b) is int else Sub(a, b)
    return _divide(op, a, b)


def sym_add(a: D, b: D) -> D:
    return dim(Add(a, b))


def sym_sub(a: D, b: D) -> D:
    return dim(Sub(a, b))


def sym_mul(a: D, b: D) -> D:
    return dim(Mul(a, b))


def sym_floordiv(a: D, b: D) -> D:
    return dim(FloorDiv(a, b))


def sym_ceildiv(a: D, b: D) -> D:
    return dim(CeilDiv(a, b))


def sym_min(a: D, b: D) -> D:
    return dim(Min(a, b))


def sym_max(a: D, b: D) -> D:
    return dim(Max(a, b))


def sym_prod(shape) -> D:
    return _combine(Mul, (part for x in shape for part in _parts(dim(x), Mul)))


def is_symbolic(shape) -> bool:
    return any(type(dim(x)) is not int for x in shape)


def static_numel(shape) -> int | None:
    volume = sym_prod(shape)
    return volume if type(volume) is int else None


def _classes(assumptions):
    parents = {}

    def find(key):
        while key in parents:
            key = parents[key]
        return key

    for a, b in assumptions.equalities if assumptions else ():
        left, right = find(_key(dim(a), True)), find(_key(dim(b), True))
        if left != right:
            # Prefer literal and atomic representatives to propagate substitutions.
            if right[0] == "int" or (left[0] != "int" and right[0] in ("var", "sum")):
                left, right = right, left
            require(right[0] != "int" or left[0] != "int", "inconsistent equalities")
            parents[right] = left
    return find


def _polynomial(x, find, multiples):
    """Map sorted monomials to coefficients. Quotients and extrema are opaque atoms."""
    key = _key(x, True)
    rep = find(key)
    if rep[0] == "int":
        return {(): rep[1]}
    if isinstance(x, SymVar):
        multiples[rep] = lcm(multiples.get(rep, 1), x.divisibility)
    if not isinstance(x, (Add, Sub, Mul)) or rep != key:
        return {(rep,): 1}
    left = _polynomial(x.a, find, multiples)
    right = _polynomial(x.b, find, multiples)
    if isinstance(x, Mul):
        result = {}
        for a, u in left.items():
            for b, v in right.items():
                term = tuple(sorted(a + b))
                result[term] = result.get(term, 0) + u * v
        return result
    for term, v in right.items():
        left[term] = left.get(term, 0) + (v if isinstance(x, Add) else -v)
    return left


def prove_equal(a: D, b: D, assumptions: SymAssumptions | None = None) -> bool:
    if type(a) is int and type(b) is int:
        return a == b
    a, b = dim(a), dim(b)
    if a == b:
        return True
    if type(a) is type(b) is int:
        return False
    if not _total(a, assumptions) or not _total(b, assumptions):
        return False
    find = _classes(assumptions)
    if find(_key(a, True)) == find(_key(b, True)):
        return True
    left, right = _polynomial(a, find, {}), _polynomial(b, find, {})
    return all(left.get(k, 0) == right.get(k, 0) for k in left.keys() | right.keys())


def prove_divisible(expr: D, divisor: int, assumptions: SymAssumptions | None = None) -> bool:
    require(type(divisor) is int and divisor > 0, "expected positive divisor")
    x = dim(expr)
    if type(x) is int:
        return x % divisor == 0
    if not _total(x, assumptions):
        return False
    find = _classes(assumptions)
    multiples = {}
    for term, multiple in assumptions.divisibilities if assumptions else ():
        require(type(multiple) is int and multiple > 0, "invalid divisibility assumption")
        key = find(_key(dim(term), True))
        multiples[key] = lcm(multiples.get(key, 1), multiple)
    if multiples.get(find(_key(x, True)), 1) % divisor == 0:
        return True
    polynomial = _polynomial(x, find, multiples)
    if all(c * prod(multiples.get(atom, 1) for atom in term) % divisor == 0
           for term, c in polynomial.items()):
        return True
    if assumptions and isinstance(x, (Add, Sub, Mul)):
        check = any if isinstance(x, Mul) else all
        return check(prove_divisible(y, divisor, assumptions) for y in (x.a, x.b))
    return False


def sym_bounds(expr: D, assumptions: SymAssumptions | None = None
               ) -> tuple[int | None, int | None]:
    if type(expr) is int and not assumptions:
        return expr, expr
    find = _classes(assumptions)
    bounds = {}
    for term, low, high in assumptions.bounds if assumptions else ():
        key = find(_key(dim(term), True))
        lo, hi = bounds.get(key, (-inf, inf))
        bounds[key] = (lo if low is None else max(lo, low), hi if high is None else min(hi, high))

    def interval(x):
        if type(x) is int:
            lo = hi = x
        elif isinstance(x, (SymVar, SymSum)):
            lo, hi = x.lo, inf if x.hi is None else x.hi
        else:
            a, b = interval(x.a)
            c, d = interval(x.b)
            if isinstance(x, Add):
                lo, hi = a + c, b + d
            elif isinstance(x, Sub):
                lo, hi = a - d, b - c
            elif isinstance(x, Mul):
                products = [u * v if u and v else 0 for u in (a, b) for v in (c, d)]
                lo, hi = min(products), max(products)
            elif isinstance(x, (Min, Max)):
                choose = min if isinstance(x, Min) else max
                lo, hi = choose(a, c), choose(b, d)
            elif c <= 0:
                lo, hi = -inf, inf
            else:
                def quotient(n, divisor):
                    if n in (-inf, inf):
                        return n
                    if divisor == inf:
                        return int(n > 0) if isinstance(x, CeilDiv) else -int(n < 0)
                    return -(-n // divisor) if isinstance(x, CeilDiv) else n // divisor
                lo = quotient(a, d if a >= 0 else c)
                hi = quotient(b, c if b >= 0 else d)
            # Interval subtraction forgets correlations such as n - (n - 1).
            if isinstance(x, Sub) and lo != hi and _total(x, assumptions):
                polynomial = _polynomial(x, find, {})
                if not any(value for term, value in polynomial.items() if term):
                    lo = hi = polynomial.get((), 0)
        if assumptions:
            key = find(_key(x, True))
            low, high = bounds.get(key, (-inf, inf))
            if key[0] == "int":
                low, high = max(low, key[1]), min(high, key[1])
            lo, hi = max(lo, low), min(hi, high)
            require(lo <= hi, "inconsistent bounds")
        return lo, hi

    try:
        lo, hi = interval(dim(expr))
    finally:
        del interval
    return (None if lo == -inf else lo, None if hi == inf else hi)


def prove_nonnegative(expr: D, assumptions: SymAssumptions | None = None) -> bool:
    if type(expr) is int and not assumptions:
        return expr >= 0
    lo, _ = sym_bounds(expr, assumptions)
    return lo is not None and lo >= 0


def prove_in_bounds(idx: D, extent: D, assumptions: SymAssumptions | None = None) -> bool:
    if type(idx) is int and type(extent) is int and not assumptions:
        return 0 <= idx < extent
    if not prove_nonnegative(idx, assumptions):
        return False
    gap, _ = sym_bounds(Sub(extent, idx), assumptions)
    return gap is not None and gap >= 1


def prove_reshape_volume(src_shape: tuple[D, ...], dst_shape: tuple[D, ...],
                         assumptions: SymAssumptions | None = None) -> bool:
    return prove_equal(sym_prod(src_shape), sym_prod(dst_shape), assumptions)


def _integer(value):
    require(type(value) is int or isinstance(value, np.integer), "expected integer binding")
    return int(value)


def resolve(expr: D, env: Mapping[str, int],
            counts: Mapping[int, Sequence[int] | np.ndarray] | None = None) -> int:
    if type(expr) is int:
        return expr
    if isinstance(expr, Binary):
        a, b = resolve(expr.a, env, counts), resolve(expr.b, env, counts)
        return dim(type(expr)(a, b))
    x = dim(expr)
    if type(x) is int:
        return x
    if isinstance(x, SymVar):
        require(x.name in env, f"missing binding {x.name}")
        value = _integer(env[x.name])
        require(value % x.divisibility == 0, f"divisibility violated for {x.name}")
    else:
        require(counts is not None and x.counts_id in counts, f"missing counts {x.counts_id}")
        value = 0
        for entry in counts[x.counts_id]:
            n = _integer(entry)
            require(n >= 0, "negative count")
            value += n
    require(value >= x.lo and (x.hi is None or value <= x.hi), "binding outside symbol bounds")
    return value


def resolve_shape(shape: tuple[D, ...], env: Mapping[str, int],
                  counts: Mapping[int, Sequence[int] | np.ndarray] | None = None) -> tuple[int, ...]:
    extents = tuple(resolve(x, env, counts) for x in shape)
    require(all(x >= 0 for x in extents), "negative extent")
    return extents
