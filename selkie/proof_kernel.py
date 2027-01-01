"""Iterative v1 proof replay. A goal supplies trusted terms, facts and ordered ports.

JSON witnesses use integer or 'p/q' rationals. Roots are the final judgments in
port order. A standalone Proof carries external receipt identifiers. For live
verification, Goal replay compares the actual DAG, facts and environment too.
Domains are TOP, interval:lo:hi, set:a,b, mask:0x3 or a single named set.
"""
from dataclasses import asdict, dataclass, is_dataclass, replace
from fractions import Fraction
from hashlib import sha256
import json
from math import ceil
import re

from .w53_api import ALL_SAFETY_MASK, Bound, Goal, Op, Proof, SafetyMask, Step, Term

MAX_TERMS = 2048
MAX_STEPS = 4096
MAX_REFS = 16384
MAX_WITNESS_BYTES = 65536
MAX_RATIONAL_BITS = 4096
_BITS = {"f32": 24, "fp32": 24, "f64": 53, "fp64": 53, "f16": 11, "fp16": 11, "bf16": 8}
_ZERO = Fraction(0)
_BIT, _REAL, _APPROX = "equiv_bit", "equiv_R", "approx_eps"
_ERRORS = (ValueError, TypeError, ArithmeticError, LookupError, AttributeError, RecursionError)


@dataclass(frozen=True, slots=True)
class _Judgment:
    lhs: int
    rhs: int
    env: str
    relation: str = _BIT
    domain: str = "TOP"
    bound: Fraction = _ZERO
    ulp: int = 0
    safety: SafetyMask = SafetyMask(0)


def _check(ok):
    if not ok:
        raise ValueError("invalid derivation")


def _q(x):
    if type(x) is str:
        _check(len(x) <= 2500 and re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", x))
        for part in x.split("/"):
            _check(int(part).bit_length() <= MAX_RATIONAL_BITS)
    else:
        _check(type(x) in (int, Fraction))
    x = Fraction(x)
    _check(max(x.numerator.bit_length(), x.denominator.bit_length()) <= MAX_RATIONAL_BITS)
    return x


def _nat(i):
    _check(type(i) is int and 0 <= i and i.bit_length() <= MAX_RATIONAL_BITS)
    return i


def _pairs(items):
    d = {}
    for key, value in items:
        _check(type(key) is str and key not in d)
        d[key] = value
    return d


def _json(raw):
    _check(type(raw) is bytes)
    obj = json.loads(raw or b"{}", object_pairs_hook=_pairs)
    _check(type(obj) is dict)
    return obj


def _attrs(items):
    _check(type(items) is tuple and all(type(p) is tuple for p in items))
    attrs = _pairs(items)
    for value in attrs.values():
        for v in value if type(value) is tuple else (value,):
            if type(v) is SafetyMask:
                _nat(int(v))
            elif type(v) in (int, Fraction):
                _q(v)
            else:
                _check(type(v) in (str, bool, bytes))
    return attrs


def _domain(d):
    _check(type(d) is str and d)
    if d == "TOP":
        return "top", None
    if d.startswith("interval:"):
        _, lo, hi = d.split(":")
        lo, hi = _q(lo), _q(hi)
        _check(lo <= hi)
        return "interval", (lo, hi)
    if d.startswith("mask:"):
        return "mask", _nat(int(d[5:], 0))
    names = d[4:].split(",") if d.startswith("set:") else [d]
    _check(all(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name != "TOP" for name in names))
    return "named", frozenset(names)


def _subset(child, parent):
    kind, x = _domain(child)
    base, y = _domain(parent)
    if base == "top":
        return True
    if kind != base:
        return False
    if kind == "interval":
        return y[0] <= x[0] <= x[1] <= y[1]
    return x & y == x if kind == "mask" else x <= y


def _gamma(n, bits):
    _check(0 < _nat(n) < 1 << bits)
    return Fraction(n, (1 << bits) - n)


_EXP = {8: (-126, 127), 11: (-14, 15), 24: (-126, 127), 53: (-1022, 1023)}


def _approx(j, w, lower, safety, bits, facts=None):
    # A gamma envelope is relative to absolute products. The trusted
    # condition factor bounds their sum divided by the result magnitude.
    if facts is not None:
        cond = facts["cond"]
        _check(type(cond) in (int, Fraction) and _q(cond) >= 1)
        lower = _q(cond * lower)
    b = _q(w.pop("bound"))
    _check(lower < Fraction(1, 2) or "min_abs" in (facts or ()) and _q(facts["min_abs"]) > 0)
    emin, emax = _EXP[bits]
    minimum = max(j.ulp, ceil(b * (1 << (bits + 1))) if b < Fraction(1, 2) else (emax - emin + 2) << bits)
    ulp = _nat(w.pop("ulp", minimum))
    _check(b >= lower > 0 and ulp >= minimum)
    return replace(j, relation=_APPROX, bound=b, ulp=ulp, safety=safety)


def _rule(j, w, terms, attrs, facts, bits, safety):
    name = w.pop("name")
    a, b = terms[j.lhs], terms[j.rhs]
    x, y = attrs[j.lhs], attrs[j.rhs]
    domain = w.pop("domain", "TOP")
    _domain(domain)
    j = replace(j, domain=domain)
    if name in ("E.inverse_pair", "E.diagonal"):
        mid, = a.args
        inner = terms[mid]
        z = attrs[mid]
        _check(inner.args == (j.rhs,) and _signature(inner) == _signature(a))
        if name == "E.inverse_pair":
            _check(domain == "TOP" and a.op == inner.op == "permute")
            _check(x.keys() == z.keys() == {"frame", "perm"} and x["frame"] == z["frame"])
            _check(type(x["frame"]) is str and x["frame"])
            p, q = x["perm"], z["perm"]
            _check(len(p) == len(q) > 0 and all(_nat(i) < len(p) for i in (*p, *q)))
            _check(all(q[k] == i for i, k in enumerate(p)))
            return j
        _check(a.op == inner.op == "scale" and x.keys() == z.keys() == {"gain"})
        gain = _q(z["gain"])
        _check(gain * _q(x["gain"]) == 1)
        num, den = abs(gain.numerator), gain.denominator
        _check(not (num & (num-1) or den & (den-1)))
        shift = num.bit_length() - den.bit_length()
        emin, emax = {8: (-126, 127), 11: (-14, 15), 24: (-126, 127), 53: (-1022, 1023)}[bits]
        lo, hi = facts["exponents"]
        _check(type(lo) is type(hi) is int and emin <= lo <= hi <= emax)
        _check(emin <= shift <= emax and emin <= -shift <= emax and emin <= lo + shift <= hi + shift <= emax)
        _check(facts["finite"] is True)
        return replace(j, relation=_BIT if domain == "TOP" else _REAL, safety=safety)
    if name == "F.masked_dot":
        _check(a.op == "dot" and b.op == "masked_dot" and a.args == b.args and len(a.args) == 2)
        _check(x.keys() == {"length"} and y.keys() == {"length", "mask"})
        n, mask, support = _nat(x["length"]), y["mask"], facts["support"]
        _check(n == _nat(y["length"]) and facts["finite_vjp"] is True)
        _check(all(_signature(terms[i]) == _signature(a) for i in a.args))
        if type(mask) is tuple:
            # Compact repeated tail descriptors avoid materializing a bit
            # per token for large training batches.
            length, tail, streams = map(_nat, mask)
            _check(0 < tail < length and streams * length == n and tuple(map(_nat, support)) == mask)
            _check(tuple(map(_nat, w.pop("mask"))) == mask)
            active = tail * streams
        else:
            _check(_nat(mask).bit_length() <= n and 0 < mask.bit_count() < n)
            _check(_nat(support) & mask == support and _nat(w.pop("mask")) == mask)
            active = mask.bit_count()
        return _approx(j, w, _gamma(2*n, bits) + _gamma(2*active, bits), safety, bits, facts)
    _check(name in ("A.chain", "A.mla"))
    # (AB)C -> A(BC), with head-local projections for MLA.
    ab, c = a.args
    u, bc = b.args
    i, k = terms[ab].args
    _check(u == i and terms[bc].args == (k, c))
    _check(all(_signature(terms[t]) == _signature(a) for t in (i, k, c)))
    op = "matmul" if name == "A.chain" else "contract"
    for idx in (j.lhs, j.rhs, ab, bc):
        _check(terms[idx].op == op and _signature(terms[idx]) == _signature(a))
        _check(attrs[idx].keys() == ({"shape"} if op == "matmul" else {"shape", "head"}))
        l, r = terms[idx].args
        m, d = attrs[l]["shape"]
        e, n = attrs[r]["shape"]
        _check(all(_nat(v) for v in (m, d, e, n)) and d == e)
        _check(tuple(map(_nat, attrs[idx]["shape"])) == (m, n))
    if name == "A.mla":
        head = _nat(w.pop("head"))
        _check(a.projection and w.pop("projection") == a.projection)
        _check(all(_nat(attrs[t]["head"]) == head and terms[t].projection == a.projection
                   for t in (i, k, c, ab, bc, j.lhs, j.rhs)))
    d, e = attrs[k]["shape"]
    if "bound" not in w:
        return replace(j, relation=_REAL, safety=safety)
    arithmetic = (SafetyMask.NO_OVERFLOW | SafetyMask.NO_UNMODELED_FTZ |
                  SafetyMask.NO_INDETERMINATE_ARITH | SafetyMask.SINGLE_ROUNDING_FIDELITY)
    _check(facts.get("normal") is True or safety & arithmetic == arithmetic)
    g, h = _gamma(2*d, bits), _gamma(2*e, bits)
    return _approx(j, w, 2 * (g + h + g*h), safety, bits, facts)


def _signature(t):
    return t.typ, t.effect, t.projection, t.env


def _derive(s, refs, w, terms, attrs, facts, safety):
    a, b = terms[s.lhs], terms[s.rhs]
    _check(_signature(a) == _signature(b))
    j = _Judgment(s.lhs, s.rhs, a.env, safety=safety)
    bits = _BITS[a.env or a.typ]
    tag = s.rule
    if tag == "REFL":
        _check(not refs and s.lhs == s.rhs)
    elif tag == "CONG":
        _check(a.op == b.op and repr(a.attrs) == repr(b.attrs) and a.effect in ("pure", ""))
        _check(refs or s.lhs == s.rhs)
        _check(len(refs) == len(a.args) == len(b.args))
        common = j.safety
        for p, l, r in zip(refs, a.args, b.args):
            _check(p.relation == _BIT and p.domain == "TOP" and p.env == a.env)
            _check((p.lhs, p.rhs) == (l, r))
            common &= p.safety
        j = replace(j, safety=common)
    elif tag == "SYM":
        p, = refs
        _check(p.relation != _APPROX and (s.lhs, s.rhs) == (p.rhs, p.lhs))
        j = replace(p, lhs=s.lhs, rhs=s.rhs)
    elif tag == "RESTRICT":
        p, = refs
        domain = w.pop("domain")
        _check((s.lhs, s.rhs) == (p.lhs, p.rhs) and _subset(domain, p.domain))
        j = replace(p, domain=domain)
    elif tag in ("TRANS", "BOUND"):
        p, q = refs
        _check(p.domain == q.domain and p.env == q.env)
        j = replace(j, domain=p.domain, safety=p.safety & q.safety, ulp=p.ulp + q.ulp)
        total = _q(p.bound + q.bound)
        if tag == "BOUND":
            _check(p.lhs == q.lhs and (s.lhs, s.rhs) == (p.rhs, q.rhs))
            _check(p.relation == q.relation == _APPROX and p.bound < 1)
            j = _approx(j, w, _q(total / (1 - p.bound)), j.safety, bits)
        else:
            _check(p.rhs == q.lhs and (s.lhs, s.rhs) == (p.lhs, q.rhs))
            _check(_REAL not in (p.relation, q.relation) or _APPROX not in (p.relation, q.relation))
            if p.relation == q.relation == _APPROX:
                total = _q(total + p.bound * q.bound)
                j = replace(j, ulp=max(j.ulp, ceil(total * (1 << (bits - 1)))))
            j = replace(j, relation=q.relation if p.relation == _BIT else p.relation, bound=total)
        _nat(j.ulp)
    else:
        _check(not refs and a.effect in ("", "pure"))
        if tag == "RULE":
            j = _rule(j, w, terms, attrs, facts, bits, safety)
        else:
            x = attrs[s.rhs]
            _check(facts["normal"] is True)
            rounds = _nat(w.pop("rounds"))
            if tag == "ROUND":
                _check(b.op == "round" and b.args == (s.lhs,) and x.keys() == {"rounds"})
                _check(_nat(x["rounds"]) == rounds and terms[s.lhs].op != "round")
                _check(rounds == 1 and _nat(w.pop("bits")) == bits)
                lower = Fraction(1, 1 << bits)
            else:
                _check(tag == "REDUCE" and a.op == "sum" and b.op == "reduce" and not a.attrs)
                _check(a.args == b.args and len(a.args) >= 2 and x.keys() == {"assoc", "padding", "size"})
                _check(all(_signature(terms[i]) == _signature(a) for i in a.args))
                size = _nat(x["size"])
                assoc = w.pop("assoc")
                _check(x["assoc"] == assoc and x["padding"] == w.pop("padding") == "-0.0")
                _check(size >= len(a.args) and rounds == size - 1)
                _check(assoc == "left" or assoc == "tree" and not size & (size - 1))
                lower = _gamma(rounds, bits)
            j = _approx(j, w, lower, safety, bits, facts)
    _check(not w)
    return j


def _indices(indices, limit):
    _check(type(indices) is tuple and all(type(i) is int and 0 <= i < limit for i in indices))


def _ir_limits(terms, facts):
    """Count edges and bound serialized metadata before expanding the DAG.

    Charge tuple delimiters, separators and escaped scalars incrementally.
    A metadata tuple contains pairs with scalar or flat tuple values.
    """
    _check(len(terms) <= MAX_TERMS and sum(len(t.args) for t in terms) <= MAX_REFS)
    _check(sum(len(t.op) + len(t.typ) + len(t.env) + len(t.effect) + len(t.projection)
               for t in terms) <= MAX_WITNESS_BYTES)
    remaining = MAX_WITNESS_BYTES
    for items in (facts, *(t.attrs for t in terms)):
        stack = [(items, 0)]
        while stack:
            v, depth = stack.pop()
            if type(v) is tuple:
                _check(depth <= 2)
                remaining -= max(2, 2 * len(v)) + (len(v) == 1)
                _check(remaining >= 0)
                stack.extend((x, depth + 1) for x in v)
            elif type(v) in (str, bytes):
                _check(len(v) <= remaining)
                raw = v if type(v) is str else v.decode("latin1")
                remaining -= 2 + (type(v) is bytes) + len(raw.encode("unicode_escape"))
                if '"' in raw:
                    remaining -= raw.count("'")
            elif type(v) in (int, Fraction):
                q = _q(v)
                remaining -= len(str(q.numerator))
                if type(v) is Fraction:
                    remaining -= len("Fraction(, )") + len(str(q.denominator))
            elif type(v) is SafetyMask:
                _check(int(v) <= int(ALL_SAFETY_MASK))
                remaining -= len(v.name or "") + len("<SafetyMask.: 511>")
            else:
                _check(type(v) is bool)
                remaining -= 4 if v else 5
            _check(remaining >= 0)


def _proof_limits(proof):
    _check(0 < len(proof.roots) <= len(proof.steps) <= MAX_STEPS)
    _check(sum(len(s.deps) for s in proof.steps) <= MAX_REFS)
    _check(sum(len(s.witness) for s in proof.steps) <= MAX_WITNESS_BYTES)
    _check(sum(len(s.rule) for s in proof.steps) <= MAX_WITNESS_BYTES)
    _ir_limits(proof.terms, proof.facts)


def replay_proof(proof, *, expected_source_digest=None, expected_replacement_digest=None,
                 expected_contract_digest=None, expected_env_digest=None, require_digests=True,
                 require_safety=SafetyMask(0)) -> Bound | None:
    """Fail closed. Only bit equality or a directed bound can discharge a port."""
    try:
        _check(type(proof) is Proof and proof.version == 1 and type(require_digests) is bool)
        terms, steps = proof.terms, proof.steps
        _proof_limits(proof)
        for d, expected in ((proof.source_digest, expected_source_digest),
                            (proof.replacement_digest, expected_replacement_digest),
                            (proof.contract_digest, expected_contract_digest), (proof.env_digest, expected_env_digest)):
            _check(not d and not require_digests and expected is None or
                   len(d) == 32 and any(d) and (expected is None or type(expected) is bytes and d == expected))
        facts = _attrs(proof.facts)
        mask = facts.get("safety", 0)
        mask = int(mask) if type(mask) is SafetyMask else _nat(mask)
        _check(mask <= int(ALL_SAFETY_MASK))
        attrs = []
        for i, t in enumerate(terms):
            _indices(t.args, i)
            _check(t.op and t.typ and (t.env or t.typ) in _BITS and all(type(v) is str for v in
                   (t.op, t.typ, t.effect, t.projection, t.env)))
            _check(not t.env or t.typ not in _BITS or _BITS[t.typ] == _BITS[t.env])
            attrs.append(_attrs(t.attrs))
        checked = []
        for k, s in enumerate(steps):
            _indices((s.lhs, s.rhs), len(terms))
            _indices(s.deps, k)
            checked.append(_derive(s, [checked[i] for i in s.deps], _json(s.witness),
                                   terms, attrs, facts, SafetyMask(mask)))
        roots = checked[-len(proof.roots):]
        safety = ALL_SAFETY_MASK
        for pair, j in zip(proof.roots, roots):
            _indices(pair, len(terms))
            _check(pair == (j.lhs, j.rhs) and j.domain == roots[0].domain and j.relation != _REAL)
            safety &= j.safety
        _check(safety & require_safety == require_safety)
        return Bound("BIT" if all(j.relation == _BIT for j in roots) else "BOUND",
                     max(j.bound for j in roots), _ZERO, max(j.ulp for j in roots), safety, roots[0].domain)
    except _ERRORS:
        return None


verify_proof = replay_proof


def compute_live_env_digest(env) -> bytes:
    if is_dataclass(env):
        env = asdict(env)
    if not isinstance(env, bytes):
        env = json.dumps(env, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return sha256(env).digest()


def make_proof_digest(proof) -> bytes:
    _proof_limits(proof)
    return sha256(repr(proof).encode()).digest()


def live_ir_digest(terms, ports, facts) -> bytes:
    """Bind the entire indexed DAG, the ordered port selection and trusted premises."""
    _ir_limits(terms, facts)
    _check(len(ports) <= MAX_STEPS)
    _indices(ports, len(terms))
    return sha256(repr((terms, ports, facts)).encode()).digest()


def _items(raw):
    return tuple((k, tuple(v) if type(v) is list else v) for k, v in _json(raw).items())


def _wire_term(op, env):
    attrs = dict(_items(op.attrs))
    projection = attrs.pop("projection", "")
    return Term(op.tag, tuple(attrs.items()), op.args, op.typ.decode(), op.effect.decode(), projection, env)


class ProofKernel:
    """Goal uses UTF-8 type, effect and FP format plus JSON attributes and facts."""
    def replay(self, goal: Goal, proof: Proof | tuple[Step, ...]) -> Bound | None:
        try:
            _check(type(goal) is Goal and type(goal.dag) is tuple and len(goal.dag) <= MAX_TERMS)
            _check(sum(len(op.args) for op in goal.dag) <= MAX_REFS)
            _check(sum(len(op.tag) for op in goal.dag) <= MAX_WITNESS_BYTES)
            size = len(goal.contract) + len(goal.env) + len(goal.facts)
            _check(size + sum(len(op.attrs) + len(op.typ) + len(op.effect)
                              for op in goal.dag) <= MAX_WITNESS_BYTES)
            _check(len(goal.src) == len(goal.dst) <= MAX_STEPS)
            if type(proof) is Proof:
                _proof_limits(proof)
            else:
                _check(type(proof) is tuple and len(proof) <= MAX_STEPS)
            env = goal.env.decode()
            _check((not env or env in _BITS) and all(type(op) is Op for op in goal.dag))
            terms = tuple(_wire_term(op, env) for op in goal.dag)
            _indices(goal.src, len(terms))
            _indices(goal.dst, len(terms))
            roots = tuple(zip(goal.src, goal.dst, strict=True))
            facts = _items(goal.facts)
            if type(proof) is tuple:
                return replay_proof(Proof(1, terms, proof, roots, facts=facts), require_digests=False)
            _check(type(proof) is Proof and proof.roots == roots)
            _ir_limits(terms, facts)
            _check(repr((proof.terms, proof.facts)) == repr((terms, facts)))
            return replay_proof(proof, expected_contract_digest=sha256(goal.contract).digest(),
                                expected_env_digest=compute_live_env_digest(goal.env),
                                expected_source_digest=live_ir_digest(terms, goal.src, facts),
                                expected_replacement_digest=live_ir_digest(terms, goal.dst, facts))
        except _ERRORS:
            return None
