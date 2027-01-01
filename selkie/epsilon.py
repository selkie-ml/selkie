"""Rational error budgets for typed rewrite DAGs. KL is observed only at a sink."""
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
from math import ceil, exp, expm1, fsum, inf, isfinite, isqrt, log, log1p

from .w53_api import ALL_SAFETY_MASK, Bound, Cert, ErrorMode, SafetyMask

MAX_PARETO_POINTS = 8
BPB_PER_NAT = Fraction(37270415, 100000000)
MBPB_PER_NAT = 1000 * BPB_PER_NAT
BUCKET_NUM = 1 << 20
_ZERO = Fraction(0)
_ONE = Fraction(1)
_SCALE = 1 << 160


def _rational(x):
    if type(x) not in (int, Fraction):
        raise ValueError("expected rational operand")
    return Fraction(x)


def _up(x, scale=_SCALE):
    return Fraction(ceil(x * scale), scale)


def sqrt_upper(x):
    x = _rational(x)
    if x < 0:
        raise ValueError("negative radicand")
    a, b = isqrt(x.numerator), isqrt(x.denominator)
    if a*a == x.numerator and b*b == x.denominator:
        return Fraction(a, b)
    scale = _SCALE << max(0, (x.denominator.bit_length() - x.numerator.bit_length()) // 2)
    return Fraction(isqrt(int(x * scale**2)) + 1, scale)


def expm1_upper(x):
    """For |t| <= 1/2 the tail after degree 40 is bounded by 2 |t|^41/41!."""
    x = _rational(x)
    if not x:
        return _ZERO
    if x < -128:
        return -1 + Fraction(1, _SCALE)
    if x > 65536:
        raise ValueError("exponential exceeds rational resource limit")
    shifts = max(0, x.numerator.bit_length() - x.denominator.bit_length() + 2)
    scale = _SCALE << max(0, x.denominator.bit_length() - x.numerator.bit_length())
    t = _up(x / (1 << shifts), scale)
    term = total = t
    for i in range(2, 41):
        term = term * t / i
        total += term
    y = _up(total + 2 * abs(term * t) / 41, scale)
    for _ in range(shifts):
        y = _up(y * (2 + y), scale)
    return y


def exp_upper(x):
    return 1 + expm1_upper(x)


@lru_cache(maxsize=256)
def _log_unit(x, upper):
    # 1 <= x <= 2. log x = 2 atanh(t), 0 <= t <= 1/3.
    # Round each positive power outward on a fixed grid. The remaining
    # series is bounded by the geometric tail with the first denominator.
    t = (x - 1) / (x + 1)
    rounding = ceil if upper else int
    t = Fraction(rounding(t * _SCALE), _SCALE)
    y = t * t
    power = t
    total = _ZERO
    for k in range(1, 103, 2):
        total += power / k
        power = Fraction(rounding(power * y * _SCALE), _SCALE)
    if upper:
        return _up(2 * (total + power / (103 * (1 - y))))
    return 2 * total


def log1p_upper(x):
    y = 1 + _rational(x)
    if y <= 0:
        raise ValueError("logarithm outside domain")
    n = y.numerator.bit_length() - y.denominator.bit_length()
    mantissa = y / (Fraction(2) ** n)
    if mantissa < 1:
        mantissa *= 2
        n -= 1
    return _up(_log_unit(mantissa, True) + n * _log_unit(Fraction(2), n >= 0))


@lru_cache(maxsize=256)
def logit_err_to_kl_mbpb(eps: Fraction) -> Fraction:
    """Sharp logit-range KL envelope, with the quadratic bound near zero."""
    d = 2 * _rational(eps)
    if d < 0:
        raise ValueError("negative logit error")
    if not d:
        return _ZERO
    # F(g) is increasing for g >= 1. Use the same upper endpoint in
    # both terms. For large d avoid constructing exp(d) altogether:
    # log(g) <= d - log(d), 1/g <= 2d exp(-d) <= 2d / 2^floor(d).
    if d > 256:
        hi = d + log1p_upper(1 / d - 1) - 1 + 2 * d / (1 << min(int(d), 512))
    else:
        g = expm1_upper(d) / d
        hi = log1p_upper(g - 1) - 1 + 1 / g
    return MBPB_PER_NAT * min(_up(hi), d*d / 8)


def sink_kl_cert(cert: Cert, *, max_logit_mag=None) -> Cert:
    """Mark a terminal KL observation so it cannot re-enter a D_inf chain."""
    b = cert.b
    if cert.mode is ErrorMode.REL and max_logit_mag is not None:
        scale = _rational(max_logit_mag)
        if scale < 0:
            raise ValueError("negative logit magnitude")
        b *= scale
    elif cert.mode is not ErrorMode.ABS:
        raise ValueError("absolute logit bound required")
    return replace(cert, mode=ErrorMode.K, b=logit_err_to_kl_mbpb(b), norm="KL_MBPB")


def _pair(a, b):
    # Repeated self-fanout must not expand a shared DAG into a tree.
    pair = f"({len(a)}:{a}{b})"
    return pair if len(pair) <= 256 else "sha256:" + sha256(pair.encode()).hexdigest()


def _combine(a, b, src, dst, budget, norm, lineage, domain):
    delta = min(_ONE, a.delta + b.delta) if a.delta and b.delta else a.delta or b.delta
    return Cert(src, dst, budget, delta, a.mode, a.exact and b.exact and not (budget or delta),
                a.safety & b.safety, a.cost_ps + b.cost_ps, norm, lineage, domain, a.contract,
                _pair(a.provenance, b.provenance) if a.provenance or b.provenance else "")


def _interval(interval):
    if type(interval) not in (tuple, list) or len(interval) != 2:
        return False
    return all(type(v) in (Fraction, int) for v in interval) and interval[0] <= interval[1]


def _domain_interval(domain):
    if not isinstance(domain, str):
        return tuple(domain) if _interval(domain) else None
    try:
        tag, lo, hi = domain.split(":")
        if tag != "interval" or "e" in (lo + hi).lower():
            return None
        bounds = Fraction(lo), Fraction(hi)
        return bounds if bounds[0] <= bounds[1] else None
    except (ValueError, ZeroDivisionError):
        return None


def _lineages(a, b):
    names = set(a.lineage.split(",")) | set(b.lineage.split(","))
    return ",".join(sorted(names - {""}))


def compose_seq(a, b, *, domain_a=None, domain_b=None, f1_range=None, d2_interval=None,
                same_channel=False):
    if (a.dst != b.src or a.mode is not b.mode or a.contract != b.contract or a.norm != b.norm
            or domain_a is not None and a.domain != "TOP" and str(domain_a) != a.domain
            or a.mode is ErrorMode.K and (same_channel or a.norm == "KL_MBPB")):
        return None
    domain = a.domain if domain_a is None else str(domain_a)
    if b.domain != "TOP":
        if domain not in ("TOP", b.domain):
            return None
        domain = b.domain
        if b.domain.startswith("interval:"):
            required = _domain_interval(b.domain)
            if required is None or any(_domain_interval(t) != required
                                       for t in (domain_b, d2_interval) if t is not None):
                return None
            domain_b = required
        elif a.domain != b.domain or a.b or any(v is not None for v in (domain_b, d2_interval, f1_range)):
            return None
    if domain_b is not None or d2_interval is not None or f1_range is not None:
        targets = [_domain_interval(v) for v in (domain_b, d2_interval) if v is not None]
        if not targets or not _interval(f1_range) or a.mode is ErrorMode.K:
            return None
        lo, hi = f1_range
        if a.mode is ErrorMode.REL:
            corners = [v * (1 + e) for v in (lo, hi) for e in (-a.b, a.b)]
            lo, hi = min(corners), max(corners)
        else:
            lo, hi = lo - a.b, hi + a.b
        if any(not _interval(t) or lo < t[0] or hi > t[1] for t in targets):
            return None
    budget = a.b + b.b
    if a.mode is ErrorMode.REL:
        budget += a.b * b.b
    lineage = _lineages(a, b) if a.lineage and b.lineage else ""
    return _combine(a, b, a.src, b.dst, budget, a.norm, lineage, domain)


def compose_par(a, b, *, norm="INF", independent=True):
    if a.mode is not b.mode or a.contract != b.contract or a.domain != b.domain:
        return None
    if a.mode is ErrorMode.K:
        left, right = set(a.lineage.split(",")), set(b.lineage.split(","))
        if (independent is not True or "" in left or "" in right or a.norm != b.norm
                or not left.isdisjoint(right)):
            return None
        norm = a.norm
        budget = a.b + b.b
    elif a.mode is ErrorMode.REL:
        budget = a.b + b.b + a.b * b.b
    elif a.norm != norm or b.norm != norm:
        return None
    elif norm == "INF":
        budget = max(a.b, b.b)
    elif norm == "L2":
        budget = sqrt_upper(a.b**2 + b.b**2)
    elif norm == "L1":
        budget = a.b + b.b
    else:
        return None
    return _combine(a, b, _pair(a.src, b.src), _pair(a.dst, b.dst), budget, norm,
                    _lineages(a, b), a.domain)


def lift_context(c, L, *, fanout=1, cross_term=_ZERO, context_reads_input=False, scan_steps=1,
                 rel_to_abs_scale=None, certified_postproc=False, independent_steps=False):
    if (type(L) not in (int, Fraction) or L < 0 or type(fanout) is not int or fanout < 1
            or type(scan_steps) is not int or scan_steps < 1
            or type(cross_term) not in (int, Fraction) or cross_term < 0):
        return None
    mode, b = c.mode, c.b
    if mode is ErrorMode.K:
        if (L != 1 or context_reads_input or certified_postproc is not True or fanout != 1
                or scan_steps > 1 and independent_steps is not True or cross_term):
            return None
    if mode is ErrorMode.REL and rel_to_abs_scale is not None:
        if type(rel_to_abs_scale) not in (int, Fraction) or rel_to_abs_scale < 0:
            return None
        mode, b = ErrorMode.ABS, b * rel_to_abs_scale
    uses = scan_steps * fanout
    if uses == L == 1 and not cross_term and mode is c.mode:
        return c
    # A scan injects b at each step. An ordinary context applies L once.
    if scan_steps == 1:
        per_use = L * b
    elif mode is ErrorMode.REL:
        if L == 0:
            per_use = b
        elif L == 1:
            per_use = (1 + b)**scan_steps - 1
        else:
            per_use = _ZERO
            for _ in range(scan_steps):
                per_use = (1 + b) * (1 + L * per_use) - 1
    elif L == 1:
        per_use = scan_steps * b
    else:
        per_use = b * (L**scan_steps - 1) / (L - 1)
    budget = ((1 + per_use)**fanout - 1 if mode is ErrorMode.REL else fanout * per_use) + cross_term
    return replace(c, mode=mode, b=budget, delta=min(_ONE, uses*c.delta), exact=c.exact and not budget)


def lift_exact(src, dst, *, cost_ps=0, mode=ErrorMode.ABS, safety=ALL_SAFETY_MASK):
    return Cert(src, dst, _ZERO, _ZERO, mode, True, safety, cost_ps)


def bucket_upper(b: Fraction) -> Fraction:
    return _up(b, BUCKET_NUM)


def _interface(p):
    return p.src, p.dst, p.mode, p.norm, p.lineage, p.domain, p.contract


def _dominates(p, q):
    return (_interface(p) == _interface(q) and p.b <= q.b and p.delta <= q.delta
            and p.cost_ps <= q.cost_ps and p.safety & q.safety == q.safety
            and (p.exact or not q.exact))


def pareto_prune(points):
    frontier = []
    for p in points:
        if not any(_dominates(q, p) for q in frontier):
            frontier = [q for q in frontier if not _dominates(p, q)]
            frontier.append(p)
    if len(frontier) <= MAX_PARETO_POINTS:
        return tuple(frontier)
    # Each bucket retains one real witness, including its own cost and delta.
    # Keep the cheapest witness and sample the remaining error range evenly.
    buckets = {}
    for p in sorted(frontier, key=lambda p: (p.cost_ps, p.delta, p.b, p.provenance)):
        key = (_interface(p), p.safety, bucket_upper(p.b))
        if key in buckets:
            buckets[key] = replace(buckets[key], b=key[-1])
        else:
            buckets[key] = p
    keep, *rest = buckets.values()
    rest.sort(key=lambda p: (p.b, p.delta, p.cost_ps))
    n = MAX_PARETO_POINTS - 1
    if len(rest) > n:
        rest = [rest[i * (len(rest)-1) // (n-1)] for i in range(n)]
    return pareto_prune((keep, *rest))


def pareto_join(A, B):
    return pareto_prune((*A, *B))


def pareto_meet(A, B):
    B = tuple(B)
    return pareto_prune(replace(a, b=max(a.b, b.b), delta=max(a.delta, b.delta),
                                cost_ps=max(a.cost_ps, b.cost_ps), safety=a.safety & b.safety,
                                exact=a.exact and b.exact,
                                provenance=_pair(a.provenance, b.provenance))
                        for a in A for b in B if _interface(a) == _interface(b))


def admits_plan(cert: Cert, *, max_b: Fraction, max_delta: Fraction = _ZERO,
                required_safety: SafetyMask = ALL_SAFETY_MASK, max_cost_ps: int | None = None) -> bool:
    return (cert.safety & required_safety == required_safety and cert.b <= max_b
            and cert.delta <= max_delta and (max_cost_ps is None or cert.cost_ps <= max_cost_ps))


def valid_bound(bound):
    """Validate an externally supplied judgment before using it in a plan."""
    return (type(bound) is Bound and bound.mode in ("BIT", "BOUND") and bound.domain == "TOP"
            and type(bound.rel) is Fraction and bound.rel >= 0
            and type(bound.kl_mbpb) is Fraction and bound.kl_mbpb >= 0
            and type(bound.ulp) is int and bound.ulp >= 0
            and type(bound.safety) is SafetyMask and not int(bound.safety) & ~int(ALL_SAFETY_MASK)
            and (bound.mode != "BIT" or bound.rel == bound.kl_mbpb == bound.ulp == 0))


def _exact_node(src, dst, *, proof=None, goal=None, proof_bound=None, safety=ALL_SAFETY_MASK, **options):
    """Only reflexivity is intrinsic. Non-reflexive nodes require live proof replay."""
    if proof_bound is not None or proof is not None:
        if proof is None:
            return None
        from .proof_kernel import ProofKernel, compute_live_env_digest, live_ir_digest, replay_proof
        if goal is not None:
            bound = ProofKernel().replay(goal, proof)
            if not valid_bound(bound) or bound.mode != "BIT":
                return None
            r0 = proof.roots[0]
            if len(proof.roots) != 1 or (src, dst) != (proof.terms[r0[0]].op, proof.terms[r0[1]].op):
                return None
        else:
            if not getattr(proof, "roots", None) or len(proof.roots) != 1:
                return None
            r0 = proof.roots[0]
            s_i, d_i = zip(*proof.roots, strict=True)
            env_name = proof.terms[0].env if proof.terms else ""
            bound = replay_proof(proof,
                                 expected_source_digest=live_ir_digest(proof.terms, s_i, proof.facts),
                                 expected_replacement_digest=live_ir_digest(proof.terms, d_i, proof.facts),
                                 expected_contract_digest=proof.contract_digest,
                                 expected_env_digest=compute_live_env_digest(env_name.encode()) if env_name else None)
            if not valid_bound(bound) or bound.mode != "BIT":
                return None
            if (src, dst) != (proof.terms[r0[0]].op, proof.terms[r0[1]].op):
                return None
        safety &= bound.safety
    elif src != dst:
        return None
    return lift_exact(src, dst, safety=safety, **options)


@dataclass(frozen=True, slots=True)
class EpsNode:
    kind: str
    inputs: tuple[int, ...] = ()
    params: tuple[tuple[str, object], ...] = ()


_OPS = {"seq": (2, compose_seq), "par": (2, compose_par), "lift": (1, lift_context),
        "sink": (1, sink_kl_cert), "join": (2, pareto_join), "meet": (2, pareto_meet),
        "exact": (0, _exact_node)}


def replay_eps_dag(nodes, roots, *, compute_digest=False):
    """Return root values, optionally paired with a digest of the complete recipe.

    Join and meet produce frontiers. Subsequent operations map over their
    bounded Cartesian product. Invalid recipes reject without partial results.
    """
    try:
        return _replay(nodes, roots, compute_digest)
    except (ValueError, TypeError, ArithmeticError, LookupError, AttributeError):
        return None


def _replay(nodes, roots, compute_digest):
    memo = []
    h = sha256() if compute_digest else None
    for i, node in enumerate(nodes):
        if isinstance(node, EpsNode):
            kind, refs, params = node.kind, node.inputs, node.params
        else:
            kind, refs, params = node
        if type(refs) is not tuple or any(type(j) is not int or not 0 <= j < i for j in refs):
            return None
        if h is not None:
            h.update(repr((kind, refs, params)).encode())
        if kind == "leaf" and not refs:
            value = params if isinstance(params, Cert) else dict(params)["cert"]
            if not isinstance(value, Cert):
                return None
        elif kind in _OPS:
            arity, op = _OPS[kind]
            if len(refs) != arity:
                return None
            args = [memo[j] for j in refs]
            if kind in ("join", "meet"):
                args = [(v,) if isinstance(v, Cert) else v for v in args]
                value = op(*args, **dict(params))
            elif any(type(v) is tuple for v in args):
                choices = product(*((v,) if isinstance(v, Cert) else v for v in args))
                options = dict(params)
                value = pareto_prune(c for row in choices if (c := op(*row, **options)) is not None)
            else:
                value = op(*args, **dict(params)) if params else op(*args)
            if value is None:
                return None
        else:
            return None
        memo.append(value)
    roots = tuple(roots)
    if any(type(j) is not int or not 0 <= j < len(memo) for j in roots):
        return None
    values = tuple(memo[j] for j in roots)
    if h is None:
        return values
    h.update(repr(roots).encode())
    return values, h.digest()


def kl_metrics_stable(cand_logits, ref_logits):
    """One logit vector. Center before taking the second-order exponential remainder."""
    a, b = tuple(map(float, cand_logits)), tuple(map(float, ref_logits))
    if len(a) != len(b):
        raise ValueError("shape mismatch")
    if not a or not all(map(isfinite, a + b)):
        return dict(kl_nats=inf, kl_bpb=inf, kl_mbpb=inf, tv=inf, max_abs=inf)

    def probs(x):
        peak = max(x)
        centered = [v - peak for v in x]
        weights = [exp(v) for v in centered]
        total = fsum(weights)
        normalizer = log(total)
        return [w / total for w in weights], [v - normalizer for v in centered], centered

    def remainder(z):
        if abs(z) < .001:
            return z*z * (.5 + z * (1/6 + z * (1/24 + z * (1/120 + z/720))))
        return expm1(z) - z

    p, lp, centered_b = probs(b)
    q, lq, centered_a = probs(a)
    errors = [x - y for x, y in zip(a, b)]
    peak_error = max(map(abs, errors))
    # Preserve tiny raw differences on a common scale. For a large shift
    # subtract each vector's own peak first, even in the remainder path.
    if peak_error >= .01:
        errors = [x - y for x, y in zip(centered_a, centered_b)]
    if all(abs(e) < .02 for e in errors):
        mean = fsum(w * e for w, e in zip(p, errors))
        kl = log1p(fsum(w * remainder(e - mean) for w, e in zip(p, errors)))
    else:
        kl = max(0., fsum(w * (x - y) for w, x, y in zip(p, lp, lq) if w))
    return dict(kl_nats=kl, kl_bpb=float(BPB_PER_NAT)*kl, kl_mbpb=float(MBPB_PER_NAT)*kl,
                tv=.5*fsum(abs(x - y) for x, y in zip(p, q)), max_abs=peak_error)
