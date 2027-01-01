"""Symbolic, CPU-only region optimization and Wave 53 proof interchange."""
from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass, replace
from enum import Enum, IntFlag
from fractions import Fraction
from hashlib import sha256
from importlib import import_module
import json
from math import ceil, isfinite
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from typing import Literal, Protocol

from ..contracts import VerificationError, require
from .algebraic_elim import (
    MLARegion, SharedPrefixRegion, certify_arithmetic_site, certify_matrix_chain,
    certify_mla_absorption, certify_rmsnorm_gamma_fold, lower_elimination,
    plan_algebraic_elimination, plan_mla_absorption, plan_prefix_factoring, verify_elimination,
)
from .fusion_cost import M5_ULTRA_CARBON_REFERENCE
from .io_floor import (
    QuantizedGemm, attention_io_floor, dram_cut_fast_memory_bytes, elementwise_chain_io_floor,
    packed_weight_bytes, quantized_gemm_io_floor,
)
from .physical_pricing import read_bandwidth_gbs, roundtrip_us
from .rewrite_search import (
    BoundedEGraph, CostModel, PriceResult, RewriteRule, Term, TOP_DOMAIN,
    W53_MAX_ROUNDS, W53_MAX_ECLASSES, W53_MAX_ENODES, W53_MAX_APPROX_EDGES,
    W53_HARD_MAX_PROPOSALS, W53_MAX_EXACT_SHARED_VARS_PER_CC, extract_dag_cse_cost,
)


# Stage 4 replaces the standalone structural fallback once A0 merges.
class SafetyMask(IntFlag):
    NO_OVERFLOW = 1
    NO_UNMODELED_FTZ = 2
    SIGNED_ZERO_POLICY = 4
    NAN_PAYLOAD_POLICY = 8
    ZERO_MUL_NAN_GUARDED = 16
    NO_INDETERMINATE_ARITH = 32
    NO_CLAMP_SATURATION = 64
    SINGLE_ROUNDING_FIDELITY = 128
    PADDING_IDENTITY_EXACT = 256
    ALL = (1 << 9) - 1


ALL_SAFETY_MASK = REQUIRED_SAFETY_MASK = SafetyMask.ALL


class ErrorMode(str, Enum):
    BIT = "BIT"
    ABS = "ABS"
    REL = "REL"
    K = "K"
    BOUND = "REL"


class CheckStatus(str, Enum):
    PROVED = "PROVED"
    REFUTED = "REFUTED"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class Cert:
    src: str
    dst: str
    b: Fraction
    delta: Fraction
    mode: ErrorMode
    exact: bool
    safety: SafetyMask
    cost_ps: int = 0
    norm: str = "INF"
    lineage: str = ""
    domain: str = TOP_DOMAIN
    contract: bytes = b""
    provenance: str = ""

    def __post_init__(self):
        require(isinstance(self.b, Fraction) and self.b >= 0 and isinstance(self.delta, Fraction)
                and 0 <= self.delta <= 1 and type(self.exact) is bool
                and isinstance(self.safety, SafetyMask) and isinstance(self.mode, ErrorMode)
                and type(self.cost_ps) is int and self.cost_ps >= 0
                and not (self.exact and (self.b or self.delta)), "invalid certificate budget")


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


ProofStep = Step


@dataclass(frozen=True, slots=True)
class _ApiTerm:
    op: str
    attrs: tuple[tuple[str, object], ...]
    args: tuple[int, ...]
    typ: str
    effect: str
    projection: str = ""
    env: str = ""


@dataclass(frozen=True, slots=True)
class Proof:
    version: int
    terms: tuple[_ApiTerm, ...]
    steps: tuple[ProofStep, ...]
    roots: tuple[tuple[int, int], ...]
    source_digest: bytes = b""
    replacement_digest: bytes = b""
    contract_digest: bytes = b""
    env_digest: bytes = b""
    facts: tuple[tuple[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class Bound:
    mode: Literal["BIT", "BOUND"]
    rel: Fraction
    kl_mbpb: Fraction
    ulp: int
    safety: SafetyMask = SafetyMask(0)
    domain: str = TOP_DOMAIN


@dataclass(frozen=True, slots=True)
class Result:
    status: CheckStatus
    receipt: bytes
    reason: str = ""


class Kernel(Protocol):
    def replay(self, goal: Goal, proof: Proof | tuple[Step, ...]) -> Bound | None: ...


class Checker(Protocol):
    def check(self, goal: Goal, proof: Proof | tuple[Step, ...], seed: int, trials: int) -> Result: ...


_LOCAL = SimpleNamespace(SafetyMask=SafetyMask, ErrorMode=ErrorMode, CheckStatus=CheckStatus,
                         Cert=Cert, Op=Op, Goal=Goal, Step=Step, ProofStep=Step, Term=_ApiTerm,
                         Proof=Proof, Bound=Bound, Result=Result, Kernel=Kernel, Checker=Checker,
                         ALL_SAFETY_MASK=SafetyMask.ALL, REQUIRED_SAFETY_MASK=SafetyMask.ALL)


def load_w53_api(module=None):
    if module is not None:
        return module
    name = "selkie.w53_api"
    if sys.modules.get(name) is not None:
        return sys.modules[name]
    if (Path(__file__).resolve().parents[1] / "w53_api.py").is_file():
        return import_module(name)
    return _LOCAL


def admits_plan(proof, safety_mask, *, max_eps=Fraction(0)):
    return _admit(proof, safety_mask, max_eps, external=False)


def _admit(proof, mask, max_eps, *, external):
    api = load_w53_api()
    if not isinstance(mask, (SafetyMask, api.SafetyMask)) or int(mask) != int(api.ALL_SAFETY_MASK):
        return False
    try:
        return _replay(proof, Fraction(max_eps), external)
    except (TypeError, ValueError, ArithmeticError, LookupError, AttributeError, RecursionError):
        return False


def _replay(proof, budget, external):
    """Reconstruct the immutable syntax and replay the selected derivation in order."""
    def index(i, size):
        return type(i) is int and 0 <= i < size

    require(type(proof.version) is int and proof.version == 1 and proof.steps
            and all(type(items) is tuple for items in
                    (proof.terms, proof.steps, proof.roots, proof.facts))
            and len(proof.roots) == 1, "invalid proof")
    facts = dict(proof.facts)
    require(len(facts) == len(proof.facts) and type(facts["safety"]) is int
            and facts["safety"] == int(SafetyMask.ALL) and facts["domain"] == TOP_DOMAIN
            and type(facts["tree"]) is bool, "invalid obligations")
    for field in ("eps", "max_eps"):
        pair = facts[field]
        require(type(pair) is tuple and len(pair) == 2 and all(type(x) is int for x in pair)
                and pair[0] >= 0 and pair[1] > 0, "invalid rational")
    declared = Fraction(*facts["max_eps"])
    contract = _wire({"mode": "ABS", "max_eps": str(declared)})
    require(sha256(contract).digest() == proof.contract_digest, "invalid contract")
    terms = []
    for t in proof.terms:
        require(t.env == "fp32" and type(t.args) is tuple and all(index(j, len(terms)) for j in t.args)
                and len(dict(t.attrs)) == len(t.attrs), "invalid syntax")
        attrs = dict(t.attrs)
        domain = attrs.pop("__w53_domain", TOP_DOMAIN)
        pairs = tuple((k.removeprefix("__w53_") if k.startswith("__w53___w53_") else k, v)
                      for k, v in attrs.items())
        projection = None if t.projection == "" else int(t.projection)
        require(projection is None or str(projection) == t.projection, "invalid projection")
        terms.append(Term(t.op, tuple(terms[j] for j in t.args), pairs, t.typ, t.effect,
                          projection, domain))
    src, dst = proof.roots[0]
    require(index(src, len(terms)) and index(dst, len(terms)), "invalid root")
    for i, digest in ((src, proof.source_digest), (dst, proof.replacement_digest)):
        require(digest == sha256(repr((proof.terms, (i,), proof.facts)).encode()).digest(),
                "unbound root")
    require(proof.env_digest == sha256(b"fp32").digest(), "invalid environment")
    basis = {r.rule_id: r for r in build_w53_rules()}
    charges, bounds, used = [], [], set()
    for i, step in enumerate(proof.steps):
        require(index(step.lhs, len(terms)) and index(step.rhs, len(terms))
                and type(step.deps) is tuple and all(index(j, i) for j in step.deps),
                "invalid step references")
        lhs, rhs = terms[step.lhs], terms[step.rhs]
        require(_same(lhs, rhs) and lhs.unconditional and rhs.unconditional, "restricted proof")
        used.update(step.deps)
        deps = [proof.steps[j] for j in step.deps]
        costs = {k: v for j in step.deps for k, v in charges[j].items()}
        w = json.loads(step.witness)
        require(type(w) is dict and _wire(w) == step.witness
                and w.get("domain", TOP_DOMAIN) == TOP_DOMAIN, "invalid witness")
        tag = step.rule
        if tag == "REFL":
            require(not deps and not w and step.lhs == step.rhs, "invalid reflexivity")
        elif tag == "SYM":
            p, = deps
            require(not costs and not w and (p.rhs, p.lhs) == (step.lhs, step.rhs), "invalid symmetry")
        elif tag == "TRANS":
            p, q = deps
            require(not w and (p.lhs, p.rhs, q.rhs) == (step.lhs, q.lhs, step.rhs),
                    "invalid transitivity")
        elif tag == "CONG" or tag == "APPROX" and deps:
            require(bool(costs) == (tag == "APPROX") and lhs._descriptor == rhs._descriptor
                    and tuple(p.lhs for p in deps) == proof.terms[step.lhs].args
                    and tuple(p.rhs for p in deps) == proof.terms[step.rhs].args,
                    "invalid contextual derivation")
            if tag == "CONG":
                require(not w, "invalid congruence")
            else:
                require(set(w) == {"bound", "data"} and w["data"] == [], "invalid context")
        else:
            require(tag in ("RULE", "APPROX") and not deps and type(w["name"]) is str
                    and w["name"], "invalid rule step")
            name = w["name"]
            if tag == "RULE":
                require(set(w) == {"name"} and name != "A.chain", "invalid equality")
            else:
                require(set(w) == {"name", "bound", "data"} and type(w["bound"]) is str
                        and isinstance(w["data"], list) and len(w["data"]) == 1, "invalid edge")
                costs[i] = Fraction(w["bound"])
                require(costs[i] >= 0, "negative error")
            if name == "A.chain":
                plan, result = _chain_candidate(lhs)
                require(plan and result == rhs and costs[i] == _RULE_EPS
                        and _wire(w["data"]) == _wire([plan.order]), "invalid chain witness")
            elif name in basis:
                rule = basis[name]
                require(rule.match(lhs) == rhs and (rule.relation == "bit") == (tag == "RULE"),
                        "rule does not match")
                if tag == "APPROX":
                    require(costs[i] == rule.eps_bound and w["data"] == [rule.contract],
                            "invalid numerical contract")
            else:
                require(external, "unknown rule requires kernel replay")
        bound = (sum((bounds[j] for j in step.deps), Fraction(0))
                 if facts["tree"] and deps else sum(costs.values(), Fraction(0)))
        if tag == "APPROX":
            require(str(bound) == w["bound"], "incorrect error bound")
        charges.append(costs)
        bounds.append(bound)
    last = proof.steps[-1]
    return (used == set(range(len(proof.steps) - 1)) and (last.lhs, last.rhs) == (src, dst)
            and facts["eps"] == bounds[-1].as_integer_ratio() and bounds[-1] <= min(budget, declared))


@dataclass(frozen=True, slots=True)
class ChainPlan:
    dims: tuple[int, ...]
    order: object
    flops: int
    intermediate_bytes: int
    certificate: object | None = None

    @property
    def cost(self):
        return self.flops // 2


def plan_matrix_chain_dp(dims, *, unit_bytes=4, arrays=None, private=True, rounding_free=True,
                         tile=1, cost_profile=None):
    """Minimize scalar multiplies, then intermediate bytes, retaining left ties."""
    dims = tuple(dims)
    k = len(dims) - 1
    require(k >= 2 and all(type(v) is int and v > 0 for v in (*dims, unit_bytes, tile)),
            "invalid chain dimensions")
    require(private and rounding_free and all(d % tile == 0 for d in dims), "unsafe chain")
    dp = {(i, i + 1): (0, 0, i) for i in range(k)}
    for length in range(2, k + 1):
        for i in range(k - length + 1):
            j = i + length
            candidates = []
            for mid in range(j - 1, i, -1):
                a, x, left = dp[i, mid]
                b, y, right = dp[mid, j]
                size = unit_bytes * dims[i] * dims[j] if length < k else 0
                candidates.append((a + b + 2 * dims[i] * dims[mid] * dims[j],
                                   x + y + size, (left, right)))
            dp[i, j] = min(candidates, key=lambda c: c[:2])
    flops, size, order = dp[0, k]
    cert = None
    if arrays is not None:
        require(k == 3, "array certification requires three matrices")
        cert = certify_matrix_chain(*dims, arrays=arrays, unit_bytes=unit_bytes, private=private,
                                    rounding_free=rounding_free, tile=tile, cost_profile=cost_profile)
    return ChainPlan(dims, order, flops, size, cert)


def _q4_metadata(a):
    return (type(a.get("bits")) is int and a["bits"] == 4
            and type(a.get("group_size")) is int and a["group_size"] > 0)


class SelkieDagCostModel:
    """Single-token roofline prices with a cold, per-instance geometry cache."""

    def __init__(self, profile=M5_ULTRA_CARBON_REFERENCE):
        self.profile = profile
        self.fast = dram_cut_fast_memory_bytes(profile)
        self.cache = {}

    def price(self, term):
        a = dict(term.attrs)
        op = term.op
        if op in ("input", "weight", "constant", "view", "tuple", "project"):
            return PriceResult(0)
        n, k, m = a.get("n", 1), a.get("k", 1), a.get("m", 1)
        if op in ("q4_affine", "q4_factored"):
            require(_q4_metadata(a) and all(type(v) is int and v > 0
                                           for v in (m, a.get("n"), a.get("k"))),
                    "invalid Q4 geometry")
        bits = a.get("bits", 16)
        group = a.get("group_size", 64) if bits == 4 else None
        context, heads, kv = a.get("context", 1), a.get("heads", 1), a.get("kv_heads", 1)
        key = (op, m, n, k, bits, group, context, heads, kv, len(term.children),
               a.get("rotary_dim"), a.get("head_dim"), a.get("dims"), a.get("gamma"))
        if key not in self.cache:
            self.cache[key] = self._price(op, a, m, n, k, bits, group, context, heads, kv,
                                          len(term.children))
        return self.cache[key]

    def _price(self, op, a, m, n, k, bits, group, context, heads, kv, arity):
        p = self.profile
        extra, rate = 0., p.vector_tflops
        if op in ("linear", "q4_affine", "q4_factored", "matmul"):
            scale_bits = 32 if group else 0
            weights = packed_weight_bytes(n, k, bits, group_size=group, scale_bits=scale_bits)
            gemm = QuantizedGemm(m, n, k, 2, 2, bits, group, scale_bits)
            size = quantized_gemm_io_floor(gemm, fast_memory_bytes=self.fast).io_floor_bytes
            flops, rate = 2 * m * n * k, p.matrix_tops
            if op == "q4_affine":
                flops += 2 * n * k
                extra = roundtrip_us(m * k * 2, p, pressure_bytes=weights)
            elif op == "q4_factored":
                flops += 2 * n * ceil(k / group)
        elif op == "attention":
            dim = a.get("head_dim", 128)
            size = attention_io_floor(batch=1, query_len=1, past_len=context - 1, n_q_heads=heads,
                                      n_kv_heads=kv, head_dim_k=dim, head_dim_v=dim,
                                      fast_memory_bytes=self.fast, kv_commit=True).io_floor_bytes
            flops, rate = 4 * heads * dim * context, p.matrix_tops
        elif op.startswith("mla_"):
            absorbed = op.endswith("_absorbed")
            # Each half reads either its expanded history or one latent stream.
            width = k if absorbed else heads * n
            size = 2 * (context * width + heads * n * k)
            flops = 2 * heads * (context * (k if absorbed else n * k) + n * k)
            rate = p.matrix_tops
        elif op == "matrix_chain":
            dims = a["dims"]
            products = [self.price(_term("matmul", m=dims[0], k=dims[i], n=dims[i + 1]))
                        for i in range(1, len(dims) - 1)]
            return PriceResult(sum(v.cost_ps for v in products), sum(v.bytes for v in products),
                               sum(v.flops for v in products), max(v.sram_bytes for v in products))
        else:
            width = a["rotary_dim"] if op == "rope_partial" else n
            param = 2 * width if op == "rmsnorm" and a.get("gamma") else 0
            size = elementwise_chain_io_floor(2 * width * arity, 2 * width,
                                              param_bytes=param).io_floor_bytes
            flops = width * (5 if op == "rmsnorm" else 1)
        # Streaming a decode layer displaces the weights and history between tokens.
        # Short-lived activation vectors can still hit the outer cache.
        pressure = 2 * p.l2_bytes if rate == p.matrix_tops else 0
        bw = read_bandwidth_gbs(size, p, pressure_bytes=pressure)
        us = p.issue_us + max(size / (1000 * bw), flops / (1e6 * rate)) + extra
        return PriceResult(round(us * 1_000_000), size, flops, min(2 * m * n, p.tg_mem_bytes))


def _term(op, *children, typ="bf16", **attrs):
    return Term(op, children, tuple(attrs.items()), typ)


def _update(t, *, op=None, children=None, **attrs):
    return replace(t, op=op or t.op, children=t.children if children is None else children,
                   attrs=tuple((dict(t.attrs) | attrs).items()))


def _same(t, x):
    return (t.type_key, t.effect_key, t.projection, t.domain) == (
        x.type_key, x.effect_key, x.projection, x.domain)


def _pure(t):
    return t.effect_key in ("", "pure") and t.domain == TOP_DOMAIN


def _identity(t):
    if len(t.children) != 1 or not _pure(t):
        return None
    x, = t.children
    if _same(t, x):
        return x


def _slice(t):
    if not t.children or not _pure(t):
        return None
    if t.op == "slice" and len(t.children) == 1:
        x, = t.children
        a = dict(t.attrs)
        n = a.get("n")
        if (x.op == "linear" and _same(t, x) and a.get("start", 0) == 0
                and type(n) is int and 0 < n <= dict(x.attrs).get("n", 0)):
            return _update(x, n=n)
    if t.op == "dead_output" and dict(t.attrs).get("live") == 0:
        x = t.children[0]
        pending, seen = list(t.children[1:]), set()
        while pending:
            child = pending.pop()
            if not _pure(child):
                return None
            if child.key not in seen:
                seen.add(child.key)
                pending.extend(child.children)
        if _same(t, x):
            return x


def _cancel(t):
    if len(t.children) != 1 or not _pure(t):
        return None
    inner, = t.children
    if inner.op != t.op or len(inner.children) != 1 or not _pure(inner):
        return None
    x, = inner.children
    if not _same(t, x):
        return None
    if t.op == "cast":
        if (x.type_key, inner.type_key) in {("bf16", "fp32"), ("fp16", "fp32"),
                                          ("f16", "f32"), ("f32", "f64")}:
            return x
    elif t.attrs == inner.attrs:
        axes = dict(t.attrs).get("axes", (1, 0))
        if sorted(axes) == list(range(len(axes))) and all(axes[j] == i for i, j in enumerate(axes)):
            return x


def _constant(t):
    if (len(t.children) != 2 or not _pure(t)
            or any(c.op != "constant" or c.children or not _same(t, c) for c in t.children)):
        return None
    a, b = (dict(c.attrs).get("value") for c in t.children)
    if type(a) is type(b) is int and t.type_key in ("int", "i32", "i64"):
        value = a + b if t.op == "add" else a * b
        if -(1 << 31) <= value < (1 << 31):
            return replace(t, op="constant", children=(), attrs=(("value", value),))


def _gamma(t):
    a = dict(t.attrs)
    if not _static(t) or len(t.children) != 1:
        return None
    x, = t.children
    norm = dict(x.attrs)
    if (x.op != "rmsnorm" or not _pure(x) or not norm.get("gamma") or norm.get("subtract_mean")
            or norm.get("beta") or "folded_gamma" in a):
        return None
    if type(a.get("bits")) is not int or a["bits"] <= 0:
        return None
    if t.op in ("q4_affine", "q4_factored") or a["bits"] == 4:
        if not _q4_metadata(a) or not all(norm.get(k) is True for k in
                                          ("group_constant", "positive", "power_of_two")):
            return None
    return _update(t, children=(_update(x, gamma=False),), folded_gamma=norm["gamma"])


def _static(t):
    a = dict(t.attrs)
    return _pure(t) and a.get("static") is True and a.get("bounded") is True


def _scale(t):
    if len(t.children) != 1:
        return None
    x, = t.children
    outer = t.op == "scale"
    scale, linear = (t, x) if outer else (x, t)
    a = dict(linear.attrs)
    if a.get("bias") or a.get("has_bias") or a.get("bias_term") is not None:
        return None
    if (linear.op not in _LINEAR or not _static(linear) or scale.op != "scale" or not _pure(scale)
            or len(scale.children) != 1 or len(linear.children) != 1 or not _same(t, x)):
        return None
    s = dict(scale.attrs).get("value")
    if type(s) not in (int, float) or not isfinite(s) or s <= 0:
        return None
    if outer:
        return _update(linear, children=(_update(scale, children=linear.children,
                                                 n=dict(linear.attrs).get("k", 1)),))
    if "folded_scale" not in dict(linear.attrs):
        return _update(linear, children=scale.children, folded_scale=s)


_LINEAR = ("linear", "q4_affine", "q4_factored")
# B rules consume an explicit, region-level bound supplied by the symbolic workload.
# Without the bound the matcher cannot make a numerical claim.
_RULE_EPS = Fraction(1, 1 << 16)
DEFAULT_EPS_BUDGET = Fraction(1, 100)


def build_w53_rules():
    def rule(name, ops, fn, *, bounded=False):
        bounded = bounded or name.startswith("B")

        def match(t):
            if t.op not in ops or not _pure(t):
                return None
            if bounded and dict(t.attrs).get("error_contract") != "abs_2^-16":
                return None
            return fn(t)

        return RewriteRule(name, match, "approx" if bounded else "bit",
                           _RULE_EPS if bounded else Fraction(0),
                           "abs_2^-16" if bounded else None, ops)

    def quant(t):
        x = _identity(t)
        if x and x._descriptor == t._descriptor and dict(t.attrs).get("idempotent") is True:
            return x

    def rope(t):
        a = dict(t.attrs)
        if 0 < a.get("rotary_dim", 0) < a.get("n", 0) and a["rotary_dim"] % 2 == 0:
            return replace(t, op="rope_partial")

    def rope_zero(t):
        a = dict(t.attrs)
        if (a.get("position") == 0 and a.get("q_scale", 1) == 1 and a.get("mscale", 1) == 1
                and a.get("attention_factor", 1) == 1 and a.get("yarn_factor", 1) == 1
                and a.get("scale", 1) == 1 and a.get("scaling", "none") in ("none", None)
                and not a.get("rope_scaling") and a.get("signed_zero_safe") is True):
            return _identity(t)

    def hoist(t):
        a = dict(t.attrs)
        if _q4_metadata(a) and a.get("acc_dtype") == "fp32" and a.get("factored") is True:
            return replace(t, op="q4_factored")

    def mla(t):
        a = dict(t.attrs)
        if _static(t) and not a.get("fold_rope") and len(t.children) == 2:
            return replace(t, op=t.op + "_absorbed")

    return (
        rule("A1_DEAD_OUTPUT_SLICE", ("dead_output", "slice"), _slice),
        rule("A2_CAST_IDENTITY", ("cast",), _identity),
        rule("A3_CAST_CANCEL_LOSSLESS", ("cast",), _cancel),
        rule("A4_TRANSPOSE_INVOLUTION", ("transpose",), _cancel),
        rule("A5_DOUBLE_QUANT_COLLAPSE", ("quant",), quant),
        rule("A6_CONST_FOLD_IDENTITY", ("scale",), lambda t:
             _identity(t) if dict(t.attrs).get("value") == 1 else None),
        rule("A7_CONST_FOLD_SCALAR", ("add", "mul"), _constant),
        rule("A8_ROPE_IDENTITY_ZERO_POS", ("rope",), rope_zero),
        rule("A9_ROPE_PARTIAL_DIM_SPLIT", ("rope",), rope),
        rule("A10_Q4_ZERO_HOIST_FP32", ("q4_affine",), hoist, bounded=True),
        rule("A11_RESHAPE_IDENTITY", ("reshape",), lambda t:
             _identity(t) if dict(t.attrs).get("same_shape") is True else None),
        rule("A12_BROADCAST_VIEW", ("broadcast",), lambda t:
             replace(t, op="view") if dict(t.attrs).get("viewable") is True else None),
        rule("B1_RMSNORM_GAMMA_FOLD", _LINEAR, _gamma),
        rule("B2_MLA_QK_REBRACKET", ("mla_qk",), mla),
        rule("B3_MLA_PV_REBRACKET", ("mla_pv",), mla),
        rule("B4_LINEAR_SCALE_COMMUTE", ("scale",), _scale),
        rule("B5_SCALE_FOLD_WEIGHT", _LINEAR, _scale),
    )


STAGE1_MODELS = ("Qwen3-8B", "Qwen3-30B-A3B", "DeepSeek-V3 MLA", "Llama-3-8B",
                 "Q4 AWQ Decode Block")


def build_stage1_block(name):
    """One symbolic decode layer. Weights are descriptors, never dense arrays."""
    require(name in STAGE1_MODELS, "unknown decode block")
    # width, intermediate width, Q heads, KV heads, context, packed bits
    d, f, heads, kv, context, bits = {
        "Qwen3-8B": (4096, 12288, 32, 8, 16384, 16),
        "Qwen3-30B-A3B": (2048, 768, 32, 4, 6144, 4),
        "DeepSeek-V3 MLA": (7168, 18432, 128, 1, 4096, 16),
        "Llama-3-8B": (4096, 14336, 32, 8, 16384, 16),
        "Q4 AWQ Decode Block": (4096, 11008, 32, 8, 16384, 4),
    }[name]
    awq = name == STAGE1_MODELS[4]
    static = dict(static=True, bounded=True, error_contract="abs_2^-16")

    def linear(label, x, k, n):
        attrs = dict(weight=label, k=k, n=n, bits=bits, **static)
        if bits == 4:
            attrs["group_size"] = 64
        if awq:
            attrs.update(acc_dtype="fp32", group_size=128, factored=True)
        return _term("q4_affine" if awq else "linear", x, **attrs)

    def norm(x, label):
        return _term("rmsnorm", x, n=d, gamma=label, group_constant=True,
                     positive=True, power_of_two=True)

    x = _term("input", n=d)
    y = norm(_term("cast", _term("cast", x, typ="fp32", n=d), n=d), "attn")
    if name == STAGE1_MODELS[2]:
        latent = linear("kv_a", y, d, 512)
        q = linear("q_b", linear("q_a", y, d, 1536), 1536, heads * 192)
        q = _term("rope", q, n=192, rotary_dim=64, position=context - 1)
        attrs = dict(context=context, heads=heads, k=512, n=128, **static)
        qk = _term("mla_qk", q, latent, **attrs)
        attn = _term("mla_pv", _term("softmax", qk, n=context), latent, **attrs)
    else:
        q, k, v = (linear(tag, y, d, h * 128) for tag, h in (("q", heads), ("k", kv), ("v", kv)))
        attn = _term("attention", _term("rope", q, n=heads * 128, position=context - 1),
                     _term("rope", k, n=kv * 128, position=context - 1), v, n=heads * 128,
                     head_dim=128, heads=heads, kv_heads=kv, context=context)
    residual = _term("add", x, linear("o", attn, heads * 128, d), n=d)
    z = norm(residual, "ffn")
    if name == STAGE1_MODELS[1]:
        route = _term("topk", linear("router", z, d, 128), n=128, top_k=8)
        f *= 8
    gate, up = linear("gate", z, d, f), linear("up", z, d, f)
    down = linear("down", _term("swiglu", gate, up, n=f), f, d)
    if name == STAGE1_MODELS[1]:
        down = _term("combine_experts", down, route, n=d, top_k=8)
    return _term("add", residual, down, n=d)


@dataclass(frozen=True, slots=True)
class RegionOptResult:
    original: Term
    extracted: Term
    dag_hash: str
    cost_ps: int
    bytes: int
    flops: int
    sram_bytes: int
    duplicates: int
    exact_search: bool
    proof: Proof | None
    applied_rules: tuple[str, ...]
    stop_reason: str
    rounds: int
    peak_eclasses: int
    peak_enodes: int
    approx_edges: int
    timings_ms: dict[str, float]
    admitted: bool
    rejection_reason: str
    chain_plan: ChainPlan | None


def _wire(value):
    def encode(v):
        if isinstance(v, bytes):
            return {"bytes": b64encode(v).decode("ascii")}
        if isinstance(v, frozenset):
            return {"set": sorted(v)}
        raise TypeError("unsupported proof attribute")

    # JSON numbers preserve signed float zero and distinguish int/float/bool.
    # Arrays in the ABI represent tuples. Mutable containers are invalid Term attrs.
    return json.dumps(value, default=encode, separators=(",", ":"), allow_nan=False).encode()


def build_tier0_proof(terms, steps, roots, *, contract, facts):
    """Encode a typed derivation with explicit trusted premises and ordered ports.

    Only emit a receipt after live replay. Search-specific approximate edges
    cannot be converted to relative bounds by relabeling their witnesses.
    """
    from ..epsilon import valid_bound
    from ..proof_kernel import ProofKernel, compute_live_env_digest, live_ir_digest

    def encode(t):
        attrs = dict(t.attrs)
        if t.projection:
            attrs["projection"] = t.projection
        return api.Op(t.op, t.args, _wire(attrs), t.typ.encode(), t.effect.encode())

    api = load_w53_api()
    try:
        facts = tuple((k, int(v) if isinstance(v, (SafetyMask, api.SafetyMask)) else v)
                      for k, v in facts)
        if not contract or dict(facts).get("safety") != int(api.ALL_SAFETY_MASK):
            return None
        src, dst = zip(*roots, strict=True)
        goal = api.Goal(tuple(map(encode, terms)), src, dst, contract, terms[0].env.encode(),
                        _wire(dict(facts)))
        proof = api.Proof(1, terms, steps, roots, live_ir_digest(terms, src, facts),
                          live_ir_digest(terms, dst, facts), sha256(contract).digest(),
                          compute_live_env_digest(goal.env), facts)
        bound = ProofKernel().replay(goal, proof)
        if valid_bound(bound) and bound.safety == api.ALL_SAFETY_MASK:
            return goal, proof
    except (TypeError, ValueError, ArithmeticError, LookupError, AttributeError, RecursionError):
        pass
    return None


def _proof(result, mask, budget, *, tree=False):
    api = load_w53_api()
    ids = {t.key: i for i, t in enumerate(result.terms)}
    ops, terms = [], []
    env = b"fp32"
    for t in result.terms:
        args = tuple(ids[c.key] for c in t.children)
        projection = "" if t.projection is None else str(t.projection)
        typ = t.type_key
        attrs = {("__w53_" + k if k.startswith("__w53_") else k): v for k, v in t.attrs}
        if t.domain != TOP_DOMAIN:
            attrs["__w53_domain"] = t.domain
        terms.append(api.Term(t.op, tuple(attrs.items()), args, typ, t.effect_key, projection,
                              env.decode()))
        if projection:
            attrs["__w53_projection"] = t.projection
        ops.append(api.Op(t.op, args, _wire(attrs), typ.encode(), t.effect_key.encode()))

    def witness(s):
        w = {"name": s.rule_id} if s.rule_id else {}
        if s.domain != TOP_DOMAIN:
            w["domain"] = s.domain
        if s.kind == "APPROX":
            w.update(bound=str(s.eps_bound), data=s.data)
        elif s.data:
            w["data"] = s.data
        return _wire(w)

    steps = tuple(api.Step(s.kind, s.src_term_id, s.dst_term_id, s.premises, witness(s))
                  for s in result.proof_steps)
    last = steps[result.conclusion]
    src, dst = last.lhs, last.rhs
    facts = (("safety", int(mask)), ("domain", result.terms[src].domain),
             ("eps", result.eps_bound.as_integer_ratio()), ("max_eps", budget.as_integer_ratio()),
             ("tree", tree))
    contract = _wire({"mode": "ABS", "max_eps": str(budget)})
    goal = api.Goal(tuple(ops), (src,), (dst,), contract, env, _wire(dict(facts)))
    terms = tuple(terms)
    proof = api.Proof(1, terms, steps, ((src, dst),),
                      sha256(repr((terms, goal.src, facts)).encode()).digest(),
                      sha256(repr((terms, goal.dst, facts)).encode()).digest(),
                      sha256(contract).digest(), sha256(env).digest(), facts)
    return goal, proof


def _chain_candidate(t):
    a = dict(t.attrs)
    tile = a.get("tile", 1)
    if (t.op != "matrix_chain" or not _pure(t) or not t.unconditional
            or a.get("private") is not True or a.get("rounding_free") is not True
            or type(tile) is not int or tile <= 0 or any(d % tile for d in a["dims"])):
        return None, None
    plan = plan_matrix_chain_dp(a["dims"], tile=tile, private=a["private"],
                                rounding_free=a["rounding_free"])
    if len(t.children) != len(plan.dims) - 1 or a.get("error_contract") != "abs_2^-16":
        return plan, None

    def build(node):
        if type(node) is int:
            return t.children[node], node, node + 1
        left, start, mid = build(node[0])
        right, _, end = build(node[1])
        product = replace(t, op="matmul", children=(left, right),
                          attrs=(("m", plan.dims[start]), ("k", plan.dims[mid]),
                                 ("n", plan.dims[end])))
        return product, start, end

    return plan, build(plan.order)[0]


def _plan_chains(graph):
    plan = None
    for i in sorted(graph.terms, key=lambda v: graph.terms[v].key):
        if graph.terms[i].op == "matrix_chain":
            plan, dst = _chain_candidate(graph.terms[i])
            if dst is not None:
                graph.add_approx(i, dst, rule_id="A.chain", eps_bound=_RULE_EPS, contract=plan.order)
    return plan


def optimize_region(root_term, *, rules=None, cost_model: CostModel | None = None,
                    max_rounds=W53_MAX_ROUNDS, max_eclasses=W53_MAX_ECLASSES,
                    max_enodes=W53_MAX_ENODES, max_approx_edges=W53_MAX_APPROX_EDGES,
                    max_proposals=W53_HARD_MAX_PROPOSALS,
                    max_exact_shared_vars_per_cc=W53_MAX_EXACT_SHARED_VARS_PER_CC,
                    allow_approx=True, eps_budget=DEFAULT_EPS_BUDGET, safety_mask=SafetyMask.ALL,
                    seed=0, shuffle=False, checker=None, kernel=None, _tree=False):
    start = perf_counter_ns()
    model = cost_model if cost_model is not None else SelkieDagCostModel()
    budget = Fraction(eps_budget)
    graph = BoundedEGraph(max_rounds=max_rounds, max_eclasses=max_eclasses, max_enodes=max_enodes,
                          max_approx_edges=max_approx_edges, max_proposals=max_proposals,
                          max_exact_shared_vars_per_cc=max_exact_shared_vars_per_cc)
    rules = list(build_w53_rules() if rules is None else rules)
    rng = Random(seed) if shuffle else None
    if rng:
        rng.shuffle(rules)
    reason, proof, plan, result = "", None, None, None
    try:
        root_id = graph.add(root_term, rng=rng)
        plan = _plan_chains(graph)
        graph.saturate(rules)
    except VerificationError as exc:
        if str(exc) not in ("enode_cap", "eclass_cap", "proposal_cap", "approx_edge_cap"):
            raise
        graph.stop_reason = reason = str(exc)
    api = load_w53_api()
    if not isinstance(safety_mask, (SafetyMask, api.SafetyMask)) or int(safety_mask) != int(api.ALL_SAFETY_MASK):
        reason = "invalid or incomplete safety mask"
    mid = perf_counter_ns()
    if not reason:
        extract = graph.extract_naive_tree if _tree else graph.extract_dag_cse
        result = extract(root_id, model, allow_approx=allow_approx, eps_budget=budget)
        goal, proof = _proof(result, safety_mask, budget, tree=_tree)
        if not _admit(proof, safety_mask, budget, external=kernel is not None):
            reason = "proof replay or error budget failed"
        if not reason and kernel is not None:
            from ..epsilon import valid_bound
            bound = kernel.replay(goal, proof)
            if (type(bound) is not api.Bound or not valid_bound(bound)
                    or bound.safety != api.ALL_SAFETY_MASK
                    or bound.domain != TOP_DOMAIN or not 0 <= bound.rel <= budget
                    or bound.kl_mbpb != 0
                    or (not allow_approx or result.eps_bound == 0) and bound.mode != "BIT"):
                reason = "kernel replay failed"
        if not reason and checker is not None:
            check = checker.check(goal, proof, seed, 32)
            status = getattr(check, "status", check)
            if status != CheckStatus.PROVED:
                reason = "checker " + str(getattr(status, "value", status))
    if reason:
        selected, price, applied = root_term, extract_dag_cse_cost(root_term, model), ()
        proof = None
    else:
        selected, price = result.extracted, result
        applied = tuple(dict.fromkeys(s.rule_id for s in result.proof_steps if s.rule_id))
    end = perf_counter_ns()
    timings = dict(saturation=(mid - start) / 1e6, extraction=(end - mid) / 1e6,
                   total=(end - start) / 1e6)
    return RegionOptResult(root_term, selected, selected.key, price.cost_ps, price.bytes, price.flops,
                           price.sram_bytes, 0 if reason else result.duplicates,
                           not reason and result.exact_search, proof, applied, graph.stop_reason,
                           graph.rounds, graph.peak_eclasses, graph.peak_enodes, len(graph.approx_edges),
                           timings, not reason, reason, plan)


def compare_tree_vs_dag(name, **opts):
    root = build_stage1_block(name)
    tree = optimize_region(root, _tree=True, **opts)
    dag = optimize_region(root, **opts)
    return dict(tree=tree, dag=dag, latency_extra_pct=100 * (tree.cost_ps - dag.cost_ps) / dag.cost_ps,
                exact_search=dag.exact_search)


def benchmark_stage1_blocks(n_seeds=50):
    require(type(n_seeds) is int and n_seeds > 0, "invalid seed count")
    report = {}
    for name in STAGE1_MODELS:
        times, hashes, stops = [], set(), set()
        exact = True
        classes = nodes = edges = 0
        for seed in range(n_seeds):
            start = perf_counter_ns()
            r = optimize_region(build_stage1_block(name), seed=seed, shuffle=True)
            times.append((perf_counter_ns() - start) / 1e6)
            require(r.admitted, r.rejection_reason)
            hashes.add(r.dag_hash)
            stops.add(r.stop_reason)
            exact &= r.exact_search
            classes, nodes = max(classes, r.peak_eclasses), max(nodes, r.peak_enodes)
            edges = max(edges, r.approx_edges)
        report[name] = dict(p50_ms=median(times), p95_ms=sorted(times)[ceil(.95 * n_seeds) - 1],
                            max_ms=max(times), unique_hashes=len(hashes), exact_search_all=exact,
                            stop_reason=",".join(sorted(stops)), peak_eclasses=classes,
                            peak_enodes=nodes, approx_edges=edges)
    return report
