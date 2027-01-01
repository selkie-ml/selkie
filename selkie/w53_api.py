"""Wave 53 portable proof and error-budget ABI. No compiler dependencies."""
from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from enum import Enum, IntFlag
from fractions import Fraction
from hashlib import sha256
from inspect import signature
from json import dumps
from typing import Literal, Protocol

ABI_VERSION = "w53.a0.v1"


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


ALL_SAFETY_MASK = SafetyMask(sum(SafetyMask))
REQUIRED_SAFETY_MASK = ALL_SAFETY_MASK


class ErrorMode(str, Enum):
    ABS = "ABS"
    REL = "REL"
    K = "K"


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
    domain: str = "TOP"
    contract: bytes = b""
    provenance: str = ""

    def __post_init__(self):
        if (not isinstance(self.b, Fraction) or self.b < 0
                or not isinstance(self.delta, Fraction) or not 0 <= self.delta <= 1
                or not isinstance(self.mode, ErrorMode) or type(self.exact) is not bool
                or not isinstance(self.safety, SafetyMask)
                or int(self.safety) & ~int(ALL_SAFETY_MASK)
                or type(self.cost_ps) is not int or self.cost_ps < 0
                or self.exact and (self.b or self.delta)):
            raise ValueError("invalid certificate budget")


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
class Term:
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
    terms: tuple[Term, ...]
    steps: tuple[ProofStep, ...]
    roots: tuple[tuple[int, int], ...]
    source_digest: bytes = b""
    replacement_digest: bytes = b""
    contract_digest: bytes = b""
    env_digest: bytes = b""
    facts: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        if (type(self.version) is not int
                or any(type(t) is not tuple for t in (self.terms, self.steps, self.roots, self.facts))
                or any(type(t) is not Term for t in self.terms)
                or any(type(s) is not Step for s in self.steps)
                or any(type(r) is not tuple or len(r) != 2 for r in self.roots)
                or any(type(d) is not bytes for d in (self.source_digest, self.replacement_digest,
                                                     self.contract_digest, self.env_digest))):
            raise ValueError("invalid proof container")


@dataclass(frozen=True, slots=True)
class Bound:
    mode: Literal["BIT", "BOUND"]
    rel: Fraction
    kl_mbpb: Fraction
    ulp: int
    safety: SafetyMask = SafetyMask(0)
    domain: str = "TOP"


@dataclass(frozen=True, slots=True)
class Result:
    status: CheckStatus
    receipt: bytes
    reason: str = ""


class Kernel(Protocol):
    def replay(self, goal: Goal, proof: Proof | tuple[Step, ...]) -> Bound | None: ...


class Checker(Protocol):
    def check(self, goal: Goal, proof: Proof | tuple[Step, ...], seed: int, trials: int) -> Result: ...


@dataclass(frozen=True, slots=True)
class OpAlgebraicSignature:
    op_tag: str
    algebraic_structure: str
    contraction_axes: tuple[str, ...] = ()
    reduction_axes: tuple[str, ...] = ()
    commutative: bool = False
    associative: bool = False
    identity_element: str | None = None
    lipschitz_tag: str = "unknown"
    demand_preserving: bool = False


@dataclass(frozen=True, slots=True)
class ExtentBound:
    sym: str
    lo: int
    hi: int | None = None

    def __post_init__(self):
        if (type(self.lo) is not int or self.lo < 0
                or self.hi is not None and (type(self.hi) is not int or self.hi < self.lo)):
            raise ValueError("invalid extent interval")


@dataclass(frozen=True, slots=True)
class ShapeSpecializationPoint:
    name: str
    extents: tuple[ExtentBound, ...]
    condition: str = ""
    guard_tag: str = ""


def abi_digest() -> bytes:
    """Hash ordered fields, annotations, defaults, enum values and protocol signatures."""
    records = (Cert, Op, Goal, Step, Term, Proof, Bound, Result, OpAlgebraicSignature,
               ExtentBound, ShapeSpecializationPoint)
    schema = {cls.__name__: [(f.name, f.type, None if f.default is MISSING else repr(f.default))
                             for f in fields(cls)] for cls in records}
    schema.update({cls.__name__: [(e.name, e.value) for e in cls]
                   for cls in (SafetyMask, ErrorMode, CheckStatus)})
    schema.update(version=ABI_VERSION, ProofStep="Step", required=int(REQUIRED_SAFETY_MASK),
                  Kernel=str(signature(Kernel.replay)), Checker=str(signature(Checker.check)))
    return sha256(dumps(schema, sort_keys=True, separators=(",", ":")).encode()).digest()
