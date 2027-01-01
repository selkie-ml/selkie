"""Immutable search hints and robustness bounds for compiler candidate pools."""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import hashlib
import json
from math import isfinite
import operator
import re
from typing import Any, Literal


INSIGHT_BANK_SCHEMA = "selkie.insights.v1"


def _name(value, field):
    if type(value) is not str or not value or value.strip() != value:
        raise ValueError(f"{field} must be a non-empty stripped string")


def _names(values, field):
    if type(values) is not tuple or not values:
        raise ValueError(f"{field} must be a non-empty tuple")
    for value in values:
        _name(value, field)
    if len(set(values)) != len(values):
        raise ValueError(f"{field} must contain unique names")


def _validate_digest(value):
    if type(value) is not str or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value):
        raise ValueError("provenance_digest must be a lowercase SHA-256 digest")


def _numeric(value):
    return type(value) is int or (type(value) is float and isfinite(value))


def _bound(value, field, *, positive=False):
    if not _numeric(value) or value < 0 or (positive and value == 0):
        sign = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be finite and {sign}")


def _keys(data, *names):
    if not isinstance(data, Mapping) or set(data) != set(names):
        raise ValueError(f"expected an object with exactly these keys: {', '.join(names)}")


def _array(value, field):
    if type(value) is not list:
        raise ValueError(f"{field} must be an array")
    return tuple(value)


@dataclass(frozen=True)
class FieldRef:
    key: str

    def __post_init__(self):
        _name(self.key, "key")

    def to_dict(self):
        return {"field": self.key}


@dataclass(frozen=True)
class ScaledFieldRef:
    key: str
    scale: float

    def __post_init__(self):
        _name(self.key, "key")
        if not _numeric(self.scale):
            raise ValueError("scale must be a finite number")

    def to_dict(self):
        return {"field": self.key, "scale": self.scale}


Scalar = bool | int | float | str
Operand = Scalar | tuple[Scalar, ...] | FieldRef | ScaledFieldRef


def _scalar(value):
    return type(value) in (bool, str) or _numeric(value)


def _literal(value):
    return _scalar(value) or (type(value) is tuple and all(map(_scalar, value)))


def _resolve(value, context):
    if type(value) not in (FieldRef, ScaledFieldRef):
        return value
    raw = context.get(value.key)
    if type(value) is FieldRef:
        return raw if _literal(raw) else None
    if not _numeric(raw):
        return None
    try:
        result = value.scale * raw
    except OverflowError:
        return None
    return result if _numeric(result) else None


def _encode_operand(value):
    if type(value) is tuple:
        return list(value)
    return value.to_dict() if isinstance(value, (FieldRef, ScaledFieldRef)) else value


def _decode_operand(value):
    if isinstance(value, Mapping):
        if "scale" in value:
            _keys(value, "field", "scale")
            return ScaledFieldRef(value["field"], value["scale"])
        _keys(value, "field")
        return FieldRef(value["field"])
    if type(value) is list:
        return tuple(value)
    if not _scalar(value):
        raise ValueError("expected a scalar, array or field reference")
    return value


class PredicateExpr:
    def evaluate_three_valued(self, context: Mapping[str, Any]) -> bool | None:
        raise NotImplementedError

    def evaluate(self, context: Mapping[str, Any]) -> bool:
        return self.evaluate_three_valued(context) is True

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


_ORDER = {"<=": operator.le, "<": operator.lt, ">=": operator.ge, ">": operator.gt}


def _equal(left, right):
    if _numeric(left) and _numeric(right):
        return left == right
    if type(left) in (bool, str) and type(left) is type(right):
        return left == right
    return None


def _any_true(values):
    result = False
    for value in values:
        if value is True:
            return True
        if value is None:
            result = None
    return result


@dataclass(frozen=True)
class PredicateCompare(PredicateExpr):
    op: Literal["<=", "<", ">=", ">", "==", "in"]
    left: Operand
    right: Operand

    def __post_init__(self):
        if type(self.op) is not str or self.op not in (*_ORDER, "==", "in"):
            raise ValueError("invalid comparison operator")
        for value in (self.left, self.right):
            if type(value) not in (FieldRef, ScaledFieldRef) and not _literal(value):
                raise ValueError("invalid comparison operand")

    def evaluate_three_valued(self, context):
        left = _resolve(self.left, context)
        right = _resolve(self.right, context)
        if self.op == "in":
            if not _scalar(left) or type(right) is not tuple:
                return None
            return _any_true(_equal(left, item) for item in right)
        if self.op == "==":
            return _equal(left, right)
        if _numeric(left) and _numeric(right):
            return _ORDER[self.op](left, right)
        return None

    def to_dict(self):
        return {"op": self.op, "left": _encode_operand(self.left),
                "right": _encode_operand(self.right)}


def _predicate(value):
    if type(value) not in (PredicateCompare, PredicateAnd, PredicateOr, PredicateNot):
        raise ValueError("expected a predicate expression")


def _terms(values):
    if type(values) is not tuple or not values:
        raise ValueError("terms must be a non-empty tuple")
    for value in values:
        _predicate(value)


@dataclass(frozen=True)
class PredicateAnd(PredicateExpr):
    terms: tuple[PredicateExpr, ...]

    def __post_init__(self):
        _terms(self.terms)

    def evaluate_three_valued(self, context):
        result = True
        for term in self.terms:
            value = term.evaluate_three_valued(context)
            if value is False:
                return False
            if value is None:
                result = None
        return result

    def to_dict(self):
        return {"op": "and", "terms": [term.to_dict() for term in self.terms]}


@dataclass(frozen=True)
class PredicateOr(PredicateExpr):
    terms: tuple[PredicateExpr, ...]

    def __post_init__(self):
        _terms(self.terms)

    def evaluate_three_valued(self, context):
        return _any_true(term.evaluate_three_valued(context) for term in self.terms)

    def to_dict(self):
        return {"op": "or", "terms": [term.to_dict() for term in self.terms]}


@dataclass(frozen=True)
class PredicateNot(PredicateExpr):
    term: PredicateExpr

    def __post_init__(self):
        _predicate(self.term)

    def evaluate_three_valued(self, context):
        value = self.term.evaluate_three_valued(context)
        return None if value is None else not value

    def to_dict(self):
        return {"op": "not", "term": self.term.to_dict()}


def predicate_from_dict(data: Mapping[str, Any]) -> PredicateExpr:
    if not isinstance(data, Mapping):
        raise ValueError("expected a predicate object")
    op = data.get("op")
    if op in ("and", "or"):
        _keys(data, "op", "terms")
        terms = tuple(predicate_from_dict(t) for t in _array(data["terms"], "terms"))
        return PredicateAnd(terms) if op == "and" else PredicateOr(terms)
    if op == "not":
        _keys(data, "op", "term")
        return PredicateNot(predicate_from_dict(data["term"]))
    _keys(data, "op", "left", "right")
    return PredicateCompare(op, _decode_operand(data["left"]), _decode_operand(data["right"]))


@dataclass(frozen=True)
class CandidateOrderPrior:
    prior_id: str
    motif_key: str
    ranked_candidates: tuple[str, ...]
    provenance_digest: str
    non_binding: bool = True
    always_retain_canonical_rho0: bool = True
    expected_gain_ratio: float = 1.0

    def __post_init__(self):
        _name(self.prior_id, "prior_id")
        _name(self.motif_key, "motif_key")
        _names(self.ranked_candidates, "ranked_candidates")
        _validate_digest(self.provenance_digest)
        if self.non_binding is not True:
            raise ValueError("non_binding must be True")
        if self.always_retain_canonical_rho0 is not True:
            raise ValueError("always_retain_canonical_rho0 must be True")
        _bound(self.expected_gain_ratio, "expected_gain_ratio", positive=True)


@dataclass(frozen=True)
class PredicatedDominancePruner:
    pruner_id: str
    dominated_candidate: str
    dominating_candidate: str
    predicate: PredicateExpr
    margin_delta: float
    provenance_digest: str
    fail_open_on_unknown: bool = True

    def __post_init__(self):
        _name(self.pruner_id, "pruner_id")
        _name(self.dominated_candidate, "dominated_candidate")
        _name(self.dominating_candidate, "dominating_candidate")
        if self.dominated_candidate == self.dominating_candidate:
            raise ValueError("dominance requires distinct candidates")
        _predicate(self.predicate)
        _bound(self.margin_delta, "margin_delta", positive=True)
        _validate_digest(self.provenance_digest)
        if self.fail_open_on_unknown is not True:
            raise ValueError("fail_open_on_unknown must be True")


@dataclass(frozen=True)
class MinimaxRegretCertificate:
    cert_id: str
    candidate: str
    uncertainty_set_id: str
    stress_slices: tuple[str, ...]
    max_latency_regret: float
    max_kl_mbpb: float
    downside_class: Literal["structural_hard", "distribution_bounded"]
    requires_lcb_rollback: bool
    online_escape_mode: str | None
    provenance_digest: str

    def __post_init__(self):
        _name(self.cert_id, "cert_id")
        _name(self.candidate, "candidate")
        _name(self.uncertainty_set_id, "uncertainty_set_id")
        _names(self.stress_slices, "stress_slices")
        _bound(self.max_latency_regret, "max_latency_regret")
        _bound(self.max_kl_mbpb, "max_kl_mbpb")
        _name(self.downside_class, "downside_class")
        if self.downside_class not in ("structural_hard", "distribution_bounded"):
            raise ValueError("invalid downside_class")
        if type(self.requires_lcb_rollback) is not bool:
            raise ValueError("requires_lcb_rollback must be a boolean")
        if self.downside_class == "distribution_bounded" and not self.requires_lcb_rollback:
            raise ValueError("distribution_bounded requires LCB rollback")
        if self.online_escape_mode is not None:
            _name(self.online_escape_mode, "online_escape_mode")
        _validate_digest(self.provenance_digest)


_GROUPS = (
    ("priors", CandidateOrderPrior, "prior_id"),
    ("pruners", PredicatedDominancePruner, "pruner_id"),
    ("certificates", MinimaxRegretCertificate, "cert_id"),
)


def _encode_entry(entry):
    data = vars(entry).copy()
    for key, value in data.items():
        if type(value) is tuple:
            data[key] = list(value)
        elif isinstance(value, PredicateExpr):
            data[key] = value.to_dict()
    return data


def _decode_entry(cls, data):
    _keys(data, *(f.name for f in fields(cls)))
    values = dict(data)
    for key in ("ranked_candidates", "stress_slices"):
        if key in values:
            values[key] = _array(values[key], key)
    if "predicate" in values:
        values["predicate"] = predicate_from_dict(values["predicate"])
    return cls(**values)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON number: {value}")


def _pool(candidates, canonical_rho0):
    _name(canonical_rho0, "canonical_rho0")
    if isinstance(candidates, str) or not isinstance(candidates, Sequence):
        raise ValueError("candidates must be a sequence of names")
    for candidate in candidates:
        _name(candidate, "candidate")
    return dict.fromkeys(candidates)


def _closed_component(candidate, witnesses):
    """Keep a candidate if every reachable witness can reach it in turn."""
    pending = [candidate]
    seen = {candidate}
    reverse = {}
    while pending:
        node = pending.pop()
        if node not in witnesses:
            return False
        for other in witnesses[node]:
            reverse.setdefault(other, set()).add(node)
            if other not in seen:
                seen.add(other)
                pending.append(other)
    pending = [candidate]
    seen.remove(candidate)
    while pending:
        for other in reverse.get(pending.pop(), ()):
            if other in seen:
                seen.remove(other)
                pending.append(other)
    return not seen


@dataclass(frozen=True)
class RobustInsightBank:
    schema: str = INSIGHT_BANK_SCHEMA
    priors: tuple[CandidateOrderPrior, ...] = ()
    pruners: tuple[PredicatedDominancePruner, ...] = ()
    certificates: tuple[MinimaxRegretCertificate, ...] = ()

    def __post_init__(self):
        if type(self.schema) is not str or self.schema != INSIGHT_BANK_SCHEMA:
            raise ValueError("invalid insight bank schema")
        for group, cls, key in _GROUPS:
            entries = getattr(self, group)
            if type(entries) is not tuple or any(type(e) is not cls for e in entries):
                raise ValueError(f"{group} must be a tuple of {cls.__name__}")
            if len({getattr(e, key) for e in entries}) != len(entries):
                raise ValueError(f"duplicate {key}")

    def to_dict(self) -> dict[str, Any]:
        data = {"schema": self.schema}
        for group, _, key in _GROUPS:
            entries = sorted(getattr(self, group), key=operator.attrgetter(key))
            data[group] = [_encode_entry(e) for e in entries]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RobustInsightBank":
        _keys(data, "schema", *(group for group, _, _ in _GROUPS))
        groups = {}
        for group, entry_type, _ in _GROUPS:
            groups[group] = tuple(_decode_entry(entry_type, e) for e in _array(data[group], group))
        return cls(schema=data["schema"], **groups)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True, allow_nan=False)

    @classmethod
    def from_json(cls, raw: str) -> "RobustInsightBank":
        if type(raw) is not str:
            raise ValueError("expected JSON text")
        return cls.from_dict(json.loads(raw, object_pairs_hook=_unique_object,
                                        parse_constant=_reject_constant))

    def canonical_digest(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    def evaluate_priors(self, motif: str, candidates: Sequence[str],
                        canonical_rho0: str) -> tuple[str, ...]:
        remaining = _pool(candidates, canonical_rho0)
        ordered = []
        matching = (p for p in self.priors if p.motif_key == motif)
        for prior in sorted(matching, key=lambda p: (-p.expected_gain_ratio, p.prior_id)):
            for name in prior.ranked_candidates:
                if name in remaining:
                    ordered.append(name)
                    del remaining[name]
        if canonical_rho0 not in ordered:
            remaining[canonical_rho0] = None
        return (*ordered, *remaining)

    def evaluate_pruners(self, context: Mapping[str, Any], candidates: Sequence[str],
                         canonical_rho0: str) -> tuple[str, ...]:
        pool = _pool(candidates, canonical_rho0)
        witnesses = {}
        for rule in self.pruners:
            target, witness = rule.dominated_candidate, rule.dominating_candidate
            if target == canonical_rho0 or target not in pool or witness not in pool:
                continue
            if rule.predicate.evaluate(context):
                witnesses.setdefault(target, set()).add(witness)
        pool[canonical_rho0] = None
        return tuple(c for c in pool if c not in witnesses or _closed_component(c, witnesses))

    def filter_by_robustness_budget(self, candidates: Sequence[str], max_regret: float,
                                    max_kl_mbpb: float, canonical_rho0: str) -> tuple[str, ...]:
        _bound(max_regret, "max_regret")
        _bound(max_kl_mbpb, "max_kl_mbpb")
        pool = _pool(candidates, canonical_rho0)
        for cert in self.certificates:
            if cert.candidate == canonical_rho0:
                continue
            if cert.max_latency_regret > max_regret or cert.max_kl_mbpb > max_kl_mbpb:
                pool.pop(cert.candidate, None)
        pool[canonical_rho0] = None
        return tuple(pool)
