"""Two independent requests alternate verifier and proposer roles.

A KV row is an immutable handle into the injected engine's cache. The pipeline
owns the references. Replacing a proposal drops every rejected row. Engines
that recycle storage must wait for the last reference to be released.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Prefix:
    cohort: str
    version: int = 0
    tokens: tuple[int, ...] = ()
    kv: tuple[object, ...] = ()

    def __post_init__(self):
        if (not self.cohort or type(self.version) is not int or self.version < 0
                or not isinstance(self.tokens, tuple) or not isinstance(self.kv, tuple)
                or len(self.tokens) != len(self.kv)
                or any(type(t) is not int or t < 0 for t in self.tokens)):
            raise ValueError("expected versioned tokens and one KV row per token")


@dataclass(frozen=True, slots=True)
class Proposal(Prefix):
    """The version identifies the root. Tokens and KV contain only the suffix."""


@dataclass(frozen=True, slots=True)
class EngineOutput:
    value: object = None
    tokens: dict[str, int] = field(default_factory=dict)
    verified: bool = True

    def __post_init__(self):
        if self.verified is not True or any(type(n) is not int or n < 0 for n in self.tokens.values()):
            raise ValueError("unverified output or invalid token credit")


class Cohorts:
    def __init__(self, roots=(Prefix("A"), Prefix("B")), initial=None):
        self.roots = tuple(roots)
        if len(self.roots) != 2 or self.roots[0].cohort == self.roots[1].cohort:
            raise ValueError("expected two independent cohorts")
        self.pending = initial

    def snapshot(self):
        left, right = self.roots
        pending = self.pending or Proposal(left.cohort, left.version)
        return left, right, pending

    def resolve(self, checked, proposed):
        left, right, pending = self.snapshot()
        if not isinstance(checked, Proposal) or not isinstance(proposed, Proposal):
            raise TypeError("verify and draft must return sealed Proposal objects")
        stale = any((p.cohort, p.version) != (left.cohort, left.version)
                    for p in (pending, checked))
        stale_draft = (proposed.cohort, proposed.version) != (right.cohort, right.version)
        matched = 0
        correction = None
        if not stale:
            for a, b in zip(pending.tokens, checked.tokens):
                if a != b:
                    break
                matched += 1
            if matched < len(pending.tokens) and matched == len(checked.tokens):
                raise ValueError("missing verifier correction")
            if matched < len(checked.tokens):
                correction = checked.tokens[matched]
        emitted = matched + int(correction is not None)
        if emitted:
            # Only target-model KV is authoritative, including the corrective row.
            left = Prefix(left.cohort, left.version + 1, left.tokens + checked.tokens[:emitted],
                          left.kv + checked.kv[:emitted])
        next_pair = Cohorts((right, left), None if stale_draft else proposed)
        return next_pair, dict(cohort=left.cohort, matched=matched, corrective_token=correction,
                               rolled_back=len(pending.tokens) - matched, stale=stale,
                               stale_draft=stale_draft, emitted=checked.tokens[:emitted])
