"""Structural obligations and separate, empirical decoding acceptance gates."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite


class VerificationError(ValueError):
    """A static proof obligation failed."""


def require(ok, message):
    if not ok:
        raise VerificationError(message)


def _require_boolean_fields(instance, *names):
    for name in names:
        if not isinstance(getattr(instance, name), bool):
            raise ValueError(f"{name} must be a boolean")


class OrderPolicy(Enum):
    EXACT = "exact"
    ORDERED = "ordered"
    BOUNDED = "bounded"


@dataclass(frozen=True, slots=True)
class WorkDomain:
    """Counts use output elements for projections and route rows for segmented work."""
    logical_elements: int
    issued_elements: int
    capacity_elements: int
    expanded_bytes: int
    reused_bytes: int
    reduction_extent: int
    exact_order: bool


@dataclass(frozen=True)
class PrefixInvariant:
    """All tree gathers use checked ancestor tables, never a general row index."""
    committed_read_only: bool = True
    ancestor_only: bool = True

    def __post_init__(self):
        _require_boolean_fields(self, "committed_read_only", "ancestor_only")

    def validate(self):
        if self.committed_read_only is not True or self.ancestor_only is not True:
            raise ValueError("prefix requires ancestor-only access and unchanged committed history")

    def check_access(self, index, *, write=False):
        if not isinstance(write, bool):
            raise ValueError("write must be a boolean")
        _require_boolean_fields(index, "dynamic", "guarded")
        allowed = ("self",) if write else ("self", "ancestor", "committed")
        if index.relation not in allowed:
            raise ValueError("causal prefix violation: sibling, future or committed write")
        if index.dynamic and not index.guarded:
            raise ValueError("unchecked dynamic index")

    def certify(self, *, causal_error, history_changes, path_mismatches):
        self.validate()
        if causal_error != 0 or history_changes != 0 or path_mismatches != 0:
            raise ValueError("prefix certification failed")


@dataclass(frozen=True)
class CanonicalTarget(PrefixInvariant):
    max_kl_mbpb: float = 0.25
    contexts: tuple = (2048, 4096)
    nonfinite: int = 0

    def validate(self):
        super().validate()
        if not (0 <= self.max_kl_mbpb <= 0.25 and self.contexts == (2048, 4096)
                and self.nonfinite == 0):
            raise ValueError("invalid teacher KL or nonfinite budget")

    def certify(self, *, kl_mbpb, nonfinite, **prefix):
        super().certify(**prefix)
        if nonfinite != 0 or set(kl_mbpb) != set(self.contexts) or not all(
                isfinite(x) and 0 <= x <= self.max_kl_mbpb for x in kl_mbpb.values()):
            raise ValueError("teacher KL or nonfinite gate failed")


@dataclass(frozen=True)
class DraftKLNeutral(PrefixInvariant):
    target_unchanged: bool = True
    rng_isolated: bool = True
    proposal_law_preserved: bool = True

    def __post_init__(self):
        super().__post_init__()
        _require_boolean_fields(self, "target_unchanged", "rng_isolated", "proposal_law_preserved")

    def validate(self):
        super().validate()
        if not all(v is True for v in (self.target_unchanged, self.rng_isolated, self.proposal_law_preserved)):
            raise ValueError("draft must preserve target, RNG coupling and proposal law")

    def certify(self, *, target_mismatches, proposal_mismatches, rng_mismatches, **prefix):
        super().certify(**prefix)
        if target_mismatches != 0 or proposal_mismatches != 0 or rng_mismatches != 0:
            raise ValueError("draft verification, probability or RNG mismatch")


@dataclass(frozen=True)
class StructuralCertificate:
    """Independent numerical evidence is still required after compilation."""
    contract: PrefixInvariant
    bf16_round: tuple[str, ...]
    empirical_verified: bool = False

    def __post_init__(self):
        _require_boolean_fields(self, "empirical_verified")


@dataclass(frozen=True, slots=True)
class StaticIsolationPolicy:
    """Optionally restrict registered extensions without relaxing isolation checks."""
    allowed_custom_ops: frozenset[str] | None = None

    def __post_init__(self):
        if self.allowed_custom_ops is not None:
            require(type(self.allowed_custom_ops) is frozenset and
                    all(type(k) is str and k.strip() for k in self.allowed_custom_ops),
                    "expected a frozen set of allowed custom operations")


@dataclass(frozen=True, slots=True)
class StaticIsolationProof:
    """Static descriptor checks. Runtime clearing still requires a device audit."""
    ephemeral_only: bool
    readonly_weights: bool
    complete_wipe_plan: bool
    zero_persistent_handles: bool
    passive_ops_only: bool
    causal_active_m_closed: bool
    wipe_manifest: tuple[tuple[str, int, int], ...]
    episode_slot_bytes: int
    round_temp_bytes: int

    def __post_init__(self):
        _require_boolean_fields(self, "ephemeral_only", "readonly_weights", "complete_wipe_plan",
                               "zero_persistent_handles", "passive_ops_only", "causal_active_m_closed")
