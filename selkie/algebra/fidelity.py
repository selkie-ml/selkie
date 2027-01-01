"""Static fidelity bounds, speculative verification contracts and stream budgets."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from graphlib import TopologicalSorter
from heapq import heappop, heappush
from itertools import accumulate, product
from math import fsum, inf, isfinite, nextafter
from operator import mul
from typing import Literal, get_args

from selkie.contracts import DraftKLNeutral, PrefixInvariant, _require_boolean_fields, require

__all__ = (
    "StorageKind", "CoherenceTag", "SlotSlice", "DEFAULT_APPROX_BUDGET_MBPB",
    "Fidelity", "ObserverFidelityMap", "fidelity_rank", "join_parallel", "compose_sequential",
    "RngDomain", "BitPlaneRefineWitness", "VerifyMode", "RollbackKind", "TransitionRole", "TransitionPhase",
    "StochasticNode", "StochasticTransitionDAG", "check_reject_verify_typing",
    "check_coupled_verify_typing", "effective_verify_fidelity", "StreamSpec",
    "RaggedAllocation", "kkt_ragged_allocate", "exhaustive_ragged_optimum",
    "RealizedCreditBudget", "CausalSliceWitness",
    "FidelityTier", "ObserverKind", "fidelity_tier_rank", "admits_observer_fidelity",
    "project_tier_to_fidelity", "gamma_rational", "dot_error_bound", "chain_error_bound",
    "chain_underflow_bound", "FP32_SUBNORMAL_QUANTUM", "FP64_SUBNORMAL_QUANTUM",
    "RealExactErrorCertificate", "make_dot_error_certificate", "compose_real_exact_bounds",
    "hadamard128_error_bound", "combine_metric_fidelities",
)

StorageKind = Literal["weight_ro", "episode_rw", "scratch_temp", "ltw_slab", "ctrl_io"]
CoherenceTag = Literal["read_only", "coherent_device", "noncoherent_l1"]
VerifyMode = Literal["none", "greedy", "coupled", "rejection"]
RollbackKind = Literal["none", "cursor_only", "shadow_copy"]
TransitionRole = Literal["ordinary", "draft", "offer", "peek", "draw", "commit", "accept",
                         "state", "training_loss", "passive", "stopgrad", "adjoint", "read"]
TransitionPhase = Literal["forward", "backward", "training"]
DEFAULT_APPROX_BUDGET_MBPB: float = 1.0


def _integer(name: str, value: int, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _nonnegative(name: str, value: float) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


def _budget(policy_ceiling_mbpb: float, max_mbpb: float | None = None) -> float:
    """The local limit can only tighten the explicitly selected policy."""
    if (type(policy_ceiling_mbpb) not in (int, float)
            or not isfinite(policy_ceiling_mbpb) or policy_ceiling_mbpb <= 0):
        raise ValueError("policy_ceiling_mbpb must be finite and positive")
    if max_mbpb is None:
        return policy_ceiling_mbpb
    _nonnegative("max_mbpb", max_mbpb)
    return min(max_mbpb, policy_ceiling_mbpb)


@dataclass(frozen=True, slots=True)
class SlotSlice:
    """A nonempty byte interval within a storage slot."""

    slot_id: int
    storage_kind: StorageKind
    offset: int = 0
    nbytes: int = 1
    coherence: CoherenceTag = "coherent_device"

    def __post_init__(self) -> None:
        _integer("slot_id", self.slot_id)
        _integer("offset", self.offset)
        _integer("nbytes", self.nbytes, 1)
        if self.storage_kind not in get_args(StorageKind) or self.coherence not in get_args(CoherenceTag):
            raise ValueError("unknown storage kind or coherence tag")


@dataclass(frozen=True, slots=True)
class Fidelity:
    """Guarantee ranging from identical values (Z) to an invalid proof (BOTTOM)."""

    kind: Literal["Z", "P", "A", "BOTTOM"]
    kl_mbpb: float = 0.0
    tv: float = 0.0
    reason: str = ""
    policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB
    abs_err: float = 0.0
    d_inf_mbpb: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("Z", "P", "A", "BOTTOM"):
            raise ValueError("unknown fidelity kind")
        _nonnegative("kl_mbpb", self.kl_mbpb)
        _nonnegative("tv", self.tv)
        _nonnegative("abs_err", self.abs_err)
        _nonnegative("d_inf_mbpb", self.d_inf_mbpb)
        if self.tv > 1 or self.kl_mbpb >= _budget(self.policy_ceiling_mbpb):
            raise ValueError("fidelity outside the KL or TV bound")
        if self.kind != "A" and (self.kl_mbpb or self.tv or self.abs_err or self.d_inf_mbpb):
            raise ValueError("only approximate fidelity carries error bounds")

    @classmethod
    def exact(cls, policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB) -> Fidelity:
        """Identical values at zero ULP."""
        return cls("Z", policy_ceiling_mbpb=policy_ceiling_mbpb)

    @classmethod
    def distribution(cls, policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB) -> Fidelity:
        """Identical output law."""
        return cls("P", policy_ceiling_mbpb=policy_ceiling_mbpb)

    @classmethod
    def approx(cls, kl_mbpb: float, tv: float = 0.0,
               max_mbpb: float | None = None, *,
               abs_err: float = 0.0, d_inf_mbpb: float = 0.0,
               policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB) -> Fidelity:
        """Require KL strictly below the policy and any local limit."""
        budget = _budget(policy_ceiling_mbpb, max_mbpb)
        _nonnegative("kl_mbpb", kl_mbpb)
        _nonnegative("tv", tv)
        if tv > 1:
            raise ValueError("TV must be at most one")
        if kl_mbpb >= budget:
            return cls.bottom("approx_budget_exceeded")
        return cls("A", kl_mbpb, tv, policy_ceiling_mbpb=policy_ceiling_mbpb,
                   abs_err=abs_err, d_inf_mbpb=d_inf_mbpb)

    @classmethod
    def bottom(cls, reason: str = "") -> Fidelity:
        """No valid fidelity guarantee."""
        return cls("BOTTOM", reason=reason)


@dataclass(frozen=True, slots=True)
class ObserverFidelityMap(Mapping[str, Fidelity]):
    """Require accept and state (Z or P). The only optional observers are
    training_loss (Z) and passive (A strictly within the selected policy).
    """

    channels: tuple[tuple[str, Fidelity], ...] | Mapping[str, Fidelity]
    policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB

    def __post_init__(self) -> None:
        if isinstance(self.channels, Mapping):
            object.__setattr__(self, "channels", tuple(self.channels.items()))
        self.validate()
        object.__setattr__(self, "channels", tuple(sorted(self.channels)))

    def validate(self) -> None:
        ceiling = _budget(self.policy_ceiling_mbpb)
        require(type(self.channels) is tuple and self.channels, "empty or invalid observer map")
        seen = set()
        for pair in self.channels:
            require(type(pair) is tuple and len(pair) == 2, "invalid observer entry")
            name, fidelity = pair
            require(type(name) is str and name and name == name.strip() and name not in seen,
                    "empty, invalid or duplicate observer channel")
            seen.add(name)
            require(type(fidelity) is Fidelity and fidelity.kind != "BOTTOM",
                    "invalid observer fidelity")
            replace(fidelity)  # Recheck the bounds on deserialized channel records.
            require((name in ("accept", "state") and fidelity.kind in ("Z", "P"))
                    or (name == "training_loss" and fidelity.kind == "Z")
                    or (name == "passive" and fidelity.kind == "A"
                        and fidelity.kl_mbpb < fidelity.policy_ceiling_mbpb <= ceiling),
                    f"observer fidelity violates policy for {name}")
        require({"accept", "state"} <= seen, "missing accept or state observer")

    def __getitem__(self, name: str) -> Fidelity:
        for channel, fidelity in self.channels:
            if name == channel:
                return fidelity
        raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        return (name for name, _ in self.channels)

    def __len__(self) -> int:
        return len(self.channels)


@dataclass(frozen=True, slots=True)
class CausalSliceWitness:
    """Obligations on the retained arithmetic, memory accesses and teardown.

    These claims refer only to the checked logical recipe. A backend must
    independently verify its emitted code before executing a specialization.
    """
    fidelity: Fidelity = Fidelity.bottom("unverified causal recipe")
    row_coupling_axes: tuple[str, ...] = ()
    canonical_reduction_order: bool = False
    whole_inputs: bool = False
    shared_quant_input: bool = False
    predicated_zero_oob: bool = False
    full_wipe: bool = False
    verified_recipe_id: str = ""
    local_scan_recipe_proof: bool = False

    def __post_init__(self):
        if (type(self.fidelity) is not Fidelity or type(self.row_coupling_axes) is not tuple
                or any(type(x) is not str for x in self.row_coupling_axes)
                or type(self.verified_recipe_id) is not str
                or any(type(x) is not bool for x in (self.canonical_reduction_order, self.whole_inputs,
                       self.shared_quant_input, self.predicated_zero_oob, self.full_wipe,
                       self.local_scan_recipe_proof))):
            raise ValueError("invalid causal slice witness")


def fidelity_rank(fidelity: Fidelity) -> int:
    """Order from strongest guarantee to weakest, starting at zero."""
    return ("Z", "P", "A", "BOTTOM").index(fidelity.kind)


def join_parallel(a: Fidelity, b: Fidelity, max_mbpb: float | None = None, *,
                  independent: bool = True,
                  policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB) -> Fidelity:
    """Marginal absolute or D_inf bounds alone cannot certify a dependent joint law."""
    budget = _budget(policy_ceiling_mbpb, max_mbpb)
    weaker = max(a, b, key=fidelity_rank)
    if weaker.kind != "A":
        return weaker
    if independent is not True:
        return Fidelity.bottom("dependent_parallel_kl")
    kl = a.kl_mbpb + b.kl_mbpb
    if kl >= budget:
        return Fidelity.bottom("approx_budget_exceeded")
    return Fidelity.approx(kl, min(1.0, a.tv + b.tv), policy_ceiling_mbpb=policy_ceiling_mbpb,
                           abs_err=max(a.abs_err, b.abs_err), d_inf_mbpb=a.d_inf_mbpb + b.d_inf_mbpb)


def compose_sequential(
    upstream: Fidelity, downstream: Fidelity, *,
    sensitivity_l: float | None = None, tv_sensitivity_l: float | None = None,
    abs_sensitivity_l: float | None = None,
    joint_override: Fidelity | None = None, max_mbpb: float | None = None,
    downstream_is_markov: bool = True, same_channel: bool = False,
    policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB,
) -> Fidelity:
    """Propagate KL and absolute error with separate certified sensitivities."""
    budget = _budget(policy_ceiling_mbpb, max_mbpb)
    if abs_sensitivity_l is not None:
        _nonnegative("abs_sensitivity_l", abs_sensitivity_l)
    elif upstream.abs_err:
        return Fidelity.bottom("missing_abs_sensitivity")
    if joint_override is not None and "BOTTOM" not in (upstream.kind, downstream.kind):
        upstream, downstream = Fidelity.exact(), joint_override
    if upstream.kind != "A" or downstream.kind == "BOTTOM":
        return join_parallel(upstream, downstream, budget, policy_ceiling_mbpb=policy_ceiling_mbpb)
    if downstream.kind == "A":
        if same_channel:
            return Fidelity.bottom("same_channel_kl_nonadditive")
        if downstream_is_markov is not True or sensitivity_l is None:
            return Fidelity.bottom("uncertified_approx_composition")
    elif downstream_is_markov is not True and sensitivity_l is None:
        return Fidelity.bottom("non_markov_requires_sensitivity")
    kl_scale = 1.0 if sensitivity_l is None else sensitivity_l
    tv_scale = 1.0 if tv_sensitivity_l is None else tv_sensitivity_l
    _nonnegative("sensitivity_l", kl_scale)
    _nonnegative("tv_sensitivity_l", tv_scale)
    kl = kl_scale * upstream.kl_mbpb + downstream.kl_mbpb
    if not isfinite(kl):
        return Fidelity.bottom("approx_budget_exceeded")
    return Fidelity.approx(kl, min(1.0, tv_scale * upstream.tv + downstream.tv), budget,
                           abs_err=(abs_sensitivity_l or 0.) * upstream.abs_err + downstream.abs_err,
                           d_inf_mbpb=upstream.d_inf_mbpb + downstream.d_inf_mbpb,
                           policy_ceiling_mbpb=policy_ceiling_mbpb)


@dataclass(frozen=True, slots=True)
class RngDomain:
    """The origin and lifetime of a random stream."""

    lineage: str
    kind: Literal["none", "independent_prng", "gumbel_field"]
    seed_scope: str = "episode"

    def __post_init__(self) -> None:
        if self.kind not in ("none", "independent_prng", "gumbel_field"):
            raise ValueError("unknown RNG kind")
        if not self.lineage or not self.seed_scope:
            raise ValueError("RNG lineage and seed scope must be nonempty")


@dataclass(frozen=True, slots=True)
class BitPlaneRefineWitness:
    """Evidence that refinement restores the requested representation before exit."""

    coarse_slice_id: int
    delta_slice_id: int
    target_codec: str
    exact_0ulp_reconstruction: bool
    dominates_episode_exit: bool

    def __post_init__(self) -> None:
        _integer("coarse_slice_id", self.coarse_slice_id)
        _integer("delta_slice_id", self.delta_slice_id)
        if self.coarse_slice_id == self.delta_slice_id:
            raise ValueError("refinement requires a distinct delta slot")
        if not isinstance(self.target_codec, str) or self.target_codec != "nested_lattice":
            raise ValueError("unsupported bit-plane target codec")
        _require_boolean_fields(self, "exact_0ulp_reconstruction", "dominates_episode_exit")


@dataclass(frozen=True, slots=True)
class StochasticNode:
    """One transition with its local guarantee, state effects and proof witnesses."""

    node_id: str
    parents: tuple[str, ...] = ()
    fidelity: Fidelity = Fidelity.exact()
    row_coupling_axes: frozenset[int] = frozenset()
    ancestor_mask: frozenset[int] = frozenset()
    state_reads: tuple[SlotSlice, ...] = ()
    state_writes: tuple[SlotSlice, ...] = ()
    rng_domain: RngDomain = RngDomain("none", "none")
    verify_mode: VerifyMode = "none"
    offer_measurable_pre_draw: bool = True
    full_vocab_argmax: bool = True
    has_rollback: bool = False
    rollback_kind: RollbackKind = "none"
    is_non_idempotent_state: bool = False
    is_draft_only: bool = False
    is_loop_skip: bool = False
    kv_reconstructed: bool = True
    bit_plane_witness: BitPlaneRefineWitness | None = None
    sensitivity_l: float | None = None
    joint_calibrated: bool = False
    is_ephemeral_only: bool = True
    wipes_on_exit: bool = True
    has_persistent_write: bool = False
    error_bound_mbpb: float = 0.0
    visit_id: int = 0
    role: TransitionRole = "ordinary"
    phase: TransitionPhase = "forward"
    detached: bool = False

    def __post_init__(self) -> None:
        _integer("visit_id", self.visit_id)
        if (type(self.role) is not str or self.role not in get_args(TransitionRole)
                or type(self.phase) is not str or self.phase not in get_args(TransitionPhase)):
            raise ValueError("unknown transition role or phase")
        if not self.node_id or not isinstance(self.node_id, str):
            raise ValueError("expected a nonempty node ID")
        if self.verify_mode not in get_args(VerifyMode) or self.rollback_kind not in get_args(RollbackKind):
            raise ValueError("unknown verification or rollback mode")
        _require_boolean_fields(
            self, "offer_measurable_pre_draw", "full_vocab_argmax", "has_rollback",
            "is_non_idempotent_state", "is_draft_only", "is_loop_skip", "kv_reconstructed",
            "joint_calibrated", "is_ephemeral_only", "wipes_on_exit", "has_persistent_write", "detached",
        )
        if self.has_rollback and self.rollback_kind == "none":
            raise ValueError("has_rollback requires a rollback strategy")
        if self.is_draft_only and self.role not in ("ordinary", "draft", "offer", "peek"):
            raise ValueError("draft-only transition has a conflicting role")
        if self.phase != "forward" and (self.is_offer or self.role in ("draw", "accept", "commit")
                                        or self.verify_mode != "none"):
            raise ValueError("sampling transitions require the forward phase")
        if self.verify_mode != "none" and self.role in ("stopgrad", "adjoint", "training_loss", "passive"):
            raise ValueError("verification has a conflicting observer or gradient role")
        if self.is_offer:
            # State rollback and prefix checks also consume the original flag.
            object.__setattr__(self, "is_draft_only", True)
        _nonnegative("error_bound_mbpb", self.error_bound_mbpb)
        if self.sensitivity_l is not None:
            _nonnegative("sensitivity_l", self.sensitivity_l)

    @property
    def prefix_invariant(self) -> bool:
        """Each coupled row must be an ancestor."""
        return self.row_coupling_axes.issubset(self.ancestor_mask)

    @property
    def is_offer(self) -> bool:
        return self.is_draft_only or self.role in ("draft", "offer", "peek")

    @property
    def consumes_gradient(self) -> bool:
        return not self.detached and (self.phase != "forward" or self.role in ("adjoint", "training_loss"))

    def exposes_draw(self, committed_slots: frozenset[int] = frozenset()) -> bool:
        if self.role in ("draw", "commit", "accept") or self.verify_mode != "none":
            return True
        return any(slot.slot_id in committed_slots or
                   (slot.storage_kind == "episode_rw" and not (self.is_offer and self.has_rollback))
                   for slot in self.state_writes)


def _merge_sources(groups: list[dict[str, Fidelity]]) -> dict[str, Fidelity]:
    """At a fork, count each source once at its largest propagated bound."""
    merged: dict[str, Fidelity] = {}
    for group in groups:
        for source, bound in group.items():
            if source not in merged or bound.kl_mbpb > merged[source].kl_mbpb:
                merged[source] = bound
    return merged


def _verification_ancestors(
    node: StochasticNode, nodes: dict[str, StochasticNode], *, drafts_only: bool = False,
) -> tuple[StochasticNode, ...]:
    """Walk strict ancestors, optionally collecting only pending draft offers."""
    found: dict[str, StochasticNode] = {}
    pending = list(node.parents)
    while pending:
        name = pending.pop()
        if name in found:
            continue
        ancestor = nodes[name]
        found[name] = ancestor
        # Each verifier is checked in its own right. Only rejection proves
        # offer independence, so a coupled relay cannot end a rejection walk.
        if drafts_only and ancestor.verify_mode in ("rejection", node.verify_mode):
            continue
        pending.extend(ancestor.parents)
    if drafts_only:
        return tuple(p for p in found.values() if p.is_offer)
    return tuple(found.values())


def _typing_codes(node: StochasticNode, nodes: dict[str, StochasticNode], *,
                  policy_ceiling_mbpb: float | None = None,
                  max_mbpb: float | None = None) -> tuple[str, ...]:
    """Check both orientations of verification, including inputs hidden by relays."""
    ancestors = _verification_ancestors(node, nodes)
    errors: list[str] = []
    if not node.prefix_invariant or any(not p.prefix_invariant for p in ancestors):
        errors.append("target_prefix_invariant")
    if node.verify_mode not in ("rejection", "coupled"):
        return tuple(errors)
    rejection = node.verify_mode == "rejection"

    # Structural diagnostics also run outside the DAG. Only the aggregate
    # proof knows the selected ceiling, so check the pair budget there.
    def check(draft: StochasticNode, target: StochasticNode) -> tuple[str, ...]:
        if not rejection:
            return check_coupled_verify_typing(draft, target)
        if policy_ceiling_mbpb is None:
            return tuple(_rejection_violations(draft, target))
        return check_reject_verify_typing(draft, target, max_mbpb=max_mbpb,
                                          policy_ceiling_mbpb=policy_ceiling_mbpb)

    drafts = _verification_ancestors(node, nodes, drafts_only=True)
    if drafts:
        for draft in drafts:
            errors.extend(check(draft, node))
    elif node.parents:
        for parent in node.parents:
            errors.extend(check(node, nodes[parent]))
    else:
        # A standalone rejection offer has no target draw to collide with.
        target = replace(node, rng_domain=RngDomain("none", "none"),
                         fidelity=Fidelity.exact()) if rejection else node
        errors.extend(check(node, target))
    if rejection:
        if not node.offer_measurable_pre_draw:
            errors.append("offer_not_measurable_pre_draw")
        # A random input used only to construct an offer belongs to that
        # proposal. A second path bypassing the offer is a true target input.
        def lineages(roots, *, stop_at_offers=False):
            found, seen = set(), set()
            pending = list(roots)
            while pending:
                current = pending.pop()
                if current.node_id in seen or (stop_at_offers and current.is_offer):
                    continue
                seen.add(current.node_id)
                if current.rng_domain.kind != "none":
                    found.add(current.rng_domain.lineage)
                pending.extend(nodes[p] for p in current.parents)
            return found

        target_lineages = lineages((nodes[p] for p in node.parents), stop_at_offers=True)
        if drafts and node.rng_domain.kind != "none":
            target_lineages.add(node.rng_domain.lineage)
        proposals = lineages(drafts) if drafts else (
            {node.rng_domain.lineage} if node.rng_domain.kind != "none" else set())
        if proposals & target_lineages:
            errors.append("rng_lineage_conflict")
    return tuple(dict.fromkeys(errors))


def _ordered_stores(order):
    """Last writer per byte. A uniform subtree needs just one assignment."""
    bounds = defaultdict(set)
    for node in order:
        for span in node.state_writes:
            bounds[span.slot_id].update((span.offset, span.offset + span.nbytes))
    # Only write boundaries matter. Full replacements always hit the root.
    edges = {slot: sorted(points) for slot, points in bounds.items()}
    trees = {slot: {1: None} for slot in edges}

    def visit(tree, points, index, lo, hi, start, end, writer, found):
        if points[hi] <= start or end <= points[lo]:
            return
        if writer is not None and start <= points[lo] and points[hi] <= end:
            tree[index] = writer
            return
        if index in tree:
            if writer is None:
                if tree[index] is not None:
                    found.add(tree[index])
                return
            tree[2 * index] = tree[2 * index + 1] = tree.pop(index)
        mid = (lo + hi) // 2
        visit(tree, points, 2 * index, lo, mid, start, end, writer, found)
        visit(tree, points, 2 * index + 1, mid, hi, start, end, writer, found)

    def reaching(node, read):
        points = edges.get(read.slot_id)
        if not points:
            return ()
        found = set()
        visit(trees[read.slot_id], points, 1, 0, len(points) - 1,
              read.offset, read.offset + read.nbytes, None, found)
        return (name for _, name in sorted(found))

    # Store source ordinals even if visits are processed in a different
    # order. Parent order is part of the diagnostic and descriptor contract.
    ordinal = {n.node_id: i for i, n in enumerate(order)}

    def publish(node):
        for j, span in enumerate(node.state_writes):
            points = edges[span.slot_id]
            visit(trees[span.slot_id], points, 1, 0, len(points) - 1,
                  span.offset, span.offset + span.nbytes, ((ordinal[node.node_id], j), node.node_id), None)

    return reaching, publish


def _ambiguous_stores(order):
    """Sweep byte intervals with bit sets of active and shadowed writes.

    Explicit reverse edges can make the combined visit/ancestry relation
    non-transitive. Even a shadowed store may therefore shadow another.
    """
    bits = {n.node_id: 1 << i for i, n in enumerate(order)}
    ancestors = {}
    writers = defaultdict(list)
    for node in order:
        prior = 0
        for parent in node.parents:
            prior |= bits[parent] | ancestors[parent]
        ancestors[node.node_id] = prior
        for span in node.state_writes:
            writers[span.slot_id].append((node, span.offset, span.offset + span.nbytes))

    def before(a, b):
        return (bits[a.node_id] & ancestors[b.node_id]
                or (a.visit_id < b.visit_id and not bits[b.node_id] & ancestors[a.node_id]))

    # Cache one dominance mask per write, never per (reader, writer) pair.
    masks = {}

    def reaching(node, read):
        stores = writers[read.slot_id]
        events = []
        start, end = read.offset, read.offset + read.nbytes
        for i, (writer, lo, hi) in enumerate(stores):
            if writer is node or hi <= start or end <= lo or before(node, writer):
                continue
            hidden = 0
            if before(writer, node):
                key = (read.slot_id, writer.node_id)
                if key not in masks:
                    masks[key] = sum(1 << j for j, (other, _, _) in enumerate(stores)
                                     if before(other, writer))
                hidden = masks[key]
            events.append((max(start, lo), i, hidden))
            events.append((min(end, hi), i, 0))
        # Range union tree keeps the OR of all active shadow masks in
        # O(log W) updates per boundary, including overlapping partial writes.
        size = len(stores)
        tree = [0] * (2 * size)
        active = result = 0
        previous = start
        for pos, i, hidden in sorted(events):
            if previous < pos:
                result |= active & ~tree[1]
                previous = pos
            active ^= 1 << i
            k = size + i
            tree[k] = hidden
            while k > 1:
                k //= 2
                tree[k] = tree[2 * k] | tree[2 * k + 1]
        while result:
            bit = result & -result
            yield stores[bit.bit_length() - 1][0].node_id
            result ^= bit

    return reaching


@dataclass(frozen=True, slots=True)
class StochasticTransitionDAG:
    """A finite graph with one shared approximation budget across its outputs."""

    nodes: tuple[StochasticNode, ...]
    approx_budget_mbpb: float | None = None
    committed_slots: frozenset[int] = frozenset()
    policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB

    def __post_init__(self) -> None:
        _budget(self.policy_ceiling_mbpb, self.approx_budget_mbpb)
        # Keep node-by-node verifier diagnostics and aggregate proofs on
        # the same graph, including offers conveyed only through storage.
        self._resolve_dependencies()

    def topological_order(self) -> tuple[StochasticNode, ...]:
        """Return parent-first transitions including inferred byte producers."""
        nodes = {node.node_id: node for node in self.nodes}
        if len(nodes) != len(self.nodes):
            raise ValueError("duplicate node ID")
        if any(parent not in nodes for node in self.nodes for parent in node.parents):
            raise ValueError("unknown parent node")
        graph = TopologicalSorter({name: node.parents for name, node in nodes.items()})
        return tuple(nodes[name] for name in graph.static_order())

    def _resolve_dependencies(self) -> None:
        """Within a visit only explicit dependencies prove order, never tuple position."""
        order = self.topological_order()
        if not any(n.state_reads for n in order) or not any(n.state_writes for n in order):
            return
        nodes = {node.node_id: node for node in self.nodes}

        # A monotone chain needs no sorting. Within a visit require an
        # explicit edge between consecutive nodes to prove total order.
        ordered = all(a.visit_id < b.visit_id or
                      (a.visit_id == b.visit_id and a.node_id in b.parents)
                      for a, b in zip(order, order[1:]))
        sweep = order
        if not ordered and len({n.visit_id for n in order}) == len(order):
            # A topological traversal can emit unrelated later visits first.
            ordered = all(nodes[p].visit_id < n.visit_id for n in order for p in n.parents)
            if ordered:
                sweep = sorted(order, key=lambda n: n.visit_id)
        if ordered:
            reaching, publish = _ordered_stores(order)
        else:
            reaching = _ambiguous_stores(order)
        for node in sweep:
            parents = dict.fromkeys(node.parents)
            for read in node.state_reads:
                parents.update(dict.fromkeys(reaching(node, read)))
            if ordered:
                publish(node)
            if tuple(parents) != node.parents:
                nodes[node.node_id] = replace(node, parents=tuple(parents))
        object.__setattr__(self, "nodes", tuple(nodes.values()))
        self.topological_order()  # Reject cycles introduced by ambiguous memory dependencies.

    def dependency_violations(self) -> tuple[tuple[str, str], ...]:
        """Return each invalid dependency as a node ID and a diagnostic code."""
        return self._dependency_violations(self.topological_order())

    def _dependency_violations(self, order: tuple[StochasticNode, ...]) -> tuple[tuple[str, str], ...]:
        """Trace draw and gradient dependencies through every visit and relay.

        A detach cuts gradient flow only. It cannot hide a sampled value
        from a later proposal. Non-detached gradient consumers must never
        cross a stop-gradient, including losses evaluated on the forward pass.
        """
        post_draw: set[str] = set()
        stopped: set[str] = set()
        errors = []
        for node in order:
            name = node.node_id
            if not post_draw.isdisjoint(node.parents):
                if node.is_offer:
                    errors.append((name, "post_draw_peek"))
                post_draw.add(name)
            if node.exposes_draw(self.committed_slots):
                post_draw.add(name)
            if not stopped.isdisjoint(node.parents):
                if node.consumes_gradient:
                    errors.append((name, "stopgrad_leak"))
                if not node.detached:
                    stopped.add(name)
            if node.role == "stopgrad":
                stopped.add(name)
        return tuple(errors)

    def aggregate_fidelity(self) -> Fidelity:
        """Compose along edges, joining distinct sources at merges and sinks.

        For a jointly calibrated pair of approximations, the node carries the
        joint bound. Invalid upstream guarantees still invalidate the graph.
        """
        ceiling = self.policy_ceiling_mbpb
        budget = _budget(ceiling, self.approx_budget_mbpb)
        order = self.topological_order()
        dependencies = self._dependency_violations(order)
        if dependencies:
            return Fidelity.bottom(",".join(dict.fromkeys(code for _, code in dependencies)))

        def total(sources: dict[str, Fidelity]) -> Fidelity:
            bounds = sources.values()
            weakest = max(bounds, key=fidelity_rank, default=Fidelity.exact())
            if weakest.kind != "A":
                return weakest
            try:
                kl = fsum(b.kl_mbpb for b in bounds)
            except OverflowError:
                return Fidelity.bottom("approx_budget_exceeded")
            return Fidelity.approx(kl, min(1.0, fsum(b.tv for b in bounds)), budget,
                                   policy_ceiling_mbpb=ceiling)

        nodes = {node.node_id: node for node in order}
        outputs: dict[str, dict[str, Fidelity]] = {}
        used: set[str] = set()
        for node in order:
            used.update(node.parents)
            sources = _merge_sources([outputs[p] for p in node.parents])
            upstream = total(sources)
            if upstream.kind == "BOTTOM":
                return upstream
            local = node.fidelity
            if local.kind == "BOTTOM":
                return local
            if node.verify_mode != "none":
                errors = _typing_codes(node, nodes, policy_ceiling_mbpb=ceiling, max_mbpb=budget)
                if errors:
                    return Fidelity.bottom(",".join(errors))
            if node.verify_mode in ("rejection", "coupled"):
                local = join_parallel(Fidelity.distribution(), local, budget, policy_ceiling_mbpb=ceiling)
                drafts = _verification_ancestors(node, nodes, drafts_only=True)
                # A draft source can also reach this verification through an
                # ordinary input, even one feeding back into a draft relay.
                ordinary = {source for consumer in (node, *drafts) for p in consumer.parents
                            if not nodes[p].is_offer for source in outputs[p]}
                for draft in drafts:
                    if draft.node_id not in ordinary:
                        sources.pop(draft.node_id, None)
                upstream = total(sources)
            if node.joint_calibrated and upstream.kind == local.kind == "A":
                sources.clear()
                upstream = Fidelity.exact()
            result = compose_sequential(upstream, local,
                                        sensitivity_l=node.sensitivity_l, max_mbpb=budget,
                                        policy_ceiling_mbpb=ceiling)
            if result.kind == "BOTTOM":
                return result
            if result.kind == "A" and (node.role in ("draw", "commit", "accept", "state", "training_loss")
                                       or any(s.slot_id in self.committed_slots for s in node.state_writes)):
                return Fidelity.bottom("active_observer_approximation")
            if node.role == "training_loss" and result.kind != "Z":
                return Fidelity.bottom("training_loss_requires_exact")
            if node.sensitivity_l is not None:
                for source, bound in sources.items():
                    sources[source] = compose_sequential(
                        bound, Fidelity.exact(), sensitivity_l=node.sensitivity_l, max_mbpb=budget,
                        policy_ceiling_mbpb=ceiling)
            if local.kind != "Z":
                sources[node.node_id] = local
            outputs[node.node_id] = sources
        return total(_merge_sources([group for name, group in outputs.items() if name not in used]))


def _pair_violations(draft: StochasticNode, target: StochasticNode) -> list[str]:
    errors = []
    if draft.fidelity.kind == "BOTTOM":
        errors.append("draft_bottom")
    if target.fidelity.kind == "BOTTOM":
        errors.append("target_bottom")
    for role, node in (("draft", draft), ("target", target)):
        try:
            PrefixInvariant(ancestor_only=node.prefix_invariant).validate()
        except ValueError:
            errors.append(f"{role}_prefix_invariant")
    return errors


def _rejection_violations(draft: StochasticNode, target: StochasticNode) -> list[str]:
    errors = _pair_violations(draft, target)
    a, b = draft.rng_domain, target.rng_domain
    writes_episode = any(slot.storage_kind == "episode_rw" for slot in draft.state_writes)
    contract = DraftKLNeutral(
        target_unchanged=draft.has_rollback or not writes_episode,
        rng_isolated="none" in (a.kind, b.kind) or a.lineage != b.lineage,
        proposal_law_preserved=draft.offer_measurable_pre_draw,
    )
    if contract.target_unchanged is not True:
        errors.append("draft_rollback_required")
    if contract.rng_isolated is not True:
        errors.append("rng_lineage_conflict")
    if contract.proposal_law_preserved is not True:
        errors.append("offer_not_measurable_pre_draw")
    if not draft.offer_measurable_pre_draw or (
            target.node_id in draft.parents and (draft.is_offer or target.role in ("draw", "commit"))):
        errors.append("post_draw_peek")
    return errors


def check_reject_verify_typing(
    draft: StochasticNode, target: StochasticNode, *, max_mbpb: float | None = None,
    policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB,
) -> tuple[str, ...]:
    """Check rejection offers before the target draws from its own random stream."""
    errors = _rejection_violations(draft, target)
    budget = _budget(policy_ceiling_mbpb, max_mbpb)
    if ("A" in (draft.fidelity.kind, target.fidelity.kind)
            and draft.fidelity.kl_mbpb + target.fidelity.kl_mbpb >= budget):
        errors.append("joint_approx_budget_exceeded")
    return tuple(errors)


def check_coupled_verify_typing(draft: StochasticNode, target: StochasticNode) -> tuple[str, ...]:
    """Check that both routes address the same Gumbel field for each full argmax."""
    errors = _pair_violations(draft, target)
    if draft.rng_domain.kind != "gumbel_field" or draft.rng_domain != target.rng_domain:
        errors.append("gumbel_field_mismatch")
    if not target.full_vocab_argmax:
        errors.append("full_vocab_argmax_required")
    if not draft.has_rollback:
        errors.append("draft_rollback_required")
    return tuple(errors)


def effective_verify_fidelity(draft: StochasticNode, target: StochasticNode,
                              mode: VerifyMode, *, max_mbpb: float | None = None,
                              policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB) -> Fidelity:
    """Type the emitted law of verify_tree_exact without performing any draws."""
    budget = _budget(policy_ceiling_mbpb, max_mbpb)
    if mode == "none":
        errors = ()
    elif mode == "rejection":
        errors = check_reject_verify_typing(draft, target, max_mbpb=budget,
                                            policy_ceiling_mbpb=policy_ceiling_mbpb)
    elif mode == "coupled":
        errors = check_coupled_verify_typing(draft, target)
    elif mode == "greedy":
        errors = tuple(_pair_violations(draft, target))
    else:
        return Fidelity.bottom("unknown_verify_mode")
    if errors:
        return Fidelity.bottom(",".join(errors))
    baseline = Fidelity.exact() if mode in ("none", "greedy") else Fidelity.distribution()
    return join_parallel(baseline, target.fidelity, budget, policy_ceiling_mbpb=policy_ceiling_mbpb)


@dataclass(frozen=True, slots=True)
class StreamSpec:
    """Conditional acceptance rates by depth. Missing depths have zero gain."""

    stream_id: str
    accept_rates: tuple[float, ...]
    max_m: int
    ctx_len: int
    max_ctx_cap: int = 32768
    draft_ms_per_token: float = 0.0

    def __post_init__(self) -> None:
        _integer("max_m", self.max_m, 1)
        _integer("ctx_len", self.ctx_len)
        _integer("max_ctx_cap", self.max_ctx_cap, 1)
        _nonnegative("draft_ms_per_token", self.draft_ms_per_token)
        for rate in self.accept_rates:
            _nonnegative("acceptance rate", rate)
            if rate > 1:
                raise ValueError("acceptance rates must be at most one")

    def _limit(self, cap_m: int) -> int:
        return min(cap_m, self.max_m, max(0, self.max_ctx_cap - self.ctx_len))


@dataclass(frozen=True, slots=True)
class RaggedAllocation:
    """Expected accepted tokens including roots, with concurrent draft delay."""

    cap_m: int
    widths: tuple[int, ...]
    expected_gain: float
    draft_delay_ms: float


def _allocation(streams: tuple[StreamSpec, ...], cap_m: int,
                widths: tuple[int, ...]) -> RaggedAllocation:
    gain = fsum(p for stream, width in zip(streams, widths, strict=True) if width > 0
                for p in accumulate(stream.accept_rates[:width - 1], mul, initial=1.0))
    delay = max(((width - 1) * stream.draft_ms_per_token
                 for stream, width in zip(streams, widths, strict=True) if width > 0), default=0.0)
    return RaggedAllocation(cap_m, widths, gain, delay)


def kkt_ragged_allocate(
    streams: tuple[StreamSpec, ...], row_budget: int, *,
    allowed_caps: tuple[int, ...] = (1, 4, 8, 16),
) -> tuple[RaggedAllocation, ...]:
    """Select the largest remaining marginal survival at each feasible depth.

    Exhausted streams (ctx_len >= max_ctx_cap) receive zero rows and zero
    expected tokens. Marginals in each active stream never increase, so the
    heap always exposes an optimal next row. Equal marginals favor the earlier
    stream.
    """
    active_count = sum(s.ctx_len < s.max_ctx_cap for s in streams)
    _integer("row_budget", row_budget, active_count)
    plans = []
    for cap in allowed_caps:
        _integer("cap_m", cap, 1)
        widths = [int(s._limit(cap) > 0) for s in streams]
        heap: list[tuple[float, int]] = []

        def offer(i: int, survival: float) -> None:
            stream, width = streams[i], widths[i]
            if width > 0 and width < stream._limit(cap) and width <= len(stream.accept_rates):
                marginal = survival * stream.accept_rates[width - 1]
                if marginal > 0:
                    heappush(heap, (-marginal, i))

        for i in range(len(streams)):
            if widths[i] > 0:
                offer(i, 1.0)
        for _ in range(row_budget - sum(widths)):
            if not heap:
                break
            negative_gain, i = heappop(heap)
            widths[i] += 1
            offer(i, -negative_gain)
        plans.append(_allocation(streams, cap, tuple(widths)))
    return tuple(plans)


def exhaustive_ragged_optimum(streams: tuple[StreamSpec, ...], row_budget: int,
                              cap_m: int) -> RaggedAllocation:
    """Enumerate feasible widths for small instances, avoiding zero-gain rows."""
    active_count = sum(s.ctx_len < s.max_ctx_cap for s in streams)
    _integer("row_budget", row_budget, active_count)
    _integer("cap_m", cap_m, 1)
    extra = row_budget - active_count
    choices = [
        (0,) if s._limit(cap_m) == 0 else range(1, min(s._limit(cap_m), extra + 1) + 1)
        for s in streams
    ]
    candidates = (_allocation(streams, cap_m, widths)
                  for widths in product(*choices) if sum(widths) <= row_budget)
    return max(candidates, key=lambda plan: (plan.expected_gain, -sum(plan.widths), plan.widths))


@dataclass(frozen=True, slots=True)
class RealizedCreditBudget:
    """A hard deadline funded solely by the stream's committed tokens."""

    stream_id: str
    committed_tokens: int
    expected_accept_len: float
    rate_tok_per_ms: float
    elapsed_ms: float
    step_ms: float
    min_self_step_ms: float = 0.0
    switch_ms: float = 0.0
    jitter_guard_ms: float = 0.0
    stream_in_step: bool = True
    funding_uses_expected: bool = False

    def __post_init__(self) -> None:
        _integer("committed_tokens", self.committed_tokens)
        _require_boolean_fields(self, "stream_in_step", "funding_uses_expected")
        _nonnegative("expected_accept_len", self.expected_accept_len)
        for name in ("elapsed_ms", "step_ms", "min_self_step_ms", "switch_ms", "jitter_guard_ms"):
            _nonnegative(name, getattr(self, name))

    def _slack(self, tokens: float) -> float:
        if (type(self.rate_tok_per_ms) not in (float, int)
                or not isfinite(self.rate_tok_per_ms) or self.rate_tok_per_ms <= 0):
            raise ValueError("rate_tok_per_ms must be finite and positive")
        reserve = 0.0 if self.stream_in_step else self.min_self_step_ms + self.switch_ms
        try:
            slack = (tokens / self.rate_tok_per_ms - self.elapsed_ms - self.step_ms
                     - reserve - self.jitter_guard_ms)
        except OverflowError as exc:
            raise ValueError("credit slack must be finite") from exc
        if not isfinite(slack):
            raise ValueError("credit slack must be finite")
        return slack

    def slack_ms(self) -> float:
        """Return remaining time after all required reservations."""
        return self._slack(self.committed_tokens)

    def diagnostic_expected_slack_ms(self) -> float:
        """Estimate slack from expected acceptance for diagnostics only."""
        return self._slack(self.expected_accept_len)

    def violations(self) -> tuple[str, ...]:
        """Report improper credit and realized deadline misses independently."""
        errors = []
        if self.funding_uses_expected:
            errors.append("expected_credit_hard_deadline")
        if self.slack_ms() < 0:
            errors.append("negative_realized_credit_slack")
        return tuple(errors)


class FidelityTier(str, Enum):
    EXACT_0ULP = "Exact0ULP"
    REAL_EXACT_BOUNDED_FP = "RealExactBoundedFP"
    DISTRIBUTION_EXACT = "DistributionExact"
    ARGMAX_EXACT = "ArgmaxExact"
    BOUNDED_METRIC = "BoundedMetric"


ObserverKind = Literal["values", "gradients", "bounded_tensor", "law", "greedy_id"]


def fidelity_tier_rank(tier: FidelityTier) -> int:
    """Break ties among already admissible proofs for a particular observer."""
    require(type(tier) is FidelityTier, "unknown fidelity tier")
    return tuple(FidelityTier).index(tier)


def admits_observer_fidelity(max_fidelity: FidelityTier, observe: ObserverKind,
                             tier: FidelityTier, bound: float = 0.0, *,
                             fp32_dot_limit: float = 0.0, finite_vjp: bool = False) -> bool:
    require(type(tier) is FidelityTier and type(max_fidelity) is FidelityTier,
            "unknown fidelity tier")
    require(type(observe) is str and observe in get_args(ObserverKind), "unknown observer")
    require(type(bound) in (int, float) and bound >= 0 and isfinite(bound), "invalid envelope")
    if tier is FidelityTier.EXACT_0ULP:
        return bound == 0
    if tier is not max_fidelity:
        return False
    if tier is FidelityTier.REAL_EXACT_BOUNDED_FP:
        return ((observe == "bounded_tensor" or observe == "gradients" and finite_vjp is True)
                and type(fp32_dot_limit) in (int, float) and 0 < bound <= fp32_dot_limit < 1)
    if tier is FidelityTier.DISTRIBUTION_EXACT:
        return observe == "law" and bound == 0
    if tier is FidelityTier.ARGMAX_EXACT:
        return observe == "greedy_id" and bound == 0
    return False


def project_tier_to_fidelity(tier: FidelityTier, *, kl_mbpb: float = 0.0,
                             tv: float = 0.0,
                             policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB) -> Fidelity:
    require(type(tier) is FidelityTier, "unknown fidelity tier")
    _budget(policy_ceiling_mbpb)
    if tier is FidelityTier.EXACT_0ULP:
        return Fidelity.exact(policy_ceiling_mbpb)
    if tier is FidelityTier.DISTRIBUTION_EXACT:
        return Fidelity.distribution(policy_ceiling_mbpb)
    if tier is FidelityTier.BOUNDED_METRIC:
        return Fidelity.approx(kl_mbpb, tv, policy_ceiling_mbpb=policy_ceiling_mbpb)
    return Fidelity.bottom("requires downstream error proof or ID-only interface")


def gamma_rational(n: int, bits: int = 24) -> Fraction:
    require(type(n) is int and type(bits) is int and bits >= 0 and 0 <= n < 1 << bits,
            "unbounded roundoff")
    return Fraction(n, (1 << bits) - n)


def dot_error_bound(old: int, new: int, bits: int = 24) -> float:
    require(type(old) is int and type(new) is int, "invalid dot lengths")
    return nextafter(float(gamma_rational(2 * old, bits) + gamma_rational(2 * new, bits)), inf)


def compose_real_exact_bounds(bounds: tuple[float, ...] | list[float], *,
                              max_allowed_bound: float = 0.02,
                              mode: Literal["sequential_rel", "parallel_linf"] = "sequential_rel") -> float:
    """Compose relative errors in sequence or independent leaves in the sup norm."""
    require(type(max_allowed_bound) is float and isfinite(max_allowed_bound)
            and 0 < max_allowed_bound < 1, "invalid real-exact limit")
    require(type(bounds) in (tuple, list) and bounds
            and all(type(b) is float and isfinite(b) and 0 < b <= max_allowed_bound for b in bounds),
            "invalid or excessive real-exact bound")
    require(mode in ("sequential_rel", "parallel_linf"), "unknown bound composition")
    if mode == "parallel_linf" or len(bounds) == 1:
        return max(bounds)
    acc = Fraction(1)
    for b in bounds:
        acc *= 1 + Fraction(b)
        require(acc - 1 <= max_allowed_bound, "excessive composite real-exact bound")
    out = nextafter(float(acc - 1), inf)
    require(out <= max_allowed_bound < 1, "excessive composite real-exact bound")
    return out


def _compact_dot_bound(old_len, new_len, mantissa_bits):
    require(type(old_len) is type(new_len) is int and 0 < new_len < old_len,
            "invalid compact dot lengths")
    require(type(mantissa_bits) is int and mantissa_bits in (24, 53), "invalid mantissa bits")
    return dot_error_bound(old_len, new_len, mantissa_bits)


@dataclass(frozen=True, slots=True)
class RealExactErrorCertificate:
    """Componentwise error factor relative to the sum of absolute products."""

    old_len: int
    new_len: int
    mantissa_bits: int = 24
    bound: float = 0.0
    max_allowed_bound: float = 0.02
    input_dtype: Literal["bf16", "fp32", "fp64"] = "bf16"
    accum_dtype: Literal["fp32", "fp64"] = "fp32"

    def __post_init__(self) -> None:
        require(type(self.input_dtype) is str and self.input_dtype in ("bf16", "fp32", "fp64")
                and type(self.accum_dtype) is str and self.accum_dtype in ("fp32", "fp64"),
                "invalid dot dtypes")
        expected = _compact_dot_bound(self.old_len, self.new_len, self.mantissa_bits)
        require(self.mantissa_bits == 24 or self.accum_dtype == "fp64",
                "bound exceeds accumulator precision")
        compose_real_exact_bounds((self.bound,), max_allowed_bound=self.max_allowed_bound)
        require(self.bound == expected, "incorrect dot error bound")


def make_dot_error_certificate(old_len: int, new_len: int, *, max_allowed_bound: float = 0.02,
                               mantissa_bits: int = 24, input_dtype: str = "bf16",
                               accum_dtype: str = "fp32") -> RealExactErrorCertificate:
    bound = _compact_dot_bound(old_len, new_len, mantissa_bits)
    return RealExactErrorCertificate(old_len, new_len, mantissa_bits, bound, max_allowed_bound,
                                     input_dtype, accum_dtype)


FP32_SUBNORMAL_QUANTUM = 2.0**-149
FP64_SUBNORMAL_QUANTUM = 2.0**-1074


def _chain_growth(k, r, bits):
    require(type(k) is int and type(r) is int, "invalid chain lengths")
    return (1 + gamma_rational(2 * k, bits)) * (1 + gamma_rational(2 * r, bits))


def chain_error_bound(k: int, r: int, bits: int = 24) -> float:
    """Relative coefficient for (AB)C vs A(BC), with inner dimensions k, r.

    Multiply by the exact |A| @ |B| @ |C| and add chain_underflow_bound.
    The coefficient alone assumes no underflow.
    """
    return nextafter(float(2 * (_chain_growth(k, r, bits) - 1)), inf)


def chain_underflow_bound(k: int, r: int, bits: int = 24, *,
                          max_abs_a: float | None = None, max_abs_c: float | None = None) -> float:
    """Absolute term for round-to-nearest, gradual underflow and no overflow.

    Each length-d dot has at most 2d roundings of at most half a quantum
    absolute error in addition to relative error. The outer dots contribute
    k+r quanta. Each of the k*r inner contributions can be amplified by
    |A| or |C|. Both stages' relative growth bounds apply to all terms.
    Omitted entrywise maxima default to the format's largest finite value.
    """
    require(bits in (24, 53), "invalid chain precision")
    growth = _chain_growth(k, r, bits)
    quantum = FP32_SUBNORMAL_QUANTUM if bits == 24 else FP64_SUBNORMAL_QUANTUM
    largest = float.fromhex("0x1.fffffep127" if bits == 24 else "0x1.fffffffffffffp1023")
    a = largest if max_abs_a is None else max_abs_a
    c = largest if max_abs_c is None else max_abs_c
    require(all(type(x) in (int, float) and 0 <= x <= largest for x in (a, c)),
            "invalid chain magnitude")
    # Keep even half-quantum contributions and the sum of two FP64 maxima exact.
    units = k + r + k * r * (Fraction(a) + Fraction(c))
    return nextafter(float(units * growth * Fraction(quantum)), inf)


def hadamard128_error_bound() -> float:
    return nextafter(float(128 * gamma_rational(18)), inf)


def combine_metric_fidelities(parts, *, sequential: bool = False,
                              sensitivities: tuple[float, ...] = (),
                              policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB) -> Fidelity:
    out = Fidelity.exact(policy_ceiling_mbpb)
    for i, part in enumerate(parts):
        if sequential:
            scale = sensitivities[i - 1] if 0 < i <= len(sensitivities) else None
            out = compose_sequential(out, part, sensitivity_l=scale, tv_sensitivity_l=scale,
                                     policy_ceiling_mbpb=policy_ceiling_mbpb)
        else:
            out = join_parallel(out, part, policy_ceiling_mbpb=policy_ceiling_mbpb)
        require(out.kind != "BOTTOM", "unproved composition")
    return out
