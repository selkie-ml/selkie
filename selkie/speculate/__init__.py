"""Portable speculative decoding with transactional target and draft adapters.

    with TieredSpeculator(target, draft, table=vocab_bytes) as session:
        session.start_episode(prompt, SamplingConfig(DecodeMode.COUPLED, seed=9))
        tokens = session.generate(128)
    receipt = session.wipe()  # idempotent after context exit

Pass a ByteTable for lexical proposals. Without it, Tier 0 can still copy
token sequences. Omit the draft for copy-only decoding or pass use_tier0=False
for a neural-only session. Evidence pages contain up to 64 authorized IDs each.

The target consumes the prompt except its last token via optional prefill()
or starts with that prefix already loaded. Tree row zero consumes the pending
token. Each committed row produces one output, leaving the last output pending
for the next round. Adapter-owned taps, logits and projections are borrowed
and must be covered by the adapter's own cleanup and wipe receipt.
"""
from importlib import import_module

from .types import (
    DEFAULT_ROUND_COSTS, CandidateTree, Capabilities, Decision, DecodeMode,
    DraftAdapter, DraftRow, EpisodeTelemetry, OfferLaw, RelayResult, RoundCostModel,
    RoundTelemetry, SamplingConfig, TargetAdapter, WipeReceipt, validate_tree,
)
from .shortlist import DynamicShortlist
from .tier0 import ByteTable, Tier0Speculator
from .frontier import build_hybrid_tree, build_hybrid_trees, build_neural_tree, q_fused
from .verifier import (
    audit_losslessness_enumeration, audit_monte_carlo_chi2, audit_stochastic_rejection_kl,
    gumbel_field, offer_masses_q, target_nucleus, verify_tree_exact,
)
from .router import Action, AdaptiveRouter
from .session import TieredSpeculator
from .binary_fork import (
    BinaryForkTopology, continuation_value, plan_binary_fork_tree, root_confidence_bin,
    select_binary_fork_parents, validate_at_most_one_binary_fork,
)
from .q048_verify import (
    BPB_PER_NAT, Q048_BITS, Q048_DITHER, Q048_HAMILTON_THRESHOLD, Q048_SCALE, q048_decode_cdf,
    q048_encode_cdf, q048_hamilton_renorm, q048_mod_threshold, q048_mul_high,
    q048_offer_masses, q048_ordinal_below, q048_residual_split, q048_sample_verify,
    q048_score_limits, q048_select, quantize_q048,
)
from .sibling_coupling import (
    PendingSubtreeContinuation, SplitJournalLayout, SplitJournalTransaction,
    build_split_journal_layout, enumerate_exact_coupling_marginal, extract_pending_subtree,
    residual_sibling_coupling_exact, residual_sibling_coupling_fp64,
    residual_sibling_step_exact, verify_pruned_tree_exact,
)

# Standalone decoding has no dependency on the model storage planner.
_STORAGE_EXPORTS = (
    "ORDERED_DELTA_RULE", "PAIRED_BUS_DESTINATION", "PAIRED_BUS_RULE", "PAIRED_BUS_SOURCE",
    "PAIRED_STORAGE_LAG", "PAIRED_STORAGE_VERSION", "PairedEpisodeStoragePlan",
    "PairedWideHiddenBus", "build_ordered_target_storage_plan",
    "build_paired_storage_plan_v3", "validate_paired_storage_plan_v3",
)


def __getattr__(name):
    if name.endswith("_COSTS"):
        return getattr(import_module("selkie.speculate.types"), name)
    if name in _STORAGE_EXPORTS:
        return getattr(import_module("selkie.speculate.paired_storage"), name)
    raise AttributeError(name)


__all__ = [
    "DEFAULT_ROUND_COSTS", "Action", "AdaptiveRouter", "ByteTable", "CandidateTree",
    "Capabilities", "Decision", "DecodeMode", "DraftAdapter", "DraftRow",
    "DynamicShortlist", "EpisodeTelemetry", "OfferLaw", "RelayResult",
    "RoundCostModel", "RoundTelemetry", "SamplingConfig", "TargetAdapter",
    "Tier0Speculator", "TieredSpeculator", "WipeReceipt",
    "audit_losslessness_enumeration", "audit_monte_carlo_chi2", "audit_stochastic_rejection_kl",
    "build_hybrid_tree", "build_hybrid_trees", "build_neural_tree", "gumbel_field", "offer_masses_q", "q_fused",
    "target_nucleus", "validate_tree", "verify_tree_exact",
    "BinaryForkTopology", "continuation_value", "plan_binary_fork_tree",
    "root_confidence_bin", "select_binary_fork_parents", "validate_at_most_one_binary_fork",
    *_STORAGE_EXPORTS,
    "BPB_PER_NAT", "Q048_BITS", "Q048_DITHER", "Q048_HAMILTON_THRESHOLD", "Q048_SCALE",
    "q048_decode_cdf", "q048_encode_cdf", "q048_hamilton_renorm", "q048_mod_threshold",
    "q048_mul_high", "q048_offer_masses", "q048_ordinal_below", "q048_residual_split",
    "q048_sample_verify", "q048_score_limits", "q048_select", "quantize_q048",
    "PendingSubtreeContinuation", "SplitJournalLayout", "SplitJournalTransaction",
    "build_split_journal_layout", "enumerate_exact_coupling_marginal",
    "extract_pending_subtree", "residual_sibling_coupling_exact",
    "residual_sibling_coupling_fp64", "residual_sibling_step_exact",
    "verify_pruned_tree_exact",
]
