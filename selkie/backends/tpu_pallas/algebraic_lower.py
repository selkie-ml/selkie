"""Translate certified algebraic dispatch descriptors without mutating a tape."""
from ...contracts import require
from ...dsl import AlgebraicRuleId as Rule
from ...lower.execution_plan import (
    AlgebraicBinding, FinalStateBinding, IndexBudgetBinding, ShortlistBinding,
    algebraic_plan_bindings, verify_execution_plan,
)
from .emit import emit
from .kernels.shortlist_w8a8 import pack_shortlist_ids_strict, validate_shortlist
from .kernels.sparse_indexer_attn import require_index_prefix, validate_index_budget


def verify_plan_digest_parity(dense, default_off, opt_in, *, sliced_plan, exposure):
    """The default tape must stay identical. Check opt-in edits against the proof.

    A storage shrink changes the digest. Dispatch-only bindings can retain it.
    This descriptor check does not replace backend reconstruction for admission.
    """
    verify_execution_plan(default_off)
    require(default_off.plan_digest == dense.plan_digest, "default plan digest changed")
    return algebraic_plan_bindings(dense, sliced_plan, exposure, opt_in)


def _natural(n):
    return type(n) is int and n >= 0


def validate_binding(binding: AlgebraicBinding):
    require(isinstance(binding, AlgebraicBinding) and _natural(binding.capacity)
            and all(type(s) is str and s for s in (binding.operand, binding.slot)),
            "invalid algebraic slot")
    if isinstance(binding, FinalStateBinding):
        require(binding.rule_id == Rule.FINAL_STATE.value and binding.chain_only is True
                and binding.capacity > 0 and _natural(binding.dropped_intermediate_bytes),
                "final state requires a chain-only binding")
    elif isinstance(binding, IndexBudgetBinding):
        validate_index_budget(binding)
    else:
        validate_shortlist(binding)


def pack_bound_shortlist(binding: ShortlistBinding, static, fifo):
    """Check the static/FIFO partition before it is lost in the packed array."""
    validate_shortlist(binding)
    require(static.shape == (binding.static_n,) and fifo.shape == (binding.ring_n,),
            "shortlist partition mismatch")
    return pack_shortlist_ids_strict(static, fifo, binding.vocab, binding.bucket_n)


def emit_algebraic(binding: AlgebraicBinding, **options):
    """Bind checked metadata. Supply already packed IDs to the head.

    A chain certificate shrinks the journal only. The caller must separately
    opt into final_state_only=True if no consumer needs the sequence output.
    Supply prefix for active index bindings and return_bucket=True for a
    padded shortlist result. The binding still fixes its logical count.
    """
    validate_binding(binding)
    if isinstance(binding, FinalStateBinding):
        return emit("chunked_gated_deltanet", **options)
    if isinstance(binding, IndexBudgetBinding):
        require_index_prefix(binding, options.get("prefix"))
        return emit("sparse_indexer_attn", index_budget=binding, budget=binding.budget, **options)
    return emit("shortlist_w8a8", shortlist=binding, count=binding.count, **options)
