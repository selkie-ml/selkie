"""Logical model verification and independent proofs for causal work windows.

The source-graph checks also serve as prerequisites of the deployment and
autodiff descriptors. They live one step below this module to avoid cycles.
"""
import math
from collections import defaultdict
from dataclasses import replace
from functools import reduce, wraps
from hashlib import sha256
from itertools import accumulate
from math import prod
from operator import or_

from .contracts import CanonicalTarget, DraftKLNeutral, OrderPolicy, VerificationError, require
from .ir import Allocation, DTYPE_BYTES, ModelSpec, WipeSpan
from .numeric import IEEE_F32, project_env
from .ops import OpKind as K
from .algebraic_proof import EliminationPolicy, verify_certificate_integrity
from .scan_accounting import (
    ScanAccountingReport, account_exposure_scans, build_complete_weight_shapes,
    contiguous_runs, validate_weight_shape_map,
)
from .contracts import StaticIsolationPolicy, StaticIsolationProof
from .verifier_core import (
    _INPUTS, _coverage, _check_pure_descriptor, _verification_scope,
    _slots, _weights, build_episode_storage_plan,
    derive_commit_bindings, nonoverlapping_strides, numeric_storage, verify_static_isolation,
    verify_episode_storage_plan, verify_execution_plan_static_isolation,
    verify_feature_axes, verify_model_spec, verify_numeric_env, verify_row_shapes,
    verify_rsqrt_domain, verify_speculative_pair,
)
from .algebra.fidelity import (
    DEFAULT_APPROX_BUDGET_MBPB, CausalSliceWitness, Fidelity, FidelityTier, admits_observer_fidelity,
    chain_error_bound, chain_underflow_bound, dot_error_bound, hadamard128_error_bound,
)
from .autodiff import (
    LossSpec, TrainingOp, _forward_tape, _matmul_flops, build_training_graph, verify_muon_pe6_schedule,
    verify_protected_remat_plan, verify_vtiled_linear_ce_spec,
)
from .dsl import (
    CODEC_REGISTRY, AlgebraicCostDelta, AlgebraicExposureCertificate, AlgebraicExposurePolicy,
    AlgebraicRewriteWitness, AlgebraicRuleId as Rule, ArithmeticSite, CausalOpRecipe,
    CausalSlicePlan, CodecProvenanceReceipt, DemandCertificate, DeploymentOverlay,
    ExecutionCodecLowering, ExecutionMode,
    GeneratorBank, HistoryView, ObservableContract, PiecePack, ProjectionRectangle, ProvenanceTag,
    STAGE2_ALGEBRAIC_RULES, STAGE3_DEFERRED_ALGEBRAIC_RULES, SharedPrefixAttnTile,
    SiliconCostGateReceipt, SiliconCostProfile, VisitBinding, WorkWindow,
    algebraic_certificate_digest, causal_recipe_id, codec_weight_nbytes, weight_spec_nbytes,
)


_UNQUANTIZED_ORIGIN_DTYPES = frozenset((
    "bf16", "bfloat16", "fp16", "float16", "f32", "float32", "f64", "float64",
))


def verify_codec_provenance_receipts(
    receipts: tuple[CodecProvenanceReceipt, ...], *, write_slots=(), wipe_slots=(),
    expected: tuple[CodecProvenanceReceipt, ...] | None = None, alias_sets=(),
) -> frozenset[int]:
    """Recheck deserialized lineage and return the slots protected from all writes."""
    def indexed(records):
        require(type(records) is tuple, "expected a tuple of codec receipts")
        result = {}
        for record in records:
            require(type(record) is CodecProvenanceReceipt, "invalid codec receipt")
            _check_pure_descriptor(record)
            replace(record)
            require(record.slot_id not in result, "duplicate codec receipt slot")
            result[record.slot_id] = record
        return result

    actual = indexed(receipts)
    if expected is not None:
        require(actual == indexed(expected), "codec provenance or coordinate frame mismatch")
    # All aliases of an allocation inherit its lineage and write protection.
    require(type(alias_sets) is tuple, "invalid codec alias sets")
    links = defaultdict(set)
    for group in alias_sets:
        require(type(group) is tuple and len(group) >= 2
                and all(type(i) is int and i >= 0 for i in group)
                and len(set(group)) == len(group), "invalid codec alias set")
        for other in group[1:]:
            links[group[0]].add(other)
            links[other].add(group[0])
    protected = set()
    seen = set()
    for owner, receipt in actual.items():
        pending = [owner]
        while pending:
            slot = pending.pop()
            if slot in seen:
                continue
            seen.add(slot)
            if slot != owner and slot in actual:
                require(actual[slot] == replace(receipt, slot_id=slot), "conflicting codec alias receipts")
            if receipt.shared_prefix_ro:
                protected.add(slot)
            pending.extend(links.get(slot, ()))
    for action, slots in (("write", write_slots), ("wipe", wipe_slots)):
        require(type(slots) in (tuple, list, set, frozenset), f"invalid {action} slots")
        for slot in slots:
            require(type(slot) is int and slot >= 0, f"invalid {action} slot")
            require(slot not in protected, f"shared_prefix_ro {action} forbidden")
    return frozenset(protected)


def _codec_budget(policy_ceiling_mbpb, max_lossy_kl_mbpb):
    require(type(policy_ceiling_mbpb) in (int, float) and math.isfinite(policy_ceiling_mbpb)
            and policy_ceiling_mbpb > 0, "invalid policy_ceiling_mbpb")
    if max_lossy_kl_mbpb is None:
        return policy_ceiling_mbpb
    require(type(max_lossy_kl_mbpb) in (int, float) and math.isfinite(max_lossy_kl_mbpb)
            and 0 < max_lossy_kl_mbpb <= policy_ceiling_mbpb, "invalid max_lossy_kl_mbpb")
    return max_lossy_kl_mbpb


def _verify_codec_lowering(lowering: ExecutionCodecLowering, precision, max_lossy_kl_mbpb=None,
                           model=None, *, policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB):
    limit = _codec_budget(policy_ceiling_mbpb, max_lossy_kl_mbpb)
    pack: PiecePack = lowering.piece_pack
    prov: ProvenanceTag = lowering.provenance
    # A repack label cannot prove a conversion between different exponent
    # biases and different encodings of signed zero and NaN.
    lineage = (prov.origin_dtype, prov.prior_codec, *prov.repack_chain, *pack.piece_names,
               *(receipt.codec_name for receipt in lowering.expected_codec_receipts))
    require(not {"e4m3fn", "e4m3fnuz"} <= {numeric_storage(name) for name in lineage},
            "cross-format FP8 lowering requires a checked transcode")
    if prov.prior_codec == "none":
        require(prov.origin_dtype.lower() in _UNQUANTIZED_ORIGIN_DTYPES,
                "unquantized provenance requires a floating-point origin_dtype")
    if pack.is_lossless_repack:
        require(pack.max_kl_mbpb == 0, "lossless repack requires zero KL")
    else:
        require(lowering.exactness_tier is FidelityTier.BOUNDED_METRIC,
                "lossy repack requires bounded metric fidelity")
        require(pack.max_kl_mbpb < policy_ceiling_mbpb and pack.max_kl_mbpb <= limit,
                "lossy repack exceeds KL budget")
        if prov.prior_codec != "none":
            require(prov.allow_lossy_repack is True and bool(prov.calibration_digest.strip())
                    and pack.max_kl_mbpb > 0,
                    "lossy recoding requires opt-in, calibration digest and positive KL budget")
    if model is not None:
        if isinstance(model.contract, CanonicalTarget):
            require(pack.max_kl_mbpb <= model.contract.max_kl_mbpb, "target KL budget exceeded")
        if not pack.is_lossless_repack:
            require(precision.mode != "exact_0ulp" and (precision.max_kl_mbpb > 0 or precision.max_delta_mbpb > 0),
                    "precision change requires explicit quality budgets")
            require(not isinstance(model.contract, DraftKLNeutral), "draft proposal law must be preserved")
    if precision.mode == "exact_0ulp" and not precision.inherit_model_codecs:
        require(pack.is_lossless_repack and lowering.exactness_tier is FidelityTier.EXACT_0ULP,
                "exact precision requires lossless Exact0ULP lowering")
    if precision.mode == "opt_in_quality_gated":
        if pack.max_kl_mbpb > 0:
            require(precision.max_kl_mbpb > 0 and pack.max_kl_mbpb <= precision.max_kl_mbpb,
                    "repack exceeds precision KL budget")
        elif not pack.is_lossless_repack:
            require(precision.max_delta_mbpb > 0,
                    "lossy repack requires an explicit precision quality budget")


def _verify_visit_bindings(bindings: tuple[VisitBinding, ...], lowering_by_id, max_visits, model):
    for binding in bindings:
        lowering = lowering_by_id.get(binding.lowering_id)
        require(lowering is not None, "unknown visit lowering_id")
        require(binding.target_family == lowering.target_family, "visit target_family mismatch")
        stop = binding.visit_span[1]
        require(max_visits is None or stop <= max_visits, "visit span exceeds max_visits")
        require(model is None or stop <= len(model.visits), "visit span exceeds model visits")
    # Three prefix classes per family. Only the furthest prior end can overlap.
    ends = defaultdict(dict)
    for binding in sorted(bindings, key=lambda b: b.visit_span):
        start, stop = binding.visit_span
        family = ends[binding.target_family]
        prefix = binding.prefix_class
        limit = (max(family.values(), default=0) if prefix == "any"
                 else max(family.get("any", 0), family.get(prefix, 0)))
        require(start >= limit, "conflicting visit bindings")
        family[prefix] = stop


def _verify_prefix_tiles(overlay: DeploymentOverlay, allow_mixed_private, model):
    tiles: tuple[SharedPrefixAttnTile, ...] = overlay.shared_prefix_attn_tiles
    if not tiles:
        return
    positive_prefix = (overlay.observable_contract is not None
                       and overlay.observable_contract.prefix > 0
                       and overlay.observable_contract.prefix_ro is True)
    needs_guard = (allow_mixed_private or overlay.batch is None
                   or overlay.batch.prefix_mode != "shared_prefix_ro"
                   or not positive_prefix)
    if model is not None:
        attention_ids = {op.op_id for op in model.ops
                         if op.op in (K.GQAAttention, K.SparseIndexerAttention)}
    for tile in tiles:
        if needs_guard or not tile.shared_only:
            require(tile.require_positive_prefix_span is True, "missing positive prefix span guard")
        if tile.suffix_mode == "stream_grouped_cascade":
            require(not tile.shared_only, "stream_grouped_cascade requires shared_only=False")
            require(tile.require_positive_prefix_span is True, "missing positive prefix span guard")
            if overlay.batch is not None:
                require(overlay.batch.stream_isolation == "stream_isolated_rw",
                        "stream_grouped_cascade requires stream_isolated_rw")
        if model is not None:
            require(tile.op_id in attention_ids, "shared prefix tile requires an attention op")


def verify_codec_provenance_overlay(
    overlay: DeploymentOverlay, *, model: ModelSpec | None = None, max_visits: int | None = None,
    allow_mixed_private: bool = True, max_lossy_kl_mbpb: float | None = None,
    policy_ceiling_mbpb: float = DEFAULT_APPROX_BUDGET_MBPB, write_slots=(), wipe_slots=(),
    expected_codec_receipts: tuple[CodecProvenanceReceipt, ...] | None = None, alias_sets=(),
) -> None:
    """Check codec lineage, per-visit policy selection and shared prefix safety."""
    require(type(overlay) is DeploymentOverlay, "expected a deployment overlay")
    require(type(allow_mixed_private) is bool, "invalid allow_mixed_private")
    _codec_budget(policy_ceiling_mbpb, max_lossy_kl_mbpb)
    require(max_visits is None or (type(max_visits) is int and max_visits > 0), "invalid max_visits")
    require(model is None or type(model) is ModelSpec, "expected a model specification")
    _check_pure_descriptor(overlay)
    # Recheck deserialized records, including nested batch topology and unique IDs.
    replace(overlay)
    verify_codec_provenance_receipts(overlay.codec_receipts, write_slots=write_slots,
                                     wipe_slots=wipe_slots, expected=expected_codec_receipts,
                                     alias_sets=alias_sets)
    if overlay.batch is not None:
        replace(overlay.batch)
    for lowering in overlay.codec_lowerings:
        replace(lowering)
        replace(lowering.piece_pack)
        replace(lowering.provenance)
    for binding in overlay.visit_bindings:
        replace(binding)
    for tile in overlay.shared_prefix_attn_tiles:
        replace(tile)

    lowering_by_id = {}
    for lowering in overlay.codec_lowerings:
        lowering_by_id[lowering.lowering_id] = lowering
        _verify_codec_lowering(lowering, overlay.precision, max_lossy_kl_mbpb, model=model,
                               policy_ceiling_mbpb=policy_ceiling_mbpb)
    _verify_visit_bindings(overlay.visit_bindings, lowering_by_id, max_visits, model)
    _verify_prefix_tiles(overlay, allow_mixed_private, model)


def _union(masks):
    return reduce(or_, masks, 0)


def _history_rows(c, mask, width=0, *, page=0):
    """Independent predecessor oracle. Width zero denotes the entire past."""
    if not mask:
        return 0
    result = 0
    if c.parents:
        # Equal absolute positions on siblings do not imply visibility.
        for node in range(c.n):
            if mask & (1 << node):
                path = []
                while node >= 0:
                    path.append(node)
                    node = c.parents[node]
                pos = c.prefix + len(path) - 1
                for lag, ancestor in enumerate(path):
                    if page:
                        if (pos - lag) // page < pos // page - 1:
                            break
                    elif width and lag >= width:
                        break
                    result |= 1 << ancestor
        return result
    if not page and not width:
        return (1 << mask.bit_length()) - 1
    # Expand each maximal run from the high end of the bounded row word.
    while mask:
        end = 1 << mask.bit_length()
        low = (end - 1 - mask).bit_length()
        first = ((low + c.prefix) // page - 1) * page - c.prefix if page else low - width + 1
        result |= end - (1 << max(0, first))
        mask &= (1 << low) - 1
    return result


# Inputs to these operations retain the whole feature vector. In particular
# there is no mechanism to slice through a norm, rotation, lane mix or dot.
_WHOLE_ROW = frozenset((
    K.RMSNorm, K.Linear, K.PositionalEncode, K.CrossBlockMix, K.GatedLowRankMix,
    K.TopKRouter, K.GroupedMoE, K.ElementwiseAct, K.RowReduce, K.ShortlistGather,
    K.StochasticSelect, K.HyperConnection,
))
_OPAQUE = frozenset((K.CustomOp, K.DeferredCarrier, K.JoinReduce, K.RegionEpoch))


def _operand_masks(op, outputs, c, pending, lags, coupled, *, rows=None):
    """Reconstruct every input footprint from actual writes, in original operand order."""
    kind, attrs = op.op, dict(op.attrs)
    if rows is None:
        rows = _union(outputs)
    needs = [rows] * len(op.inputs)
    if kind in _OPAQUE or attrs.get("lpt") or attrs.get("fused_conv") or op.op_id in coupled:
        require(not rows or all(v == c.all for v in outputs), "incomplete row coupling group")
    if kind is K.RegionEpoch and not attrs["disjoint_effects"]:
        require(rows == c.all, "missing ordered epoch")
    if kind is K.EmbeddingLookup:
        if len(op.weights) > 1:
            needs[0] = _history_rows(c, rows)
    elif kind is K.CausalConv:
        lag = (attrs["taps"] - 1) * attrs.get("dilation", 1)
        if attrs["dynamic_taps"]:
            lag = lags.get(op.op_id, -1)
        needs[0] = _history_rows(c, rows, lag + 1)
    elif kind is K.KVQuantCommit:
        needs[:2] = outputs
    elif kind is K.GQAAttention:
        needs[1] = needs[2] = _history_rows(c, rows, attrs["window"])
    elif kind in (K.RecurrentCell, K.GatedDeltaNet):
        history = _history_rows(c, rows)
        require(all(m == history for m in outputs), "incomplete recurrent prefix")
    elif kind is K.SparseIndexerAttention:
        query, key, value, block, raw = outputs
        history = _history_rows(c, query)
        needs[0] = needs[3] = query
        needs[1] = history | key
        needs[2] = history | value
        needs[4] = history | raw | _history_rows(c, block, attrs["block_size"])
    elif kind is K.TreeVerifyCommit:
        needs = [rows] + [rows | _union(pending)] * 4 + pending
    elif kind is TrainingOp.FusedLinearCrossEntropy:
        if rows:
            needs[1:] = [c.all] * (len(needs) - 1)
        else:
            for i in range(2, len(needs)):
                if op.inputs[i] != "byte_features":
                    needs[i] = needs[1] = c.all
    elif kind not in _WHOLE_ROW and kind not in _OPAQUE:
        raise VerificationError("unrecognized causal dependency")
    return tuple(needs)


def _check_projection(op, outputs, panels, c, split_mode, weight, coupled_vocab):
    """Check a disjoint cover per segment without constructing a candidate tiling."""
    attrs = dict(op.attrs)
    stops = tuple(accumulate(attrs["segments"], initial=0))
    offsets = {x: i for i, x in enumerate(stops)}
    extent = stops[-1]
    alignment = max(c.channel_align, CODEC_REGISTRY[attrs["codec"]].row_align)
    indivisible = (len(outputs) == 1 or c.unproved_panels or len(weight.shape) != 2
                   or weight.repack_role == "lm_head" or extent == coupled_vocab)
    seen = [0] * (len(stops) - 1)
    for panel in panels:
        start, end = panel.col_off, panel.col_off + panel.col_w
        require(start in offsets and end in offsets and start < end
                and start % alignment == 0 and (end == extent or end % alignment == 0),
                "misaligned projection panel")
        require(not indivisible or (start == 0 and end == extent), "indivisible projection")
        require(0 < panel.mask <= c.all, "invalid projection rows")
        for index in range(offsets[start], offsets[end]):
            require(not seen[index] & panel.mask, "overlapping projection writes")
            require(split_mode != "channel_first" or not seen[index], "repeated channel scan")
            seen[index] |= panel.mask
    require(all(mask == outputs[i if len(outputs) > 1 else 0] for i, mask in enumerate(seen)),
            "missing projection coverage")


_PUBLISH = frozenset((ExecutionMode.PREFILL_FOR_DECODE, ExecutionMode.DECODE_STEP,
                      ExecutionMode.SPECULATIVE_VERIFY_TREE, ExecutionMode.PREFILL_CHUNK))


def verify_observations(spec: ModelSpec, contract: ObservableContract, *, _forward_only=False, registry=None):
    """Validate the declared tree and row domain, never a claim of path exclusion.

    Runtime bindings must enforce the same parents, active rows and label
    mask. A tip hint cannot establish that another candidate is unreachable.
    """
    c = contract
    bindings = derive_commit_bindings(spec, registry=registry)
    require(type(c) is ObservableContract and type(c.mode) is ExecutionMode, "invalid observation contract")
    _check_pure_descriptor(c)
    # Re-run construction checks even for records supplied by a deserializer.
    replace(c)
    require(c.prefix + c.n <= spec.max_len and c.streams <= 32, "observation capacity")
    require(not c.compact or c.prefix_ro, "mutable shared prefix")
    require(not c.prefix_ro or c.prefix > 0, "missing immutable prefix")
    require(not c.prefix or c.mode in _PUBLISH, "unbound initial history")
    if c.mode is ExecutionMode.DECODE_STEP:
        require(c.n == 1, "invalid decode width")
    if c.mode is ExecutionMode.SPECULATIVE_VERIFY_TREE:
        require(c.streams * c.n <= 128, "speculative observation rows exceed 128")
        require(c.n <= spec.max_verify_m and len(c.parents) == c.n and c.parents[0] == -1
                and all(0 <= p < i for i, p in enumerate(c.parents) if i), "invalid ancestors")
        require(c.possible_tips is None or c.possible_tips & 1, "missing root path")
    else:
        require(not c.parents and c.possible_tips is None, "unexpected tree")
    require(not any(s.alias_group for s in spec.state_slots), "unproved state alias")
    ops = spec.ops
    require(all(op.op in (K.TreeVerifyCommit, K.RecurrentCell) or not op.state_writes
                for op in ops), "unclassified effect")
    training = None
    if c.mode in (ExecutionMode.TRAIN_FWD_BWD, ExecutionMode.EVAL_LOSS_ONLY):
        if c.trainable is not None:
            require(len(set(c.trainable)) == len(c.trainable), "duplicate gradient root")
        if _forward_only:
            ops, loss = _forward_tape(spec, c.streams, c.n, LossSpec())
            training = ops
        else:
            training = build_training_graph(spec, batch_size=c.streams, seq_len=c.n, registry=registry)
            ops, loss = training.forward_ops, training.loss
            if c.trainable is not None:
                require(set(c.trainable) <= {w.name for w in training.canonical_weights},
                        "unknown gradient root")
        if c.mode is ExecutionMode.EVAL_LOSS_ONLY:
            require(not c.trainable, "expected evaluation-only loss")
    else:
        require(c.streams <= spec.max_batch, "invalid stream count")
        require(c.labels is None and c.trainable is None, "unexpected training observation")
        selectors = [dict(op.attrs)["mode"] for op in ops if op.op is K.StochasticSelect]
        require(all(mode in ("greedy", "best_first") for mode in selectors), "unproved RNG sequence")
        require(len(selectors) == 1 or not selectors and not c.last and c.values,
                "ambiguous score observation")
        if c.mode in _PUBLISH:
            require(ops and ops[-1].op is K.TreeVerifyCommit, "missing commit")
    tensors = {out.name for op in ops for out in op.outputs}
    require(all(name in tensors for name, _ in c.roots), "unknown observation")
    by_id = {op.op_id: op for op in ops}
    require(set(c.coupled) <= by_id.keys(), "unknown row coupling")
    require(len(dict(c.max_lags)) == len(c.max_lags), "duplicate lag proof")
    for name, lag in c.max_lags:
        op = by_id.get(name)
        require(op and op.op is K.CausalConv, "unknown convolution")
        attrs = dict(op.attrs)
        require(attrs["dynamic_taps"] and lag >= (attrs["taps"] - 1) * attrs.get("dilation", 1),
                "insufficient lag bound")
    return bindings, training


def _check_backward(c, tape, cert, written):
    """Trace cotangent writers from the requested canonical parameters once."""
    require(cert.zero_loss is bool(tape and not c.active and not tape.loss.aux_losses),
            "missing or spurious zero loss")
    if tape is None:
        require(not (cert.saved or cert.live_vjp or cert.grad_weights or cert.forward_edges
                     or cert.training_fingerprint or cert.zero_grad_weights),
                "unexpected backward tape")
        return
    forward = tuple((op.op_id, op.inputs, tuple(t.name for t in op.outputs)) for op in tape.forward_ops)
    require(cert.forward_edges == forward and
            cert.training_fingerprint == sha256(repr(tape).encode()).hexdigest(), "forward tape mismatch")
    params = tuple(w.name for w in tape.canonical_weights)
    requested = set(params if c.trainable is None else c.trainable)
    if c.mode is ExecutionMode.EVAL_LOSS_ONLY:
        requested.clear()
    require(cert.grad_weights == tuple(x for x in params if x in requested), "gradient root order")
    head = tape.forward_ops[-1]
    writers, pending = defaultdict(list), []
    # Walk producer to consumer from the independently live loss terms.
    # An ignored vocabulary dot can never seed a weight or input gradient.
    available = {"d.loss"} if c.active or tape.loss.aux_losses else set()
    nonzero = set()
    for op in tape.backward_ops:
        if available.isdisjoint(op.grad_inputs):
            continue
        for name in op.grad_outputs:
            if op.fwd_op_id == head.op_id and not c.active and name[2:] in (head.inputs[0], "byte_features"):
                continue
            writers[name].append(op)
            available.add(name)
        if op.fwd_op_id == head.op_id and not c.active:
            continue
        targets = requested.intersection(t.canonical_weight for t in op.grad_weights)
        if targets:
            nonzero.update(targets)
            pending.append(op)
    zero_roots = requested - nonzero
    require(cert.zero_grad_weights == tuple(x for x in params if x in zero_roots),
            "missing or spurious zero gradient")
    seen, gradients = set(), set()
    while pending:
        op = pending.pop()
        if op.fwd_op_id in seen:
            continue
        seen.add(op.fwd_op_id)
        for name in op.grad_inputs:
            if name not in gradients:
                gradients.add(name)
                pending.extend(writers[name])
    require(not nonzero or "d.loss" in gradients, "disconnected gradient")
    live = [b for b in tape.backward_ops if b.fwd_op_id in seen]
    require(cert.live_vjp == tuple(b.fwd_op_id for b in live), "VJP reachability or order")
    for op in tape.forward_ops[:-1]:
        if op.op_id in seen:
            require(all(t.name == head.inputs[0] or written[t.name] == c.all for t in op.outputs),
                    "incomplete trunk VJP domain")
    saved = defaultdict(int)
    for b in live:
        for x in b.saved:
            if b.fwd_op_id == head.op_id and not c.active and x in (head.inputs[0], "byte_features"):
                continue
            saved[x] |= c.active if b.fwd_op_id == head.op_id and x == head.inputs[0] else c.all
    require(len(cert.saved) == len(saved) and dict(cert.saved) == saved, "missing VJP save")
    require(all(mask & ~written[x] == 0 for x, mask in saved.items()), "uninitialized VJP save")


def _commit_inventory(bindings, slots, c):
    masks, operands = {}, []
    tree = _history_rows(c, c.all) if c.parents else 0
    for binding in bindings:
        s = slots[binding.slot]
        if c.mode not in _PUBLISH:
            mask = 0
        elif c.parents:
            mask = tree
        elif s.kind in ("conv_hist", "ring_fifo", "index_raw"):
            mask = c.all ^ ((1 << max(c.n - s.shape[1], 0)) - 1)
        elif s.commit_rule in ("overwrite", "advance_length"):
            mask = 1 << (c.n - 1)
        else:
            mask = c.all
        masks[s.name] = mask
        operands.extend([mask] * len(binding.values))
    return masks, operands


def _check_roots(c, ops, tape, cert, rows):
    loss = ops[-1].outputs[0].name if tape else None
    checks = c.safety
    if c.finite_scope == "all":
        checks += tuple((t.name, 1 if t.name == loss else c.all) for op in ops
                        for t in op.outputs if t.dtype.startswith(("bf", "f")))
    require(cert.checks == checks, "missing or reordered finite check")
    for name, mask in (*checks, *c.values, *c.diagnostics, *c.aliases):
        if name != loss:
            require(not mask & ~rows[name], "missing observation")
    if tape:
        require(rows[loss] == c.active, "incorrect loss domain")
    else:
        verify = c.mode in (ExecutionMode.DECODE_STEP, ExecutionMode.SPECULATIVE_VERIFY_TREE)
        if verify:
            require(rows[ops[-1].outputs[0].name] == c.all, "missing verification output")
        if verify or c.mode is not ExecutionMode.PREFILL_CHUNK or c.final:
            mask = c.all if verify else c.all ^ ((1 << (c.n - c.last)) - 1)
            for op in ops:
                if op.op is K.StochasticSelect:
                    require(all(not mask & ~rows[x] for x in op.inputs), "missing score root")
    if c.full:
        require(all(rows[t.name] == c.all for op in ops if op.op is not TrainingOp.FusedLinearCrossEntropy
                    for t in op.outputs), "incomplete dense reference")


def _inventory(pairs, description):
    require(type(pairs) is tuple and all(type(p) is tuple and len(p) == 2 for p in pairs),
            "malformed " + description)
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate " + description)
    return result


def _check_allocations(spec, plan, ops, rows, slots, state, training):
    """Recompute physical extents independently, including per-stream alignment."""
    c = plan.contract
    sizes, temporary, history = {}, {}, {}
    capacities = _inventory(plan.allocations, "allocation")
    require(all(type(size) is int and size > 0 for size in capacities.values()), "allocation size")

    def allocate(name, stride, count, scratch):
        size = ((stride + 63) // 64) * 64 * count
        sizes[name] = size
        if scratch:
            temporary[name] = size

    axes = (c.streams, c.n) if training else (spec.max_batch, spec.max_verify_m)
    for op in ops:
        for t in op.outputs:
            mask = rows[t.name]
            if not mask and op.op is not TrainingOp.FusedLinearCrossEntropy:
                continue
            name = "ssa:" + t.name
            unit = DTYPE_BYTES[t.dtype]
            # A table, a scalar and the external single-vector API have
            # no variable sequence axis. In particular [1,D] writes D cells.
            count, shape, strides = 1, t.shape, t.strides
            if not shape:
                require(training, "unexpected scalar")
            elif training and t.name == "byte_features":
                require(op.op is K.EmbeddingLookup and shape == (spec.vocab, 128), "invalid feature table")
            elif op.op is K.Linear and len(shape) == 2:
                require(axes == (1, 1) and c.n == 1 and mask == 1, "invalid matrix row domain")
            else:
                require(shape[:2] == axes, "unverified tensor row axes")
                count = c.streams
                shape = (mask.bit_length(), *shape[2:])
                strides = strides[1:]
            # Positive, nonaliasing strides make the last retained coordinate
            # an upper bound for every write, including fragmented masks.
            if not nonoverlapping_strides(shape, strides):
                raise VerificationError("overlapping specialized rows")
            end = unit
            for axis, step in enumerate(strides):
                end += unit * step * (shape[axis] - 1)
            pitch = max(end, unit * t.strides[0]) if count > 1 else end
            last_write = (count - 1) * ((pitch + 63) & ~63) + end
            if last_write > capacities.get(name, 0):
                raise VerificationError("retained write exceeds allocation")
            allocate(name, pitch, count, True)
    for key in state:
        slot = slots[key]
        count = slot.shape[0]
        stride = prod(slot.shape[1:]) * DTYPE_BYTES[slot.dtype]
        if c.prefix_ro and slot.kind in ("kv_linear", "kv_ring"):
            length = slot.shape[2]
            private = min(length, spec.max_len - c.prefix) if c.compact else length
            history[key] = HistoryView(key, c.prefix, spec.max_len, min(c.prefix, length), private, count)
            stride = 2 * private * prod(slot.shape[3:]) * DTYPE_BYTES[slot.dtype]
        allocate("state:" + key, stride, count, slot.lifetime == "round_temp")
    actual = {v.slot: v for v in plan.history}
    require(len(actual) == len(plan.history) and actual == history, "unsafe prefix or private stride")
    require(capacities == sizes, "allocation size or ownership")
    for spans, required, reason in ((plan.round_wipe, temporary, "round wipe"),
                                    (plan.episode_wipe, sizes, "episode wipe"),
                                    (plan.zero_verify, sizes, "zero verification")):
        require(len(spans) == len(required)
                and all(type(s) is WipeSpan and type(s.start) is int and type(s.stop) is int
                        and s.start == 0 and required.get(s.allocation) == s.stop for s in spans)
                and len({s.allocation for s in spans}) == len(required), "incomplete " + reason)


_ARITHMETIC_ORDERS = (OrderPolicy.EXACT, OrderPolicy.ORDERED)


def _check_arithmetic(plan, ops, reads, effects, weights):
    """Verify the interpreted recipe after checking all transfer and wipe inventories."""
    retained = [op for op in ops if effects[op.op_id]]
    require(len(plan.recipes) == len(retained), "missing arithmetic recipe")
    for op, recipe in zip(retained, plan.recipes, strict=True):
        require(type(recipe) is CausalOpRecipe and (recipe.source is op or recipe.source == op)
                and op.order in _ARITHMETIC_ORDERS,
                "changed arithmetic or reduction policy")
        require(recipe.read_masks == reads[op.op_id]
                and all(type(m) is int for m in recipe.read_masks), "unpredicated operand")
        order = recipe.expert_order
        k = dict(op.attrs)["K"] if op.op is K.GroupedMoE else 0
        require(len(order) == k and (not k or all(type(r) is int and i == r for i, r in enumerate(order))),
                "noncanonical expert reduction order")
        if op.op is K.Linear:
            require(recipe.quant_input == op.inputs[0] and recipe.read_masks == (effects[op.op_id],),
                    "unshared quantized input")
            segments = dict(op.attrs)["segments"]
            width = sum(segments)
            backing = (width,) if weights[op.weights[0]].shape[0] == width else segments
            require(recipe.matrix_widths == backing and all(type(w) is int for w in recipe.matrix_widths),
                    "incorrect projection backing matrices")
        else:
            require(recipe.quant_input == "" and not recipe.matrix_widths, "unexpected quantization")


def _check_causal_plan(spec, plan, c, cert, registry):
    bindings, tape = verify_observations(spec, c, registry=registry)
    require(type(plan) is CausalSlicePlan and type(cert) is DemandCertificate, "wrong proof descriptors")
    _check_pure_descriptor((plan, cert))
    require(plan.contract == c and plan.certificate == cert, "unbound observations or certificate")
    require(plan.split_mode in ("channel_first", "row_first"), "unknown projection schedule")
    require(plan.training_graph == tape, "unbound training graph")
    ops = tape.forward_ops if tape else spec.ops
    rows = _inventory(cert.rows, "write")
    reads = _inventory(cert.reads, "read")
    effects = _inventory(cert.effects, "effect")
    require(rows.keys() == {t.name for op in ops for t in op.outputs}
            and reads.keys() == effects.keys() == {op.op_id for op in ops}, "certificate inventory")
    all_rows = c.all
    require(all(type(mask) is int and 0 <= mask <= all_rows for mask in rows.values()), "invalid write domain")
    require(all(type(mask) is int for group in (cert.effects, cert.commits, cert.hidden, cert.saved,
                                                cert.checks, plan.transfers) for _, mask in group)
            and all(type(mask) is int for group in reads.values() for mask in group),
            "invalid row mask")
    _check_roots(c, ops, tape, cert, rows)
    _check_backward(c, tape, cert, rows)
    slots = {s.name: s for s in spec.state_slots}
    commits, pending = _commit_inventory(bindings, slots, c)
    require(_inventory(cert.commits, "commit") == commits, "missing commit or tree ancestor")
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    panels = defaultdict(list)
    for rect in plan.rectangles:
        require(type(rect) is ProjectionRectangle, "invalid projection")
        panels[rect.op_id].append(rect)
    transfers, barriers, hidden = {}, [], {}
    states, weight_reads, windows = [], [], []
    allocated = set(slots) if c.mode in _PUBLISH else set()
    lags, coupled = dict(c.max_lags), set(c.coupled)
    grouped_routes = set()
    coupled_vocab = spec.vocab if any(op.op is K.TreeVerifyCommit and dict(op.attrs)["coupled"]
                                       for op in (spec.ops if tape else ops)) else None

    for op in ops:
        key = op.op_id
        if op.op is K.TopKRouter and (dict(op.attrs).get("lpt") or key in coupled):
            grouped_routes.update(t.name for t in op.outputs)
        if op.op is K.GroupedMoE and not grouped_routes.isdisjoint(op.inputs):
            coupled.add(key)
        outputs = [rows[t.name] for t in op.outputs]
        effect = write_rows = _union(outputs)
        if op.op is K.TreeVerifyCommit:
            effect |= _union(commits.values())
        if op.op is TrainingOp.FusedLinearCrossEntropy and not c.active and tape.loss.aux_losses:
            effect = c.all
        if effects[key] != effect:
            raise VerificationError(f"incorrect effect at {key}")
        expected = _operand_masks(op, outputs, c, pending, lags, coupled, rows=write_rows)
        if len(expected) != len(op.inputs) or reads[key] != expected:
            raise VerificationError(f"input footprint at {key}")
        if not effect:
            require(not any(expected), "missing live launch")
            continue
        lo = (effect & -effect).bit_length() - 1
        windows.append(WorkWindow(key, lo, effect.bit_length(), effect, c.prefix, parents=c.parents))
        if op.op is K.Linear:
            _check_projection(op, outputs, panels.pop(key, ()), c, plan.split_mode,
                              weights[op.weights[0]], coupled_vocab)
        for i, mask in enumerate(expected):
            if mask:
                edge = (key, i)
                transfers[edge] = mask
                name = op.inputs[i]
                if name in rows:
                    if mask & ~rows[name]:
                        raise VerificationError(f"uninitialized read of {name}")
                    barriers.append(edge)
        if not tape and (c.prefix or c.parents or op.op is K.RecurrentCell):
            states.extend((key, name) for name in op.state_reads)
            allocated.update(op.state_reads + op.state_writes)
        if op.weights and (op.op is not TrainingOp.FusedLinearCrossEntropy or c.active):
            weight_reads.extend((key, name) for name in op.weights)
    require(not panels, "unexpected projection")
    require(tuple(windows) == plan.windows, "incorrect launch domain, position or order")
    require(_inventory(plan.transfers, "transfer") == transfers, "transfer inventory")
    require(_inventory(cert.hidden, "hidden read") == hidden, "missing page input")
    require(len(plan.barriers) == len(barriers) and set(plan.barriers) == set(barriers), "missing barrier")
    require(len(plan.state_reads) == len(states) and set(plan.state_reads) == set(states), "state inventory")
    require(tuple(weight_reads) == plan.weight_transfers, "weight transfer inventory")
    _check_allocations(spec, plan, ops, rows, slots, allocated, tape)
    _check_arithmetic(plan, ops, reads, effects, weights)
    # Issue the witness only after validating every guarded operand, ordered
    # reduction, projection source, output allocation and full teardown span.
    return CausalSliceWitness(
        fidelity=Fidelity.exact(), canonical_reduction_order=True, whole_inputs=True,
        shared_quant_input=True, predicated_zero_oob=True, full_wipe=True,
        verified_recipe_id=causal_recipe_id(plan.recipes, plan.windows, plan.rectangles),
    )


def certify_causal_slice(spec: ModelSpec, plan: CausalSlicePlan, *, registry=None) -> CausalSlicePlan:
    """Attach a logical witness to a freshly constructed, untrusted schedule."""
    require(plan.witness == CausalSliceWitness(), "expected an uncertified causal slice")
    proof = _check_causal_plan(spec, plan, plan.contract, plan.certificate, registry)
    return replace(plan, witness=proof)


def verify_causal_slice_soundness(original_spec: ModelSpec, sliced_plan: CausalSlicePlan,
                                  contract: ObservableContract, cert: DemandCertificate, *, registry=None) -> None:
    """Check the source, observations, local dependency proofs and physical inventories."""
    try:
        expected = _check_causal_plan(original_spec, sliced_plan, contract, cert, registry)
        actual = sliced_plan.witness
        require(type(actual) is CausalSliceWitness
                and replace(actual, verified_recipe_id=expected.verified_recipe_id) == expected,
                "unsafe arithmetic or unproved local scan")
        require(actual.verified_recipe_id == expected.verified_recipe_id, "unbound arithmetic recipe")
    except VerificationError:
        raise
    except (AttributeError, KeyError, TypeError, IndexError, ValueError, OverflowError) as exc:
        raise VerificationError(f"invalid causal slice: {exc}") from exc


# Algebraic proofs extend a verified causal slice. The index contains only
# facts from that slice and its source graph, never proposed rewrites.
def _algebraic_checks(fn):
    @wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except VerificationError:
            raise
        except (AttributeError, LookupError, TypeError, ValueError, ArithmeticError) as exc:
            raise VerificationError(f"malformed algebraic proof in {fn.__name__}") from exc
    return checked


def _aligned(n):
    return (n + 63) // 64 * 64


def _admitted(policy, w):
    return (type(policy) is AlgebraicExposurePolicy and
            admits_observer_fidelity(policy.max_fidelity, policy.observe, w.fidelity, w.envelope,
                                     fp32_dot_limit=policy.fp32_dot_limit, finite_vjp=policy.finite_vjp))


def _training_cotangent_support(tape, c, live):
    """Union all live paths and widen coupled, unknown or cross-row Jacobians to all rows."""
    need, result = defaultdict(int, {"d.loss": 1}), {}
    coupled = set(c.coupled)
    hidden_grad = "d." + tape.forward_ops[-1].inputs[0]
    for b in tape.backward_ops:
        if b.fwd_op_id not in live:
            continue
        mask = _union(need[x] for x in b.grad_inputs)
        if b.fwd_op_id in coupled:
            mask = c.all
        result[b.fwd_op_id] = mask
        for g in b.grad_outputs:
            if b.fwd_op_id in coupled:
                incoming = c.all
            elif b.op is TrainingOp.FusedLinearCrossEntropy:
                incoming = c.active if g == hidden_grad else c.all
            elif b.op in (K.Linear, K.RMSNorm, K.ElementwiseAct):
                incoming = mask
            else:
                incoming = c.all
            need[g] |= incoming
    return result


def validate_causal_shape_map(op, shapes, *, context="causal_contractions") -> dict[str, tuple[int, ...]]:
    return validate_weight_shape_map(op, shapes, context=context)


def causal_contractions_checked(op, masks, work, shapes, contract):
    """Per-stream contraction cost, including all siblings at each absolute position."""
    validate_causal_shape_map(op, shapes)
    if not work:
        return 0
    if op.op is K.Linear:
        return 2 * shapes[op.weights[0]][1] * sum(
            m.bit_count() * t.shape[-1] for m, t in zip(masks, op.outputs, strict=True))
    if op.op not in (K.GQAAttention, K.SparseIndexerAttention):
        return _matmul_flops(op, shapes, 1, work.bit_count())
    mask = masks[0] if op.op is K.SparseIndexerAttention else work
    if contract.parents:
        positions = []
        for parent in contract.parents:
            positions.append(contract.prefix if parent < 0 else positions[parent] + 1)
        intervals = ((p, p + 1) for i, p in enumerate(positions) if mask & (1 << i))
    else:
        intervals = ((contract.prefix + lo, contract.prefix + hi) for lo, hi in contiguous_runs(mask))
    return sum(_matmul_flops(op, shapes, 1, hi) - _matmul_flops(op, shapes, 1, lo)
               for lo, hi in intervals)


def verify_rewrite_certificate(cert, *, policy=None) -> None:
    verify_certificate_integrity(cert)
    if policy is None:
        policy = EliminationPolicy()
    require(type(policy) is EliminationPolicy and policy.admits(cert), "rewrite rejected by policy")


def _shortlist_scan_bytes(matrix, static, ring, cohort, unproved_panels):
    """Reconstruct the full panel, fetched union and savings for one cohort."""
    panel = weight_spec_nbytes(matrix)
    if not cohort:
        return panel, 0, 0
    if unproved_panels:
        return panel, panel, 0
    n, k = matrix.shape
    union = codec_weight_nbytes((min(n, static + cohort * ring), k), matrix.codec, matrix.scale_dtype)
    return panel, union, panel - union


@_algebraic_checks
def verify_scan_credit_receipt(spec, sliced_plan, certificate) -> ScanAccountingReport:
    """Replay the local proofs and independently count launches from source row intervals."""
    deltas = verify_algebraic_exposure_soundness(spec, sliced_plan, sliced_plan.contract, certificate)
    report = account_exposure_scans(spec, sliced_plan, certificate)
    rows = dict(sliced_plan.certificate.rows)
    producers = {t.name: op for op in spec.ops for t in op.outputs}
    weights = {w.name: w for pack in spec.weight_packs for w in pack.weights}
    scans = ((w, d) for w, d in deltas if w.rule_id in (Rule.INDEX_BUDGET, Rule.SHORTLIST_DOT))
    for credit, (w, delta) in zip(report.credits, scans, strict=True):
        require(credit.rule_id is w.rule_id and credit.operand == w.operand and credit.flops_saved == delta.flops
                and credit.row_stream_weight_bytes == delta.weight_traffic_bytes,
                "row-stream receipt mismatch")
        runs = len(contiguous_runs(rows[w.operand]))
        producer = producers[w.operand]
        matrix = weights[producer.weights[0]]
        if w.rule_id is Rule.INDEX_BUDGET:
            retained = len(contiguous_runs(w.dimensions[0]))
            panel = codec_weight_nbytes((producer.outputs[0].shape[-1], matrix.shape[-1]),
                                        matrix.codec, matrix.scale_dtype)
            union = panel if retained else 0
            saved = max(0, runs - retained) * panel
        else:
            static, ring, _ = w.dimensions
            cohort = rows[w.operand].bit_count() * sliced_plan.contract.streams
            panel, union, saved = _shortlist_scan_bytes(
                matrix, static, ring, cohort, sliced_plan.contract.unproved_panels)
        require(credit.distinct_runs == runs and credit.panel_bytes == panel
                and credit.cohort_union_bytes == union and credit.channel_first_scan_bytes == saved,
                "channel-first scan mismatch")
    return report


class _AlgebraicIndex:
    """Index definitions, uses and protected observations once per source graph."""

    def __init__(self, spec, plan):
        self.spec, self.plan = spec, plan
        self.c, self.cert, self.tape = plan.contract, plan.certificate, plan.training_graph
        self.ops = self.tape.forward_ops if self.tape else spec.ops
        self.ids = {o.op_id: o for o in self.ops}
        self.defs = {t.name: o for o in self.ops for t in o.outputs}
        self.ts = {t.name: t for o in self.ops for t in o.outputs}
        self.slots = {s.name: s for s in spec.state_slots}
        self.bindings = {j.slot: j for j in spec.commit_bindings}
        self.ws = {w.name: w for p in spec.weight_packs for w in p.weights}
        self.shapes = build_complete_weight_shapes(spec)
        self.rows = dict(self.cert.rows)
        self.effects = dict(self.cert.effects)
        self.reads = dict(self.cert.reads)
        self.alloc = dict(plan.allocations)
        self.protected = {x for x, _ in (*self.c.roots, *self.cert.checks)}
        self.protected.update(x for o in self.ops if o.op == K.StochasticSelect for x in o.inputs)
        self.users, self.readers = defaultdict(list), defaultdict(list)
        for o in self.ops:
            for i, name in enumerate(o.inputs):
                self.users[name].append((o.op_id, i))
            for s in o.state_reads:
                self.readers[s].append(o.op_id)
        self.protected.update(name for (_, name), _ in self.cert.hidden)
        self.protected.update(x for x, _ in self.cert.saved)
        self.coupled = set(self.c.coupled)
        self.vjp = set(self.cert.live_vjp)
        self.support = _training_cotangent_support(self.tape, self.c, self.vjp) if self.tape else {}


def _build_algebraic_index(spec, sliced_plan):
    return _AlgebraicIndex(spec, sliced_plan)


def _count_lag_lanes(mask, prefix, width, tile):
    """Independent O(n) tile occupancy count using fixed-width byte scans."""
    cutoff = max(0, width - prefix)
    lanes = (mask >> cutoff).bit_count() * width
    low = mask & ((1 << cutoff) - 1)
    if not low:
        return lanes
    data = low.to_bytes((low.bit_length() + 7) // 8, "little")
    for idx, byte in enumerate(data):
        if not byte:
            continue
        base = prefix + (idx << 3)
        t0 = base // tile
        if (base + 7) // tile == t0:
            lanes += byte.bit_count() * min(width, tile * (t0 + 1))
        else:
            bval = byte
            while bval:
                lsb = bval & -bval
                lanes += min(width, tile * ((base + lsb.bit_length() - 1) // tile + 1))
                bval ^= lsb
    return lanes


@_algebraic_checks
def verify_algebraic_rewrite_local(spec, sliced_plan, policy, cost_profile, witness, *,
                                   allow_real_exact_bounded_fp: bool = False,
                                   _index=None) -> tuple[AlgebraicCostDelta, SiliconCostGateReceipt]:
    """Recompute eligibility, logical savings and hardware admission from source facts."""
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    require(type(witness) is AlgebraicRewriteWitness and type(witness.rule_id) is Rule
            and type(policy) is AlgebraicExposurePolicy and type(cost_profile) is SiliconCostProfile,
            "unknown proof descriptor")
    replace(policy)
    replace(cost_profile)
    replace(witness)
    require(type(policy.stage) is int and policy.stage in (1, 2), "shadow stage cannot rewrite")
    if witness.rule_id is Rule.MASKED_DW:
        require(allow_real_exact_bounded_fp, "stage 3 rule deferred")
        require(sliced_plan.training_graph is not None, "masked dW requires a training tape")
        expected_fidelity = FidelityTier.REAL_EXACT_BOUNDED_FP
    else:
        require(witness.rule_id not in STAGE3_DEFERRED_ALGEBRAIC_RULES, "stage 3 rule deferred")
        require(policy.stage == 2 or witness.rule_id not in STAGE2_ALGEBRAIC_RULES,
                "stage 2 rule requires opt-in")
        require(sliced_plan.training_graph is None, "training exposure deferred")
        expected_fidelity = FidelityTier.EXACT_0ULP
    require(witness.fidelity is expected_fidelity and _admitted(policy, witness), "observer or envelope")
    ctx = _index if _index is not None else _build_algebraic_index(spec, sliced_plan)
    require(type(ctx) is _AlgebraicIndex and ctx.spec is spec and ctx.plan is sliced_plan,
            "unbound source index")
    delta, io, extra, aligned = _algebraic_delta(ctx, policy, witness)
    receipt = cost_profile.evaluate_gate(witness.rule_id, witness.operand, delta,
                                         io_saved=io, extra_bytes=extra, aligned=aligned)
    require(receipt.admitted is True, "cost gate rejected rewrite")
    if witness.cost_gate is not None:
        require(type(witness.cost_gate) is SiliconCostGateReceipt, "forged cost gate")
        replace(witness.cost_gate)
        replace(witness.cost_gate.delta)
        require(witness.cost_gate.admitted is True and witness.cost_gate == receipt,
                "forged cost gate")
    return delta, receipt


def _algebraic_delta(ctx, pol, w):
    c = ctx.c
    require(not c.full and not c.parents and pol.canonical_kernel and c.streams == ctx.spec.max_batch,
            'unsupported domain')
    require(type(w.before_ops) is tuple and type(w.after_ops) is tuple and type(w.operand) is str, 'IDs')
    require(type(w.capacity) is int and w.capacity >= 0 and type(w.dimensions) is tuple,
            'bad size or witness')
    require(w.before_ops and all(k in ctx.ids and k not in ctx.coupled and ctx.effects[k]
                                 for k in w.before_ops), 'inactive or coupled')
    x, r, b = w.operand, w.rule_id, c.streams
    first, last = ctx.ids[w.before_ops[0]], ctx.ids[w.before_ops[-1]]
    a = dict(last.attrs)
    if r is Rule.MASKED_DW:
        require(ctx.tape is not None and c.mode is ExecutionMode.TRAIN_FWD_BWD and c.trainable is None
                and pol.observe == "gradients" and pol.max_fidelity is FidelityTier.REAL_EXACT_BOUNDED_FP
                and pol.finite_vjp is True and w.fidelity is FidelityTier.REAL_EXACT_BOUNDED_FP
                and last.op is K.Linear and last.op_id in ctx.vjp and w.before_ops == (last.op_id,)
                and w.after_ops == ("contract_active",) and not w.slot and not w.capacity
                and len(last.weights) == len(last.outputs) == len(a["segments"]) == 1
                and x == last.outputs[0].name and not last.state_writes
                and not a["bias"] and not a["rot128"] and not a["softcap"], "unsupported VJP")
        mask = ctx.support.get(last.op_id, 0)
        shape = ctx.shapes[last.weights[0]]
        require(len(w.dimensions) == 2 and type(w.dimensions[0]) is int
                and type(w.dimensions[1]) is tuple and all(type(i) is int for i in w.dimensions[1])
                and w.dimensions == (mask, shape) and type(mask) is int and 0 < mask < c.all
                and shape == (ctx.ts[x].shape[-1], ctx.ts[last.inputs[0]].shape[-1])
                and mask == c.tail(mask.bit_count()), "incorrect adjoint support")
        old, active = b * c.n, b * mask.bit_count()
        require(type(w.envelope) is float and w.envelope == dot_error_bound(old, active), "roundoff")
        aligned = active % pol.tile == 0 and old % pol.tile == 0
        return AlgebraicCostDelta(2 * (old - active) * prod(shape)), 0, 0, aligned
    require(all(type(v) in (int, str) for v in w.dimensions), "bad size or witness")
    require(x not in ctx.protected and w.slot == ('state:' if r == Rule.WINDOW_RING else 'ssa:') + x,
            'check, alias or operand')
    require(w.slot in ctx.alloc and w.capacity < ctx.alloc[w.slot], 'no capacity descent')
    freed = ctx.alloc[w.slot] - w.capacity
    delta = AlgebraicCostDelta(intermediate_bytes=freed)
    extra = io = 0
    if r == Rule.WINDOW_RING:
        s = ctx.slots[x]
        require(pol.chain_only and c.mode == ExecutionMode.PREFILL_FOR_DECODE and not c.prefix
                and s.kind == 'kv_ring' and s.commit_rule == 'ring_wrap'
                and w.before_ops == (last.op_id,) and w.after_ops == ('modulo_ring',)
                and last.op is K.GQAAttention
                and ctx.readers[x] == [last.op_id], 'ring lifetime')
        width = a['window']
        require(0 < width < s.shape[2] and w.dimensions == (s.shape[2], width)
                and w.capacity == s.shape[0] * _aligned(2 * width * prod(s.shape[3:]) * DTYPE_BYTES[s.dtype]),
                'ring capacity')
        return AlgebraicCostDelta(persistent_bytes=freed), 0, 0, True
    t = ctx.ts[x]
    mask = ctx.rows[x]
    rows = b*mask.bit_count()
    require(mask and ctx.defs[x] is first and t.dtype == ('f32' if r == Rule.FINAL_STATE else 'bf16'),
            'type or producer')
    require(not first.state_writes and not last.state_writes and
            all(ctx.ws[key].read_only for o in (first, last) for key in o.weights), 'effect or mutable weight')
    if r in (Rule.PENDING_VIEW, Rule.INDEX_VIEW, Rule.BROADCAST_VIEW, Rule.FINAL_STATE):
        require(w.before_ops == (last.op_id,), 'arity')
    else:
        require(w.before_ops == (first.op_id, last.op_id) and len(ctx.users[x]) == 1
                and ctx.users[x][0][0] == last.op_id, 'fanout')
    if r in (Rule.PENDING_VIEW, Rule.INDEX_VIEW, Rule.BROADCAST_VIEW):
        require(w.capacity == 0, 'view must be immutable')
        i = last.outputs.index(t)
        if r == Rule.BROADCAST_VIEW:
            require(last.op == K.HyperConnection and a['mode'] == 'init'
                    and not i and w.after_ops == ('repeat_view',)
                    and w.dimensions == (last.inputs[0], a['C'], a['d'])
                    and t.shape[-1] == a['C']*a['d'], 'not a repeated lane')
            width = a['d']
        else:
            require(w.after_ops == ('identity_view',) and w.dimensions == (i, last.inputs[i]), 'view map')
            if r == Rule.PENDING_VIEW:
                require(last.op == K.KVQuantCommit and a['codec'] == 'bf16' and i in (0,1), 'quantization')
            else:
                require(last.op == K.SparseIndexerAttention and i in (2,4), 'non-identity port')
            width = t.shape[-1]
        src = ctx.ts[last.inputs[i]]
        require(src.dtype == t.dtype and src.shape == (*t.shape[:-1], width)
                and not mask & ~ctx.rows[src.name] and 'ssa:'+src.name in ctx.alloc,
                'missing source or incompatible read-only view')
        io = rows*t.shape[-1]*2
    elif r == Rule.FINAL_STATE:
        require(last.op == K.GatedDeltaNet and t == last.outputs[1]
                and pol.chain_only and c.mode == ExecutionMode.PREFILL_FOR_DECODE
                and w.after_ops == ('pending_final',) and mask == c.all, 'journal observable')
        s = ctx.slots[last.state_reads[0]]
        binding = ctx.bindings.get(s.name)
        require(binding and binding.values == (x,) and binding.rule == 'delta_rank1_prefix'
                and len(ctx.users[x]) == 1 and ctx.ids[ctx.users[x][0][0]].op == K.TreeVerifyCommit
                and s.dtype == 'f32' and s.shape == (b,a['H_v'],a['D_v'],a['D_k'])
                and w.capacity == s.nbytes and w.dimensions == (s.name, c.n)
                and w.capacity % 64 == 0, 'state publication')
        io = rows*t.shape[-1]*4 - w.capacity
    elif r == Rule.SHORTLIST_DOT:
        require(first.op == K.Linear and last.op == K.ShortlistGather and pol.indexed_loads
                and a['sparse_rows'] and last.inputs == (x,) and w.after_ops == ('indexed_dot',)
                and len(first.weights) == len(first.outputs) == 1 and not w.capacity
                and not dict(first.attrs)['bias'] and not c.unproved_panels, 'not a shortlist')
        matrix = ctx.ws[first.weights[0]]
        n, k = matrix.shape
        count = a['static_n'] + a['ring_n']
        require(n == ctx.spec.vocab == t.shape[-1] and 0 < count < n and count % pol.tile == 0
                and all(out.shape[-1] == count for out in last.outputs)
                and w.dimensions == (a['static_n'], a['ring_n'], n), 'indices or tile')
        # One compact packed logical stream per row. Indexed fetch amplification is gated.
        compact = codec_weight_nbytes((count, k), matrix.codec, matrix.scale_dtype)
        extra = (pol.gather_penalty - 1) * rows * compact
        io = 2 * rows * n
        delta += AlgebraicCostDelta(2 * rows * (n - count) * k,
                                    weight_traffic_bytes=rows * (weight_spec_nbytes(matrix) - compact))
    elif r == Rule.RELATIVE_LAGS:
        require(first.op == K.PositionalEncode and dict(first.attrs)['mode'] == 'rel_proj'
                and last.op == K.GQAAttention and a['rel'] and w.after_ops == ('ragged_relative',)
                and last.inputs[-1-int(a['sinks'])-int(a['o_gate'])] == x, 'relative operand')
        width, k = ctx.shapes[first.weights[0]]
        h = a['H']
        require(t.shape[-1] == h*width and width % pol.tile == 0, 'relative domain')
        # Independent O(n) tile occupancy count, bounded by the admitted geometry.
        lanes = _count_lag_lanes(mask, c.prefix, width, pol.tile)
        require(w.dimensions == (width, h, pol.tile, lanes)
                and w.capacity == b * _aligned(2 * lanes * h), 'incorrect lag map')
        skipped = rows * width - b * lanes
        require(ctx.ws[first.weights[0]].codec == 'bf16', 'relative codec')
        delta += AlgebraicCostDelta(2 * skipped * h * k, weight_traffic_bytes=2 * skipped * k)
        io = 2 * skipped * h
    elif r == Rule.INDEX_BUDGET:
        require(first.op == K.Linear and last.op == K.SparseIndexerAttention
                and last.inputs[3] == x and first.outputs[0] == t and len(first.outputs) == 2
                and w.after_ops == ('late_index_query',) and not c.unproved_panels
                and len(first.weights) == 1 and not dict(first.attrs)['bias'], 'query segment')
        matrix = ctx.ws[first.weights[0]]
        width = t.shape[-1]
        require(width == a['index_dim']*a['index_heads'] and width % pol.tile == 0
                and width % c.channel_align == 0 and a['budget'] % a['block_size'] == 0
                and dict(first.attrs)['segments'] == tuple(v.shape[-1] for v in first.outputs),
                'query boundary')
        demand = mask & (c.all << max(0, min(c.n, a['budget'] - c.prefix)))
        require(w.dimensions == (demand, a['budget'])
                and w.capacity == b * _aligned(2 * width * demand.bit_count()), 'ranking still live')
        removed = b * (mask ^ demand).bit_count()
        require(width < matrix.shape[0] and width % CODEC_REGISTRY[matrix.codec].row_align == 0,
                "partial codec panel")
        panel = codec_weight_nbytes((width, matrix.shape[-1]), matrix.codec, matrix.scale_dtype)
        delta += AlgebraicCostDelta(2 * removed * width * matrix.shape[-1],
                                    weight_traffic_bytes=removed * panel)
        io = 2 * removed * width
    else:
        raise VerificationError('unimplemented schema')
    return delta, io, extra, True


@_algebraic_checks
def verify_algebraic_storage(allocs, sizes, temps, round_wipe, episode_wipe, zero_verify, reserved=()):
    """Independent exact ownership and full-allocation checks, including all slack."""
    require(type(allocs) is tuple and len(allocs) == len(sizes), 'allocation count')
    seen = set()
    for a in allocs:
        require(type(a) is Allocation and type(a.name) is str and a.alias_group == "" and a.name not in seen
                and a.name not in reserved and a.writable is True and a.space == 'device'
                and type(a.nbytes) is int and a.nbytes == sizes.get(a.name) and a.nbytes > 0
                and type(a.alignment) is int and a.alignment == 64 and not a.nbytes % 64
                and a.lifetime == ('round_temp' if a.name in temps else 'episode'), 'owner/alias')
        seen.add(a.name)
    require(seen == sizes.keys(), 'missing allocation')
    # Track 8 uses names with colons. Core storage requires identifier syntax.
    canon = {name: f"slot{i}" for i, name in enumerate(sizes)}
    for spans, inventory in ((episode_wipe, sizes), (zero_verify, sizes),
                             (round_wipe, {k: sizes[k] for k in temps if k in sizes})):
        require(type(spans) is tuple and len(spans) == len(inventory)
                and all(type(s) is WipeSpan and type(s.start) is type(s.stop) is int
                        and s.start == 0 and inventory.get(s.allocation) == s.stop for s in spans)
                and len({s.allocation for s in spans}) == len(spans), 'full wipe/zero verification')
        _coverage(tuple(WipeSpan(canon[s.allocation], s.start, s.stop) for s in spans),
                  {canon[k]: v for k, v in inventory.items()})


def _verify_algebraic_demand(spec, sliced_plan, rewrites, index):
    """Reconstruct demand after fusion. Preserve original widening on other ports."""
    ctx, c = index, sliced_plan.contract
    if not rewrites:
        return
    if ctx.tape is not None:
        # Only parameter reductions change. Independently trace every possible
        # dense influence, including paths outside the proposed live subgraph.
        dense_grads, proven = {"d.loss"}, set()
        hidden_grad = "d." + ctx.tape.forward_ops[-1].inputs[0]
        for op in ctx.tape.backward_ops:
            if op.op is TrainingOp.FusedLinearCrossEntropy:
                dense_grads.update(g for g in op.grad_outputs if g != hidden_grad)
                continue
            if (op.fwd_op_id in ctx.coupled
                    or op.op not in (K.Linear, K.RMSNorm, K.ElementwiseAct)
                    or not dense_grads.isdisjoint(op.grad_inputs)):
                dense_grads.update(op.grad_outputs)
            elif op.op is K.Linear and op.grad_weights:
                proven.add(op.fwd_op_id)
        for w in rewrites:
            require(w.rule_id is Rule.MASKED_DW and w.before_ops[0] in proven
                    and w.dimensions[0] == c.active, "adjoint closure")
        return
    late = {w.before_ops[-1]: w.dimensions[0] for w in rewrites if w.rule_id is Rule.INDEX_BUDGET}
    finals = {w.operand for w in rewrites if w.rule_id is Rule.FINAL_STATE}
    revised = finals | {w.operand for w in rewrites if w.rule_id is Rule.INDEX_BUDGET}
    live = defaultdict(int)
    for x, m in (*ctx.cert.checks, *c.values, *c.aliases, *c.diagnostics):
        live[x] |= m
    for (_, x), m in ctx.cert.hidden:
        live[x] |= m
    lags = dict(c.max_lags)
    for op in reversed(ctx.ops):
        k = op.op_id
        if op.op == K.StochasticSelect:
            for name in op.inputs:
                live[name] |= ctx.rows[name]  # implicit score roots
        masks = []
        for t in op.outputs:
            m = live[t.name]
            require(not m & ~ctx.rows[t.name], 'demand escaped original support')
            if t.name not in revised:
                m = ctx.rows[t.name]  # keep all nonlocal, coupled and effect obligations
            live[t.name] = m
            masks.append(m)
        pending = []
        if op.op == K.TreeVerifyCommit:
            pending = [c.tail(1) if x in finals else m
                       for x, m in zip(op.inputs[5:], ctx.reads[k][5:], strict=True)]
        # A terminal journal retains the entire scan but publishes only its last
        # row. Check publication demand separately from the recurrent inputs.
        if op.op is K.GatedDeltaNet and op.outputs[1].name in finals:
            masks[1] = c.all
        reads = list(_operand_masks(op, tuple(masks), c, pending, lags, ctx.coupled))
        if k in late:
            reads[3] &= late[k]
        for name, m in zip(op.inputs, reads, strict=True):
            if name in ctx.ts:
                live[name] |= m
    for w in rewrites:
        if w.rule_id == Rule.INDEX_BUDGET:
            require(live[w.operand] == w.dimensions[0], 'incomplete query pullback')
        if w.rule_id == Rule.FINAL_STATE:
            require(live[w.operand] == c.tail(1), 'interior state still demanded')


@_verification_scope
@_algebraic_checks
def verify_algebraic_exposure_soundness(spec, sliced_plan, trusted_contract, cert, *,
                                        allow_real_exact_bounded_fp: bool = False) -> tuple[
        tuple[AlgebraicRewriteWitness, AlgebraicCostDelta], ...]:
    """Verify the original observation boundary before inspecting untrusted changes."""
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    require(sliced_plan.contract == trusted_contract, "observation substitution")
    verify_causal_slice_soundness(spec, sliced_plan, trusted_contract, sliced_plan.certificate)
    require(type(cert) is AlgebraicExposureCertificate and type(cert.rewrites) is tuple
            and type(cert.policy) is AlgebraicExposurePolicy and type(cert.cost_profile) is SiliconCostProfile
            and cert.checks == sliced_plan.certificate.checks
            and all(type(mask) is int for _, mask in cert.checks), "invalid algebraic inventory")
    _check_pure_descriptor(cert)
    replace(cert)
    replace(cert.policy)
    replace(cert.cost_profile)
    if cert.verified:
        require(cert.witness_digest == algebraic_certificate_digest(cert), "unbound algebraic digest")
    if cert.rewrites and sliced_plan.training_graph is not None:
        require(allow_real_exact_bounded_fp, "training exposure deferred")
        require(all(w.rule_id is Rule.MASKED_DW for w in cert.rewrites), "unsupported training rewrite")
    ctx = _build_algebraic_index(spec, sliced_plan)
    sizes, credits, seen, views = ctx.alloc.copy(), [], set(), {}
    for w in cert.rewrites:
        if cert.verified:
            require(w.cost_gate is not None, "missing verified cost gate")
        delta, _ = verify_algebraic_rewrite_local(
            spec, sliced_plan, cert.policy, cert.cost_profile, w, _index=ctx,
            allow_real_exact_bounded_fp=allow_real_exact_bounded_fp,
        )
        require(w.operand not in seen, "overlapping claims")
        seen.add(w.operand)
        if w.slot:
            if w.capacity:
                sizes[w.slot] = w.capacity
            else:
                del sizes[w.slot]
        if w.rule_id in (Rule.PENDING_VIEW, Rule.INDEX_VIEW, Rule.BROADCAST_VIEW):
            views[w.operand] = w.dimensions[0 if w.rule_id == Rule.BROADCAST_VIEW else 1]
        credits.append((w, delta))
    _verify_algebraic_demand(spec, sliced_plan, cert.rewrites, ctx)
    # Every view resolves through a strictly earlier, immutable definition.
    # This restricted lowering uses fresh slots, so extending a source lifetime is free.
    owners = {}
    for op in ctx.ops:
        for t in op.outputs:
            if t.name in views:
                require(views[t.name] in owners, 'dangling view')
                owners[t.name] = owners[views[t.name]]
            elif 'ssa:'+t.name in sizes:
                owners[t.name] = t.name
    temps = {s.allocation for s in sliced_plan.round_wipe}
    reserved = {x for w in ctx.ws.values() for x in (w.name, w.alias_group) if x}
    verify_algebraic_storage(cert.allocations, sizes, temps, cert.round_wipe, cert.episode_wipe,
                             cert.zero_verify, reserved)
    return tuple(credits)


@_algebraic_checks
def certify_algebraic_exposure(spec, sliced_plan, cert, *,
                               allow_real_exact_bounded_fp: bool = False) -> AlgebraicExposureCertificate:
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    require(type(cert) is AlgebraicExposureCertificate and cert.verified is False
            and cert.witness_digest == "", "expected uncertified algebraic exposure")
    verify_algebraic_exposure_soundness(
        spec, sliced_plan, sliced_plan.contract, cert, allow_real_exact_bounded_fp=allow_real_exact_bounded_fp,
    )
    return replace(cert, verified=True, witness_digest=algebraic_certificate_digest(cert))


@_algebraic_checks
def verify_generator_bank(bank: GeneratorBank, witness: AlgebraicRewriteWitness) -> tuple[int, dict[str, int]]:
    """Check every occurrence in original summation order, including duplicates."""
    cert = witness
    require(type(bank) is GeneratorBank, "invalid generator bank")
    replace(bank)
    require(bank.stable and bank.ordered and not bank.required_materializations, 'snapshot or observation')
    require(type(cert) is AlgebraicRewriteWitness and cert.rule_id is Rule.ORDERED_GENERATORS
            and cert.fidelity is FidelityTier.EXACT_0ULP and cert.envelope == 0 and cert.slot == 'msg'
            and cert.operand == 'bank' and cert.after_ops == ('snapshot', 'ordered_replay')
            and cert.before_ops == tuple(o.op_id for o in bank.messages), 'bank recipe')
    replace(cert)
    sources, lists, n, d = cert.dimensions
    require(type(sources) is tuple and type(lists) is tuple and type(n) is int and type(d) is int
            and len(lists) == len(bank.messages) and len(set(sources)) == len(sources)
            and set(sources) == {x for op in bank.messages for x in op.inputs}
            and len(set(cert.before_ops)) == len(lists) and (n, d) == (bank.rows, bank.width)
            and n > 0 and d > 0, 'bank geometry')
    coeffs = 0
    for op, refs in zip(bank.messages, lists, strict=True):
        require(op.op is K.CrossBlockMix and dict(op.attrs)['mode'] in ('fixed_alpha', 'softmax_read')
                and len(op.outputs) == 1 and op.outputs[0].dtype == 'f32'
                and op.outputs[0].shape == (n, d) and not op.state_writes and len(op.weights) == 1
                and len(refs) == len(op.inputs) == dict(op.attrs)['S'] and len(refs) >= 2
                and all(type(j) is int and 0 <= j < len(sources) for j in refs)
                and tuple(sources[j] for j in refs) == op.inputs, 'lost source, order or coefficient')
        coeffs += len(refs)
    old = _aligned(4 * n * d * len(lists))
    slots = {'sources': _aligned(4 * n * d * len(sources)), 'probabilities': _aligned(4 * n * coeffs)}
    require(sum(slots.values()) == cert.capacity < old and all(v % 64 == 0 for v in slots.values()),
            'bank size')
    return old, slots


@_algebraic_checks
def verify_storage_tail(witness: AlgebraicRewriteWitness, logical: int, storage: int, width: int,
                        alignment: int, *, checked_stop: int = 0) -> None:
    cert = witness
    require(type(cert) is AlgebraicRewriteWitness and
            all(type(v) is int for v in (logical, storage, width, alignment, checked_stop)),
            "invalid padding descriptors")
    require(0 < logical <= storage and alignment > 0 and width > 0 and 0 <= checked_stop <= logical,
            'live tail')
    retained = ((logical - 1) // alignment + 1) * alignment
    require(cert.rule_id is Rule.STORAGE_TAIL and cert.fidelity is FidelityTier.EXACT_0ULP and cert.envelope == 0
            and not cert.slot and not cert.capacity and cert.operand == 'table'
            and cert.before_ops == ('stored',) and cert.after_ops == ('logical',)
            and cert.dimensions == (logical, storage, retained, width),
            'unproved physical padding')


@_algebraic_checks
def verify_chain_witness(witness, shapes, policy, *, private=True, rounding_free=True, tile=1,
                         abs_floor=None) -> None:
    """Verify the relative coefficient and the additive FP32 underflow allowance.

    Shape-only receipts implicitly include the format-wide floor. A caller
    publishing an explicit absolute term must cover it without input bounds.
    """
    w = witness
    require(type(w) is AlgebraicRewriteWitness and type(tile) is int and tile > 0
            and private is True and rounding_free is True, "invalid chain assumptions")
    (m, k), (inner, r), (last, n) = shapes
    require(all(type(i) is int for i in (m, k, inner, r, last, n))
            and k == inner and r == last and min(m, k, r, n) > 0
            and all(i % tile == 0 for i in (m, k, r, n)), 'chain geometry')
    require(w.rule_id is Rule.MATRIX_CHAIN and w.before_ops == ('AB', '(AB)C')
            and w.after_ops == ('BC', 'A(BC)') and w.operand == 'AB' and w.dimensions == (m, k, r, n)
            and w.fidelity is FidelityTier.REAL_EXACT_BOUNDED_FP and w.envelope == chain_error_bound(k, r)
            and policy.observe == 'bounded_tensor' and _admitted(policy, w), 'chain witness')
    if abs_floor is not None:
        require(type(abs_floor) is float and chain_underflow_bound(k, r) <= abs_floor < float("inf"),
                "insufficient chain underflow floor")
    require(w.slot == 'AB' and w.capacity == 4 * k * n and m * r > k * n
            and k * r * n + m * k * n < m * k * r + m * r * n, 'chain cost')


@_algebraic_checks
def verify_arithmetic_witness(site: ArithmeticSite, witness: AlgebraicRewriteWitness,
                              policy: AlgebraicExposurePolicy, values, *, env=IEEE_F32):
    """Check a finite, input-specific arithmetic witness independently of stage admission."""
    import numpy as np

    w = witness
    require(type(site) is ArithmeticSite and type(policy) is AlgebraicExposurePolicy,
            "invalid arithmetic descriptor")
    replace(site)
    replace(policy)
    require(type(w) is AlgebraicRewriteWitness and w.rule_id is site.op
            and not site.observed_intermediate and not w.slot and not w.capacity
            and w.before_ops == ('source',) and w.after_ops == ('replacement',)
            and w.operand == 'x' and w.dimensions == (site.width,) and site.width > 0
            and _admitted(policy, w), 'site/observer')
    replace(w)
    x = verify_numeric_env(site, env, values)
    if site.op in (Rule.GREEDY_AFFINE, Rule.SOFTMAX_SHIFT, Rule.DIAGONAL_SCALE):
        require(site.codec == 'f32', 'expected f32 arithmetic')
        with np.errstate(over="raise", invalid="raise"):
            scale, shift = project_env((site.scale, site.shift), env)
        require(np.isfinite(scale) and scale > 0 and np.isfinite(shift), 'positive finite affine')
    if site.op in (Rule.GREEDY_AFFINE, Rule.SOFTMAX_SHIFT):
        with np.errstate(over="raise", invalid="raise"):
            scaled = project_env(x * scale, env)
            y = project_env(scaled + shift, env)
        require(np.isfinite(scaled).all() and np.isfinite(y).all(), 'overflow')
        if site.op == Rule.GREEDY_AFFINE:
            require(w.fidelity is FidelityTier.ARGMAX_EXACT and np.array_equal(
                np.argsort(-x, kind='stable'), np.argsort(-y, kind='stable')), 'tie or order')
        else:
            require(site.scale == 1 and scale == 1 and w.fidelity is FidelityTier.DISTRIBUTION_EXACT,
                    'not a shift')
            with np.errstate(over="raise", invalid="raise"):
                xx = project_env(x - x.max(-1, keepdims=True), env)
                yy = project_env(y - y.max(-1, keepdims=True), env)
            require(np.isfinite(xx).all() and xx.tobytes() == yy.tobytes(), 'rounded shift')
    elif site.op == Rule.INVERSE_FRAME:
        require(site.frozen and site.codec in ('f32', 'bf16') and len(site.frames) == 3
                and 'fwht128_sign' not in site.frames
                and site.frames[0] == site.frames[2] and site.frames[0] != site.frames[1], 'frame or codec')
        if site.permutation:
            require(w.fidelity is FidelityTier.EXACT_0ULP and sorted(site.permutation) == list(range(site.width))
                    and all(type(i) is int for i in site.permutation), 'invalid permutation pair')
            return x[..., site.permutation][..., np.argsort(site.permutation)]
        require(site.frames[1] == 'H_128' and site.width % 128 == 0 and site.codec == 'f32'
                and x.dtype == np.float32 and w.fidelity is FidelityTier.REAL_EXACT_BOUNDED_FP, 'Hadamard boundary')
        # Check a conservative two-pass componentwise envelope against supplied limit.
        require(np.max(np.abs(x)) <= 1e30, 'Hadamard overflow domain')
        require(w.envelope == hadamard128_error_bound(), 'Hadamard envelope')
        with np.errstate(under="raise", over="raise", invalid="raise"):
            return _unsigned_rotation(_unsigned_rotation(x, env), env)
    elif site.op == Rule.DIAGONAL_SCALE:
        # Check the activation rounding as well as invertibility on the weights.
        require(site.frozen and site.codec == 'f32' and x.dtype == np.float32
                and w.fidelity is FidelityTier.EXACT_0ULP
                and math.frexp(site.scale)[0] == math.frexp(scale)[0] == 0.5
                and site.shift == 0 and shift == 0
                and site.frames == ('plain', 'plain'), 'unproved scale or quantization')
        # values[...,0,:] and values[...,1,:] are activations and weight rows.
        with np.errstate(over="raise", invalid="raise"):
            scaled = project_env(x * scale, env)
            require(x.ndim >= 2 and x.shape[-2] == 2 and np.isfinite(scaled).all()
                    and np.array_equal(project_env(scaled / scale, env), x), 'scale underflow or overflow')
            left = project_env(scaled[..., 0, :] * x[..., 1, :], env)
            right = project_env(x[..., 0, :] * scaled[..., 1, :], env)
        require(np.isfinite(left).all() and left.tobytes() == right.tobytes(), 'unequal dot terms')
        return right
    else:
        raise VerificationError('unknown arithmetic schema')
    return x


def _unsigned_rotation(x, env):
    """Independent normalized butterfly for a single unsigned frame change."""
    import numpy as np

    def fence(value):
        projected = project_env(value, env)
        # The relative roundoff bound excludes any extra flush to zero.
        require(np.array_equal(value, projected), "Hadamard underflow domain")
        return projected

    y = x.copy().reshape(-1, 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(-1, 2, step)
        a, b = z[:, 0].copy(), z[:, 1].copy()
        z[:, 0], z[:, 1] = fence(a + b), fence(a - b)
    scale = project_env(1 / math.sqrt(128), env)
    return fence(y * scale).reshape(x.shape)
