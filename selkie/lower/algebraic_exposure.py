"""Bounded algebraic rewrites above a verified causal slice.

Match once in original port order. Every accepted instruction must pass both
the local proof and the independent, whole-schedule demand and ownership proof.
The numerical helpers below are CPU oracles, never automatic relaxations.
"""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from functools import reduce
from hashlib import blake2b
from marshal import dumps
from operator import or_
from secrets import compare_digest, token_bytes

import numpy as np

from ..algebra.fidelity import Fidelity, FidelityTier, dot_error_bound
from ..autodiff import TrainingOp, _matmul_flops
from ..contracts import VerificationError, require
from ..dsl import (
    CODEC_REGISTRY, AlgebraicCostDelta as Cost, AlgebraicExposureCertificate,
    AlgebraicExposurePolicy, AlgebraicRewriteWitness, AlgebraicRuleId as Rule,
    CausalSlicePlan, ExecutionMode, GeneratorBank, ObservableContract, SiliconCostProfile,
    algebraic_certificate_digest,
    codec_weight_nbytes, weight_spec_nbytes,
)
from ..ir import Allocation, ModelSpec, WipeSpan
from ..numeric import fwht128_sign
from ..numpy_ref import _cap, _linear
from ..ops import OpKind as K
from ..target import SYNTHETIC_M5U_PROFILE
from ..verifier_core import _verification_scope
from ..verifier import (
    _build_algebraic_index, certify_algebraic_exposure, verify_algebraic_rewrite_local,
    verify_causal_slice_soundness, verify_storage_tail,
)
from .checkpointing import prune_dead_checkpoint_saves, solve_remat
from .causal_slice import TemplateQuotient, _slice_quotient, quotient_model_for_templates
from .rewrite_search import bounded_proposals, select_owner_witnesses


def cost_profile_from_target(profile=SYNTHETIC_M5U_PROFILE) -> SiliconCostProfile:
    return SiliconCostProfile(
        sku=profile.key.sku, dram_rw_gbs=profile.dram_rw_gbs,
        min_matrix_tops=min(dict(profile.matrix_tops).values()),
        alu_f32_tops=profile.alu_f32_tops, issue_us=profile.issue_us,
        serial_drain_us=profile.serial_drain_us,
    )


def aligned(n, a=64):
    require(type(a) is int and a > 0 and type(n) is int and n >= 0, "alignment")
    return (n + a - 1) // a * a


def runs(mask):
    """Yield maximal half-open runs in a row word in linear time without bignum loops."""
    require(type(mask) is int and mask >= 0, "row word")
    if not mask:
        return
    data = mask.to_bytes((mask.bit_length() + 7) // 8, "little")
    full = 0xffffffffffffffff
    run_lo = None
    run_hi = 0
    for offset in range(0, len(data), 8):
        word = int.from_bytes(data[offset:offset + 8], "little")
        base = offset << 3
        if not word:
            if run_lo is not None:
                yield run_lo, run_hi
                run_lo = None
            continue
        if word == full:
            if run_lo is None:
                run_lo = base
            run_hi = base + 64
            continue
        while word:
            lo = (word & -word).bit_length() - 1
            end = (word | (word - 1)) + 1
            hi = (end & -end).bit_length() - 1
            word &= -(end & -end)
            start = base + lo
            stop = base + hi
            if run_lo is not None and start == run_hi:
                run_hi = stop
            else:
                if run_lo is not None:
                    yield run_lo, run_hi
                run_lo, run_hi = start, stop
    if run_lo is not None:
        yield run_lo, run_hi


def segment_cover(widths, masks):
    """Coalesce adjacent equal-demand bands in the original channel frame."""
    require(len(widths) == len(masks) and all(type(n) is int and n > 0 for n in widths),
            "segments")
    bands, start = [], 0
    for width, mask in zip(widths, masks):
        require(type(mask) is int and mask >= 0, "segment mask")
        if mask:
            if bands and bands[-1][0] == mask and bands[-1][2] == start:
                bands[-1] = (mask, bands[-1][1], start + width)
            else:
                bands.append((mask, start, start + width))
        start += width
    return tuple(bands)


def lag_width_sum(mask, prefix, width, tile):
    """Sum visible lag tiles using a saturated triangular prefix per run."""
    require(prefix >= 0 and width > 0 and tile > 0, "lag geometry")

    def cumulative(n):
        q, r = divmod(min(n, width), tile)
        return tile * tile * q * (q + 1) // 2 + r * min(width, tile * (q + 1)) + max(0, n - width) * width

    return sum(cumulative(prefix + hi) - cumulative(prefix + lo) for lo, hi in runs(mask))


def _attention_proposals(index, op, attrs, policy):
    c, key = index.c, op.op_id
    if policy.chain_only and not c.prefix and c.mode == ExecutionMode.PREFILL_FOR_DECODE:
        for name in op.state_reads:
            slot = index.slots[name]
            if slot.kind != "kv_ring":
                continue
            span = attrs["window"]
            streams, _, length, *_ = slot.shape
            if 0 < span < length:
                size = streams * aligned(slot.nbytes // streams // length * span)
                yield AlgebraicRewriteWitness(
                    Rule.WINDOW_RING, (key,), ("modulo_ring",), name, (length, span),
                    slot="state:" + name, capacity=size,
                )
    if policy.stage >= 2 and attrs.get("rel"):
        position = -sum(bool(attrs.get(k)) for k in ("rel", "sinks", "o_gate"))
        rel = index.defs[op.inputs[position]]
        out = rel.outputs[0]
        heads = attrs["H"]
        width = out.shape[-1] // heads
        if width % policy.tile == 0:
            rows = index.rows[out.name]
            lanes = lag_width_sum(rows, c.prefix, width, policy.tile)
            if lanes < width * rows.bit_count():
                yield AlgebraicRewriteWitness(
                    Rule.RELATIVE_LAGS, (rel.op_id, key), ("ragged_relative",), out.name,
                    (width, heads, policy.tile, lanes), slot="ssa:" + out.name,
                    capacity=c.streams * aligned(2 * lanes * heads),
                )


def propose(index, policy, *, allow_real_exact_bounded_fp: bool = False):
    """Generate bounded proposals. A pattern match confers no authority."""
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    c = index.c
    if not policy.stage or c.parents or c.full or not policy.canonical_kernel:
        return iter(())
    if index.tape is not None:
        return _masked_dw_proposals(index) if allow_real_exact_bounded_fp and policy.finite_vjp else iter(())
    return _inference_proposals(index, policy)


def _masked_dw_proposals(index):
    c = index.c
    for op in index.ops:
        key = op.op_id
        if key in index.coupled or not index.effects[key] or op.op is not K.Linear:
            continue
        mask = index.support.get(key, c.all)
        if mask and mask != c.all and len(op.weights) == len(dict(op.attrs)["segments"]) == 1:
            yield AlgebraicRewriteWitness(
                Rule.MASKED_DW, (key,), ("contract_active",), op.outputs[0].name,
                (mask, index.shapes[op.weights[0]]), FidelityTier.REAL_EXACT_BOUNDED_FP,
                dot_error_bound(c.n * c.streams, mask.bit_count() * c.streams),
            )


def _inference_proposals(index, policy):
    c = index.c
    for op in index.ops:
        key, kind = op.op_id, op.op
        if key in index.coupled or not index.effects[key]:
            continue
        attrs = dict(op.attrs)
        if (kind == K.ShortlistGather and policy.stage >= 2 and policy.indexed_loads
                and attrs["sparse_rows"]):
            name = op.inputs[0]
            yield AlgebraicRewriteWitness(
                Rule.SHORTLIST_DOT, (index.defs[name].op_id, key), ("indexed_dot",), name,
                (attrs["static_n"], attrs["ring_n"], index.spec.vocab), slot="ssa:" + name,
            )
        elif kind == K.HyperConnection and attrs["mode"] == "init":
            name = op.outputs[0].name
            yield AlgebraicRewriteWitness(
                Rule.BROADCAST_VIEW, (key,), ("repeat_view",), name,
                (op.inputs[0], attrs["C"], attrs["d"]), slot="ssa:" + name,
            )
        elif kind == K.GatedDeltaNet and policy.chain_only:
            name = op.outputs[1].name
            state = index.slots[op.state_reads[0]]
            yield AlgebraicRewriteWitness(
                Rule.FINAL_STATE, (key,), ("pending_final",), name,
                (state.name, c.n), slot="ssa:" + name, capacity=state.nbytes,
            )
        elif kind is K.GQAAttention:
            yield from _attention_proposals(index, op, attrs, policy)
        elif kind == K.SparseIndexerAttention or (kind == K.KVQuantCommit and attrs["codec"] == "bf16"):
            if kind == K.SparseIndexerAttention and policy.stage >= 2:
                query = op.inputs[3]
                budget = attrs["budget"]
                cutoff = max(0, min(c.n, budget - c.prefix))
                demand = index.rows[query] & ~((1 << cutoff) - 1)
                if demand != index.rows[query]:
                    width = index.ts[query].shape[-1]
                    yield AlgebraicRewriteWitness(
                        Rule.INDEX_BUDGET, (index.defs[query].op_id, key), ("late_index_query",),
                        query, (demand, budget), slot="ssa:" + query,
                        capacity=c.streams * aligned(2 * width * demand.bit_count()),
                    )
            rule, ports = ((Rule.INDEX_VIEW, (2, 4)) if kind == K.SparseIndexerAttention
                           else (Rule.PENDING_VIEW, (0, 1)))
            for i in ports:
                name = op.outputs[i].name
                yield AlgebraicRewriteWitness(
                    rule, (key,), ("identity_view",), name, (i, op.inputs[i]), slot="ssa:" + name,
                )


@_verification_scope
def expose_algebraic_dead_work(
    spec: ModelSpec, sliced_plan: CausalSlicePlan, policy: AlgebraicExposurePolicy | None = None,
    *, cost_profile: SiliconCostProfile | None = None, allow_real_exact_bounded_fp: bool = False,
) -> AlgebraicExposureCertificate:
    """Return a checked, additive schedule extension with fresh physical owners."""
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    if policy is None:
        policy = AlgebraicExposurePolicy()
    if cost_profile is None:
        cost_profile = cost_profile_from_target()
    require(type(policy) is AlgebraicExposurePolicy and type(cost_profile) is SiliconCostProfile,
            "invalid algebraic exposure policy or target")
    verify_causal_slice_soundness(spec, sliced_plan, sliced_plan.contract, sliced_plan.certificate)
    index = _build_algebraic_index(spec, sliced_plan)
    sections = (spec.pre_ops, *(v.ops for v in spec.visits), spec.post_ops)
    owners = {op.op_id: i for i, ops in enumerate(sections) for op in ops}

    def section(w):
        # Match the ownership used by _lift_witnesses. Unknown proposals share one budget.
        ops = getattr(w, "before_ops", ()) if type(w) is AlgebraicRewriteWitness else ()
        if type(ops) is tuple and ops and type(ops[0]) is str:
            return owners.get(ops[0])
        return None

    admitted = []
    proposals = propose(index, policy, allow_real_exact_bounded_fp=allow_real_exact_bounded_fp)
    for witness in bounded_proposals(proposals, key=section):
        try:
            _, receipt = verify_algebraic_rewrite_local(
                spec, sliced_plan, policy, cost_profile, witness, _index=index,
                allow_real_exact_bounded_fp=allow_real_exact_bounded_fp,
            )
        except VerificationError:
            continue
        admitted.append(replace(witness, cost_gate=receipt))
    selected = select_owner_witnesses(admitted, key=section,
                                      allow_real_exact_bounded_fp=allow_real_exact_bounded_fp)
    sizes = index.alloc.copy()
    for witness in selected:
        if witness.slot:
            sizes[witness.slot] = witness.capacity

    temps = {span.allocation for span in sliced_plan.round_wipe}
    allocations = tuple(
        Allocation(name, "device", size, 64, "round_temp" if name in temps else "episode", True)
        for name, size in sizes.items() if size
    )
    spans = tuple(WipeSpan(a.name, 0, a.nbytes) for a in allocations)
    candidate = AlgebraicExposureCertificate(
        tuple(selected), sliced_plan.certificate.checks, allocations,
        tuple(s for s in spans if s.allocation in temps), spans, spans, policy, cost_profile,
    )
    return certify_algebraic_exposure(
        spec, sliced_plan, candidate, allow_real_exact_bounded_fp=allow_real_exact_bounded_fp,
    )


def discover_generator_span(bank: GeneratorBank, r_max: int = 8) -> AlgebraicRewriteWitness | None:
    """Discover a bounded basis while preserving every coefficient occurrence."""
    basis, indices = {}, []
    for op in bank.messages:
        if op.op != K.CrossBlockMix or dict(op.attrs).get("S") != len(op.inputs):
            return None
        row = []
        for name in op.inputs:
            row.append(basis.setdefault(name, len(basis)))
            if len(basis) > r_max:
                return None
        indices.append(tuple(row))
    if not basis or len(basis) >= len(bank.messages):
        return None
    sources = aligned(4 * bank.rows * bank.width * len(basis))
    coefficients = aligned(4 * bank.rows * sum(map(len, indices)))
    return AlgebraicRewriteWitness(
        Rule.ORDERED_GENERATORS, tuple(o.op_id for o in bank.messages),
        ("snapshot", "ordered_replay"), "bank", (tuple(basis), tuple(indices), bank.rows, bank.width),
        slot="msg", capacity=sources + coefficients,
    )


def price_generator_bank(
    old_bytes: int, slots: dict[str, int], bank: GeneratorBank, *, uses: int = 3,
    streams: int = 1, cost_profile: SiliconCostProfile | None = None,
) -> dict:
    """Price streaming and cached replay separately from capacity savings."""
    require(type(uses) is int and uses >= 1, "bank uses")
    require(type(streams) is int and streams >= 1, "bank streams")
    profile = cost_profile if cost_profile is not None else cost_profile_from_target()
    new = sum(slots.values())
    vector_bytes = 4 * bank.rows * bank.width * sum(len(op.inputs) for op in bank.messages)
    alu = (uses - 1) * 2 * vector_bytes // 4
    cold = (1 + uses) * old_bytes - new - uses * (vector_bytes + slots["probabilities"])
    warm = 2 * (old_bytes - new)
    gate = profile.evaluate_gate(
        Rule.ORDERED_GENERATORS, "bank", Cost(intermediate_bytes=old_bytes - new),
        io_saved=max(0, cold), extra_bytes=max(0, -cold), extra_alu=alu,
    )
    return dict(streams=streams, cold_bytes_saved=cold, cached_bytes_saved=warm,
                extra_alu=alu, cold_gate=gate.admitted)


def generator_bank_crossover(cost_info: dict, *, streams: int | None = None,
                             cost_profile: SiliconCostProfile | None = None) -> dict:
    """Exact cached break-even per stream for one extra issue and one serial drain."""
    profile = cost_profile if cost_profile is not None else cost_profile_from_target()
    cost = cost_info.get("cost", cost_info)
    n_streams = streams if streams is not None else cost.get("streams", 1)
    require(type(n_streams) is int and n_streams >= 1, "bank streams")
    per_stream_bytes = Fraction(cost["cached_bytes_saved"], n_streams)
    per_stream_alu = Fraction(cost["extra_alu"], n_streams)
    gain = (per_stream_bytes / Fraction(str(profile.dram_rw_gbs))
            - per_stream_alu / (1000 * Fraction(str(profile.alu_f32_tops))))
    require(gain > 0, "no crossover")
    fixed = 1000 * (Fraction(str(profile.issue_us)) + Fraction(str(profile.serial_drain_us)))
    ratio = fixed / gain
    return dict(net_ns_per_stream=str(gain), fixed_ns=int(fixed) if fixed.denominator == 1 else float(fixed),
                break_even=str(ratio), first_winning_batch=math.floor(ratio) + 1,
                cold_first_winning_batch=None)


def execute_generator_bank(witness: AlgebraicRewriteWitness, source_values: dict, probabilities):
    """Snapshot sources once, then replay each ordered FP32 occurrence on demand."""
    require(witness.rule_id is Rule.ORDERED_GENERATORS, "generator bank witness")
    names, indices, rows, width = witness.dimensions
    snapshots = tuple(np.array(source_values[k], np.float32, copy=True) for k in names)
    require(all(x.shape == (rows, width) for x in snapshots), "generator bindings")
    for refs, p in zip(indices, probabilities, strict=True):
        require(p.shape == (rows, len(refs)), "coefficient bindings")
        result = np.zeros_like(snapshots[0])
        for i, j in enumerate(refs):
            result += np.asarray(p[:, i, None], np.float32) * snapshots[j]
        yield result


def prove_storage_tail(logical: int, storage: int, width: int, alignment: int) -> AlgebraicRewriteWitness:
    witness = AlgebraicRewriteWitness(
        Rule.STORAGE_TAIL, ("stored",), ("logical",), "table",
        (logical, storage, aligned(logical, alignment), width),
    )
    verify_storage_tail(witness, logical, storage, width, alignment)
    return witness


def inspect_storage_tail(logical: int, storage: int, width: int, alignment: int) -> dict:
    witness = prove_storage_tail(logical, storage, width, alignment)
    tail = storage - logical
    return dict(logical=logical, storage=storage, tail=tail, width=width,
                retained_aligned=witness.dimensions[2], raw_bf16_bytes=2 * width * tail,
                hypothetical_flops_per_row=2 * width * tail, incremental_flops=0)


def inspect_model_inventory(spec: ModelSpec) -> dict:
    """Report syntactic opportunities before any semantic or silicon admission."""
    groups, counts = defaultdict(list), Counter()
    repeats, extras = [], []
    for op in spec.ops:
        counts[op.op.value] += 1
        attrs = dict(op.attrs)
        if op.op == K.CrossBlockMix:
            groups[op.inputs, op.outputs[0].dtype, op.outputs[0].shape].append(op)
        if op.op == K.HyperConnection and attrs["mode"] == "init":
            repeats.append(dict(op=op.op_id, channels=attrs["C"], generators=1))
    spans = sum(discover_generator_span(GeneratorBank(tuple(group), 1, spec.d_model)) is not None
                for group in groups.values())
    return dict(ops=len(spec.ops), visits=len(spec.visits), kinds=dict(counts), broadcasts=repeats,
                span_groups=spans, largest_common_source_group=max(map(len, groups.values()), default=0),
                table_tails=extras)


def _panel(weight, lo, hi):
    rows, width = weight.shape
    alignment = CODEC_REGISTRY[weight.codec].row_align
    require(0 <= lo < hi <= rows and lo % alignment == 0 and (hi == rows or hi % alignment == 0),
            "partial codec panel")
    return codec_weight_nbytes((hi - lo, width), weight.codec, weight.scale_dtype)


def _weight_read(index, op, masks, count):
    """One packed parameter stream per active token, without inter-token reuse."""
    if not count or not op.weights:
        return 0
    weights = [index.ws[key] for key in op.weights]
    weights = [index.ws[w.tied_to] if w.tied_to else w for w in weights]
    attrs = dict(op.attrs)
    if op.op == K.GroupedMoE:
        # Global expert gains are resident. Only panels and block scales
        # stream per routed token, as in the simulator's transfer model.
        one = sum(codec_weight_nbytes(w.shape, w.codec, w.scale_dtype) if w.codec == "nvfp4"
                  else weight_spec_nbytes(w) for w in weights)
        require(one % attrs["E"] == 0, "expert layout")
        return count * attrs["K"] * (one // attrs["E"])
    one = sum(weight_spec_nbytes(w) for w in weights)
    if op.op == K.EmbeddingLookup:
        table = weight_spec_nbytes(weights[0])
        return count * (table // weights[0].shape[0]) + one - table
    if op.op == K.Linear and len(masks) > 1:
        require(sum(attrs["segments"]) == weights[0].shape[0], "multi-pack panel unsupported")
        panels = sum(mask.bit_count() * _panel(weights[0], lo, hi)
                     for mask, lo, hi in segment_cover(attrs["segments"], masks))
        return count * (one - weight_spec_nbytes(weights[0])) + index.c.streams * panels
    return count * one


def _attention_flops(index, op, masks):
    attrs, prefix = dict(op.attrs), index.c.prefix
    if op.op == K.SparseIndexerAttention:
        return _prefix_flops(index, op, masks[0])
    window = attrs.get("window", 0)

    def cumulative(n):
        width = min(n, window or n)
        return width * n - width * (width - 1) // 2

    pairs = sum(cumulative(prefix + end) - cumulative(prefix + lo)
                for lo, end in runs(reduce(or_, masks, 0)))
    return 4 * pairs * attrs["H"] * attrs["HD"]


def _prefix_flops(index, op, mask):
    def cumulative(n):
        return _matmul_flops(op, index.shapes, 1, index.c.prefix + n)

    return sum(cumulative(end) - cumulative(lo) for lo, end in runs(mask))


def compute_causal_ledger(spec: ModelSpec, sliced_plan: CausalSlicePlan) -> Cost:
    """Price the verified schedule before algebraic exposure, including fixed replay."""
    c = sliced_plan.contract
    verify_causal_slice_soundness(spec, sliced_plan, c, sliced_plan.certificate)
    require(not c.parents, "ledger prices homogeneous chains only")
    index = _build_algebraic_index(spec, sliced_plan)
    b, n = c.streams, c.n
    temps = {w.allocation for w in sliced_plan.round_wipe}
    cost = Cost(0, sum(v for x, v in index.alloc.items() if x in temps),
                sum(v for x, v in index.alloc.items() if x not in temps))
    is_train = index.tape is not None and c.mode is ExecutionMode.TRAIN_FWD_BWD
    replay = Counter()
    if is_train:
        require(c.trainable is None and c.active, "ledger requires all roots and nonempty CE")
        base = solve_remat(index.tape, "tpu_v6e", policy="per_layer")
        replay = Counter(prune_dead_checkpoint_saves(base, sliced_plan).recompute_op_ids)
    for op in index.ops:
        key = op.op_id
        count = index.effects[key].bit_count()
        if not count:
            continue
        masks = tuple(index.rows[t.name] for t in op.outputs)
        reads = _weight_read(index, op, masks, count * b)
        ce = op.op == TrainingOp.FusedLinearCrossEntropy
        if is_train:
            forward = _matmul_flops(op, index.shapes, b, n)
            backward = _matmul_flops(op, index.shapes, b, n, backward=True) if key in index.vjp else 0
            if ce:
                # Preserve full auxiliary work. Only the head contraction is sparse.
                vocab = dict(op.attrs)["vocab"]
                d = index.shapes[op.weights[0]][1]
                skipped = 2 * b * (n - c.active.bit_count()) * vocab * d
                forward -= skipped
                backward -= 3 * skipped
            copies = 1 + replay[key]
            flops = copies * forward + backward
            reads *= copies + int(key in index.vjp) * (1 + int(ce))
        elif ce:
            vocab = dict(op.attrs)["vocab"]
            d = index.shapes[op.weights[0]][1]
            skipped = 2 * b * (n - c.active.bit_count()) * vocab * d
            flops = _matmul_flops(op, index.shapes, b, n) - skipped
        elif op.op == K.Linear:
            flops = 2 * b * index.shapes[op.weights[0]][1] * sum(
                mask.bit_count() * t.shape[-1] for mask, t in zip(masks, op.outputs))
        elif op.op in (K.GQAAttention, K.SparseIndexerAttention):
            flops = b * _attention_flops(index, op, masks)
        else:
            flops = _matmul_flops(op, index.shapes, b, count)
        cost += Cost(flops, weight_traffic_bytes=reads)
    return cost


def summarize_algebraic_credits(credits, groups: int = 1):
    """Account independent identical stream groups in two disjoint partitions."""
    require(type(groups) is int and groups > 0, "stream groups")
    classes = dict.fromkeys("ABCDEFG", Cost())
    tiers = {t.value: Cost() for t in FidelityTier}
    details = {}
    for witness, delta in credits:
        key, tier = witness.rule_id.value, witness.fidelity.value
        credit = delta * groups
        classes[key[0]] += credit
        tiers[tier] += credit
        detail = details.setdefault(key, dict(count=0, delta=Cost(), tier=tier,
                                              max_envelope=0.0, operands=[]))
        detail["delta"] += credit
        detail["max_envelope"] = max(detail["max_envelope"], witness.envelope)
        detail["count"] += groups
        detail["operands"].append(witness.operand)
    total = sum(classes.values(), Cost())
    require(total == sum(tiers.values(), Cost()), "double counted")
    return total, classes, tiers, details


def split_linear(x, w, widths, masks):
    """Pull back rows and channels without reordering the inner product."""
    require(sum(widths) == len(w) and w.shape[1] == x.shape[1], "split shape")
    for mask, lo, hi in segment_cover(widths, masks):
        require(mask.bit_length() <= len(x), "row outside split")
        for row, end in runs(mask):
            yield row, end, lo, hi, canonical_dot(x[row:end], w[lo:hi].T)


def canonical_dot(x, y):
    require(x.ndim == y.ndim == 2 and x.shape[1] == y.shape[0], "dot")
    result = np.zeros((len(x), y.shape[1]), dtype=np.result_type(x, y))
    for i in range(x.shape[1]):
        result += x[:, i, None] * y[i]
    return result


def indexed_head(x, w, ids):
    """One stream. Preserve repetitions, invalid sentinels and original row IDs."""
    valid = (ids >= 0) & (ids < len(w))
    out = np.full((len(x), len(ids)), -np.inf, dtype=x.dtype)
    out[:, valid] = canonical_dot(x, w[ids[valid]].T)
    return out, np.where(valid, ids, -1)


def compact_dw(x, dy, active, *, checked=None):
    """Finite-domain oracle for the transposed weight gradient."""
    require(active.dtype == bool and active.shape == (len(x),) and len(x) == len(dy), "mask")
    if checked is not None:
        require(np.isfinite(x[checked]).all() and np.isfinite(dy[checked]).all(), "finite boundary")
    require(np.all(dy[~active] == 0) and np.isfinite(x[active]).all()
            and np.isfinite(dy[active]).all(), "unproved zero or finite operands")
    return canonical_dot(x[active].T, dy[active])


def masked_dw_avoided_input_bytes(cert: AlgebraicExposureCertificate, sliced_plan: CausalSlicePlan) -> int:
    """One read of BF16 activations and FP32 cotangents per omitted row."""
    c = sliced_plan.contract
    total = 0
    for w in cert.rewrites:
        if w.rule_id is Rule.MASKED_DW:
            mask, (n, k) = w.dimensions
            total += (c.n - mask.bit_count()) * c.streams * (2 * k + 4 * n)
    return total


def execute_masked_dw(spec, sliced_plan, witness, x, dy, *, policy=None, cost_profile=None,
                      checked=None, allow_real_exact_bounded_fp: bool = False):
    """Check and execute one weight dot on flattened stream-major operands."""
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    if policy is None:
        policy = AlgebraicExposurePolicy(max_fidelity=FidelityTier.REAL_EXACT_BOUNDED_FP,
                                         observe="gradients", fp32_dot_limit=0.02, finite_vjp=True)
    index = _reference_index(spec, sliced_plan, witness, Rule.MASKED_DW, policy, cost_profile,
                             allow_real_exact_bounded_fp=allow_real_exact_bounded_fp)
    mask, (n, k) = witness.dimensions
    c = index.c
    rows = c.n * c.streams
    require(isinstance(x, np.ndarray) and isinstance(dy, np.ndarray)
            and x.shape == (rows, k) and dy.shape == (rows, n), "masked dW bindings")
    require(np.result_type(x, dy) in (np.dtype("float32"), np.dtype("float64")),
            "masked dW requires FP32 or FP64 accumulation")
    # Local verification proved the same contiguous suffix in every stream.
    active = np.tile(np.arange(c.n) >= c.n - mask.bit_count(), c.streams)
    with np.errstate(over="ignore", invalid="ignore"):
        dw = compact_dw(x, dy, active, checked=checked)
    require(np.isfinite(dw).all(), "nonfinite masked dW")
    return dw, witness.envelope


def choose_chain(m, k, r, n, unit=4, tile=1, *, cost_profile=None):
    """Compare the two matrix chain orders and retain left association on ties."""
    require(all(type(i) is int and i > 0 for i in (m, k, r, n, unit, tile)), "chain dimensions")
    profile = cost_profile if cost_profile is not None else cost_profile_from_target()
    left = Cost(2 * (m * k * r + m * r * n), unit * m * r)
    right = Cost(2 * (k * r * n + m * k * n), unit * k * n)
    delta = left - right
    if delta.flops > 0 and delta.intermediate_bytes > 0:
        receipt = profile.evaluate_gate(Rule.MATRIX_CHAIN, "AB", delta,
                                        aligned=all(x % tile == 0 for x in (m, k, r, n)),
                                        io_saved=2 * delta.intermediate_bytes)
        if receipt.admitted:
            return "right", delta
    return "left", Cost()


def affine_projection(coeff, weights, generators):
    """Consumer contraction in generator coordinates, under a real-arithmetic identity."""
    return (weights @ coeff) @ generators


def bf16_round_np(x):
    """Independent nearest-even oracle using the discarded half-word."""
    values = np.asarray(x, np.float32)
    bits = values.view(np.uint32)
    high, low = bits >> np.uint32(16), bits & np.uint32(0xffff)
    increment = (low > 0x8000) | ((low == 0x8000) & ((high & np.uint32(1)) != 0))
    rounded = (high + increment.astype(np.uint32)) << np.uint32(16)
    return np.where(np.isnan(values), np.uint32(0x7fc00000), rounded).view(np.float32)


def merge_attention_summary(a, b):
    empty_a = a is None or a[1] == 0
    empty_b = b is None or b[1] == 0
    if empty_a:
        return None if empty_b else b
    if empty_b:
        return a
    peak = max(a[0], b[0])
    x, y = np.exp(a[0] - peak), np.exp(b[0] - peak)
    return peak, x * a[1] + y * b[1], x * a[2] + y * b[2]


def attention_summary(scores, values):
    scores = np.asarray(scores)
    values = np.asarray(values)
    if len(scores) == 0:
        return None
    peak = scores.max()
    if peak == -np.inf:
        return None
    mass = np.exp(scores - peak)
    return peak, mass.sum(), mass @ values


def fwht128_unsigned(x):
    """Normalized unsigned transform on independent 128-channel blocks."""
    require(x.shape[-1] % 128 == 0, "Hadamard width")
    y = x.copy().reshape(-1, 128)
    for step in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(-1, 2, step)
        a, b = z[:, 0].copy(), z[:, 1].copy()
        z[:, 0], z[:, 1] = a + b, a - b
    return (y * np.float32(1 / math.sqrt(128))).reshape(x.shape)


def _reference_index(spec, sliced_plan, witness, rule, policy, cost_profile, *,
                     allow_real_exact_bounded_fp=False):
    require(type(witness) is AlgebraicRewriteWitness and witness.rule_id is rule, "wrong instruction")
    verify_causal_slice_soundness(spec, sliced_plan, sliced_plan.contract, sliced_plan.certificate)
    if policy is None:
        policy = AlgebraicExposurePolicy(stage=2, indexed_loads=True)
    if cost_profile is None:
        cost_profile = cost_profile_from_target()
    index = _build_algebraic_index(spec, sliced_plan)
    verify_algebraic_rewrite_local(
        spec, sliced_plan, policy, cost_profile, witness, _index=index,
        allow_real_exact_bounded_fp=allow_real_exact_bounded_fp,
    )
    return index


def execute_relative_lags(spec, sliced_plan, witness, queries, matrix, *, policy=None, cost_profile=None):
    """Run one certified relative projection in original coordinates for one stream."""
    index = _reference_index(spec, sliced_plan, witness, Rule.RELATIVE_LAGS, policy, cost_profile)
    op = index.ids[witness.before_ops[0]]
    width, heads, tile, _ = witness.dimensions
    require(matrix.shape == index.shapes[op.weights[0]]
            and queries.shape == (index.c.n, heads, matrix.shape[-1]), "relative bindings")
    for lo, hi in runs(index.rows[witness.operand]):
        for i in range(lo, hi):
            end = min(width, aligned(index.c.prefix + i + 1, tile))
            result = _linear(queries[i], matrix[:end]) * dict(op.attrs)["q_scale"]
            yield i, bf16_round_np(result)


def validate_shortlist_static(static, vocab):
    """Check host IDs in their original integer or widened floating domain."""
    require(type(vocab) is int and 0 < vocab <= 2**31, "invalid shortlist vocabulary")
    require(type(static) is np.ndarray and static.ndim == 1
            and static.dtype.kind in "iuf", "invalid static shortlist dtype or shape")
    raw = static
    if raw.dtype.kind == "f":
        raw = raw.astype(np.result_type(raw.dtype, np.float64), copy=False)
        require(np.isfinite(raw).all() and np.all(raw == np.trunc(raw)),
                "expected finite integer static shortlist IDs")
    require(np.all(raw >= 0) and np.all(raw < vocab), "static shortlist ID outside vocabulary")


def execute_shortlist_w8a8(spec, sliced_plan, witness, hidden, codes, scales, static, fifo, *,
                           policy=None, cost_profile=None):
    """Run the indexed W8A8 dot for one stream with the canonical inner loop."""
    index = _reference_index(spec, sliced_plan, witness, Rule.SHORTLIST_DOT, policy, cost_profile)
    op = index.ids[witness.before_ops[0]]
    params = dict(op.attrs)
    static_n, ring_n, vocab = witness.dimensions
    validate_shortlist_static(static, vocab)
    require(params["codec"] == "w8a8" and codes.dtype == np.int8 and scales.shape == (vocab,)
            and codes.shape == index.shapes[op.weights[0]] and static.shape == (static_n,)
            and type(fifo) is np.ndarray and fifo.shape == (ring_n,) and fifo.dtype == np.int32
            and hidden.shape == (index.rows[witness.operand].bit_count(), codes.shape[1]), "head bindings")
    ids = np.concatenate((static.astype(np.int32), np.maximum(fifo, 0) - 1))
    valid = (ids >= 0) & (ids < vocab)
    rows = ids[valid]
    x = fwht128_sign(bf16_round_np(hidden)) if params["rot128"] else hidden
    result = np.full((len(x), len(ids)), -np.inf, np.float32)
    if rows.size:
        dots = _linear(x, (codes[rows], scales[rows]), "w8a8")
        result[:, valid] = bf16_round_np(_cap(dots, params["softcap"]))
    return result, np.where(valid, ids, -1)


_INTERIOR = (("state", "Z"),)
_VIEWS = (Rule.PENDING_VIEW, Rule.INDEX_VIEW, Rule.BROADCAST_VIEW)
_REDUCTIONS = (Rule.SHORTLIST_DOT, Rule.RELATIVE_LAGS, Rule.INDEX_BUDGET, Rule.FINAL_STATE)


def _boundary_observer(observer, training):
    if observer is None:
        return (("accept", "Z"), ("state", "Z")) + ((("training_loss", "Z"),) if training else ())
    require(type(observer) is tuple and all(type(p) is tuple and len(p) == 2 and type(p[0]) is str
            and type(p[1]) in (str, Fidelity) for p in observer), "invalid boundary observer")
    levels = {k: v if type(v) is str else v.kind for k, v in observer}
    require(len(levels) == len(observer) and levels.get("accept") in ("P", "Z")
            and levels.get("state") == "Z" and levels.get("passive", "A") == "A"
            and levels.get("training_loss", "Z") == "Z" and ("training_loss" in levels) == training
            and levels.keys() <= {"accept", "state", "passive", "training_loss"},
            "invalid boundary observer")
    return observer


def _proof_keys(table, terminal):
    keys = tuple((table.template_digests[table.template_ids[i]],
                  terminal if i == table.visit_count - 1 else _INTERIOR)
                 for i in table.representatives)
    require(len(set(keys)) == len(keys) <= 2 * table.template_count, "ambiguous template key")
    for i, key in enumerate(table.key_ids):
        digest, boundary = keys[key]
        require(digest == table.template_digests[table.template_ids[i]]
                and boundary == (terminal if i == table.visit_count - 1 else _INTERIOR),
                "template boundary mismatch")
    return keys


@dataclass(frozen=True, slots=True)
class LiftedWitnessTable:
    """Flat columns. Each row references one compact, certified rewrite."""
    proof_ids: tuple[int, ...]
    operands: tuple[str, ...]
    first_ops: tuple[str, ...]
    last_ops: tuple[str, ...]
    sources: tuple[str, ...]


def _port(ops, address):
    i, j = address
    return ops[i].outputs[j].name if j >= 0 else ops[i].state_reads[~j]


class _NonlocalWitness(Exception):
    """The certified rewrite crosses a visit boundary and needs the full plan."""


def _relocations(ops, rows):
    ids = {o.op_id: i for i, o in enumerate(ops)}
    ports = {t.name: (i, j) for i, o in enumerate(ops) for j, t in enumerate(o.outputs)}
    ports.update((x, (i, ~j)) for i, o in enumerate(ops) for j, x in enumerate(o.state_reads))
    for proof, w in rows:
        refs = [x for x in w.dimensions if type(x) is str]
        require(len(refs) <= 1, "unsupported witness dimensions")
        if w.operand not in ports or any(x not in ports for x in refs) or any(
                k not in ids for k in w.before_ops):
            raise _NonlocalWitness
        yield (proof, ports[w.operand], ids[w.before_ops[0]], ids[w.before_ops[-1]],
               ports[refs[0]] if refs else None)


def _lift_witnesses(q, proofs):
    table, spec = q.table, q.spec
    owners = {o.op_id: key for key, i in enumerate(table.representatives)
              for o in spec.visits[i].ops}
    pre = {o.op_id for o in spec.pre_ops}
    post = {o.op_id for o in spec.post_ops}
    local, first, last = defaultdict(list), [], []
    for j, w in enumerate(proofs):
        receipt = w.cost_gate
        require(w.fidelity is FidelityTier.EXACT_0ULP and not w.envelope and w.slot
                and receipt is not None and receipt.admitted and receipt.operand == w.operand
                and receipt.rule_id is w.rule_id, "unbound exact template witness")
        require(q.contract.mode is ExecutionMode.PREFILL_FOR_DECODE
                or w.rule_id not in (Rule.FINAL_STATE, Rule.WINDOW_RING), "reversible state leak")
        op = w.before_ops[0]
        if op in pre or op in post:
            (first if op in pre else last).append(j)
        else:
            require(op in owners, "unknown template witness owner")
            local[owners[op]].append((j, w))
    moves = [tuple(_relocations(spec.visits[i].ops, local[key]))
             for key, i in enumerate(table.representatives)]
    ids, operands, starts, stops, sources = [], [], [], [], []

    def boundary(indices):
        for j in indices:
            w = proofs[j]
            ids.append(j)
            operands.append(w.operand)
            starts.append(w.before_ops[0])
            stops.append(w.before_ops[-1])
            sources.append(next((x for x in w.dimensions if type(x) is str), ""))

    boundary(first)
    for v, key in zip(spec.visits, table.key_ids, strict=True):
        ops = v.ops
        for j, owner, start, stop, ref in moves[key]:
            ids.append(j)
            operands.append(_port(ops, owner))
            starts.append(ops[start].op_id)
            stops.append(ops[stop].op_id)
            sources.append(_port(ops, ref) if ref else "")
    boundary(last)
    require(len(set(operands)) == len(operands), "duplicate lifted slot ownership")
    _resolve_aliases({operands[i]: sources[i] for i, j in enumerate(ids)
                      if proofs[j].rule_id in _VIEWS})
    return LiftedWitnessTable(tuple(ids), tuple(operands), tuple(starts), tuple(stops), tuple(sources))


def _resolve_aliases(alias):
    for name, target in alias.items():
        if target not in alias:
            continue
        seen = {name}
        while target in alias:
            require(target not in seen, "cyclic lifted alias")
            seen.add(target)
            target = alias[target]
        alias[name] = target
    return alias


_SEAL = token_bytes(32)


def _certificate_digests(certificates):
    require(all(type(c) is AlgebraicExposureCertificate and c.verified is True
                and c.witness_digest == algebraic_certificate_digest(c) for c in certificates),
            "changed template certificate")
    return tuple(c.witness_digest for c in certificates)


def _exposure_seal(q, keys, digests, lifted):
    rows = None if lifted is None else tuple(getattr(lifted, f.name) for f in fields(lifted))
    payload = (q._origin, repr(keys), digests, rows)
    return blake2b(dumps(payload, 2), key=_SEAL, digest_size=32).digest()


@dataclass(frozen=True, slots=True)
class TemplateExposureResult:
    """Compact certificates plus checked, source-addressed witness bindings."""
    quotient: TemplateQuotient
    keys: tuple
    certificates: tuple[AlgebraicExposureCertificate, ...]
    lifted: LiftedWitnessTable | None
    _origin: bytes = field(repr=False, compare=False)

    @property
    def used_fallback(self):
        return self.quotient.used_fallback

    @property
    def table(self):
        return self.quotient.table

    @property
    def witness_count(self):
        proofs = self._proofs()
        return len(self.lifted.proof_ids) if self.lifted is not None else len(proofs)

    def _proofs(self):
        require(type(self.quotient) is TemplateQuotient, "invalid template quotient")
        self.quotient.checked(self.quotient.spec)
        require(type(self._origin) is bytes and type(self.keys) is tuple
                and type(self.certificates) is tuple
                and (self.lifted is None or type(self.lifted) is LiftedWitnessTable)
                and compare_digest(self._origin, _exposure_seal(
                    self.quotient, self.keys, _certificate_digests(self.certificates), self.lifted)),
                "detached template proof")
        return tuple(w for c in self.certificates for w in c.rewrites)

    @property
    def rewrites(self):
        """Materialize full public witnesses only on request."""
        proofs, rows = self._proofs(), self.lifted
        if rows is None:
            return proofs
        result = []
        for i, j in enumerate(rows.proof_ids):
            w, x = proofs[j], rows.operands[i]
            before = (rows.first_ops[i],)
            if len(w.before_ops) == 2:
                before += (rows.last_ops[i],)
            dims = tuple(rows.sources[i] if type(d) is str else d for d in w.dimensions)
            slot = ("state:" if w.rule_id is Rule.WINDOW_RING else "ssa:") + x
            result.append(replace(w, operand=x, before_ops=before, dimensions=dims, slot=slot,
                                  cost_gate=replace(w.cost_gate, operand=x)))
        return tuple(result)

    @property
    def alias(self):
        proofs, rows = self._proofs(), self.lifted
        if rows is None:
            return _resolve_aliases({w.operand: w.dimensions[0 if w.rule_id is Rule.BROADCAST_VIEW else 1]
                                     for w in proofs if w.rule_id in _VIEWS})
        return _resolve_aliases({rows.operands[i]: rows.sources[i]
                                 for i, j in enumerate(rows.proof_ids) if proofs[j].rule_id in _VIEWS})

    @property
    def reduced(self):
        return {w.operand: w.capacity for w in self.rewrites if w.rule_id in _REDUCTIONS}

    @property
    def indexed(self):
        return {w.before_ops[0]: w for w in self.rewrites if w.rule_id in _REDUCTIONS}

    @property
    def rings(self):
        return {w.operand: (w.dimensions[-1], w.capacity) for w in self.rewrites
                if w.rule_id is Rule.WINDOW_RING}


def _full_template_edges(parts):
    """Each repeated step must itself demand all incoming rows, even after contraction."""
    for section, plan in parts:
        if not section.pre_ops:
            continue  # The resumed head has no interior predecessors.
        reads = dict(plan.certificate.reads)
        carry = section.pre_ops[-1].outputs[0].name
        for v in section.visits:
            if not any(reads[o.op_id][j] == plan.contract.all
                       for o in v.ops for j, x in enumerate(o.inputs) if x == carry):
                return False
            carry = v.ops[-1].outputs[0].name
    return True


@_verification_scope
def expose_algebraic_dead_work_templates(
    spec: ModelSpec, contract: ObservableContract | CausalSlicePlan,
    policy: AlgebraicExposurePolicy | None = None, *, cost_profile=None,
    allow_real_exact_bounded_fp=False, observer=None, expected_keys=None,
) -> TemplateExposureResult:
    """Check representatives of a verified decoder. Supplied plans retain full verification."""
    require(type(allow_real_exact_bounded_fp) is bool, "invalid real-exact opt-in flag")
    plan = contract if type(contract) is CausalSlicePlan else None
    c = plan.contract if plan is not None else contract
    policy = AlgebraicExposurePolicy() if policy is None else policy
    profile = cost_profile_from_target() if cost_profile is None else cost_profile
    require(type(c) is ObservableContract and type(policy) is AlgebraicExposurePolicy
            and type(profile) is SiliconCostProfile, "invalid template exposure domain")
    training = c.mode in (ExecutionMode.TRAIN_FWD_BWD, ExecutionMode.EVAL_LOSS_ONLY)
    terminal = _boundary_observer(observer, training)
    # Preserve every observation mask without rendering long bitsets as decimal.
    # The only named root in the compact domain is the terminal commit output.
    scope = tuple(c.mode.value if f.name == "mode" else
                  tuple(m for _, m in getattr(c, f.name)) if f.name in
                  ("safety", "values", "diagnostics", "aliases") else getattr(c, f.name)
                  for f in fields(c))
    domain = dumps((scope, repr(policy), repr(profile), allow_real_exact_bounded_fp), 2)
    reason = "explicit plan or non-exact policy" if (
        plan is not None or allow_real_exact_bounded_fp or policy.max_fidelity is not FidelityTier.EXACT_0ULP
    ) else ""
    # At most one compact attempt followed by one ordinary source pass.
    while True:
        q = quotient_model_for_templates(spec, c, domain=domain, fallback_reason=reason)
        parts = ((spec, plan),) if plan is not None else _slice_quotient(q)
        if not q.used_fallback and not _full_template_edges(parts):
            reason = "partial interior demand"
            continue
        keys = _proof_keys(q.table, terminal)
        require(expected_keys is None or expected_keys == keys, "stale template or observer key")
        certs = tuple(expose_algebraic_dead_work(
            section, sliced, policy, cost_profile=profile,
            allow_real_exact_bounded_fp=allow_real_exact_bounded_fp,
        ) for section, sliced in parts)
        digests = _certificate_digests(certs)
        if q.used_fallback:
            lifted = None
            break
        try:
            lifted = _lift_witnesses(q, tuple(w for cert in certs for w in cert.rewrites))
            break
        except _NonlocalWitness:
            reason = "nonlocal witness"
    return TemplateExposureResult(q, keys, certs, lifted, _exposure_seal(q, keys, digests, lifted))
