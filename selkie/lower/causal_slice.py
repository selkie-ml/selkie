"""Exact causal work and transfer specialization of a finite SSA graph.

Each result is a distinct segment key. A row word encodes a set of original
row IDs, including holes, without enumerating row/segment products. Visits
are already unrolled in ModelSpec, even when their immutable packs are tied.
A single reverse sweep suffices. Never iterate the graph to a fixed point.
"""
from collections import defaultdict
from dataclasses import dataclass, field, fields, replace
from functools import reduce
from hashlib import blake2b, sha256
from itertools import accumulate
from marshal import dumps
from operator import and_, or_
from secrets import compare_digest, token_bytes

from ..autodiff import TrainingOp, build_training_graph
from ..contracts import require
from ..dsl import (CODEC_REGISTRY, CausalOpRecipe, CausalSlicePlan, DemandCertificate, ExecutionMode,
                   HistoryView, ObservableContract, ProjectionRectangle, SeqSpan, WorkWindow)
from ..ir import (DTYPE_BYTES, CommitBinding, ModelSpec, StateSlot, VisitArguments, VisitTemplateTable,
                  WeightSpec, WipeSpan, _index_verified_visits, _refine_visit_keys, _successor_norms,
                  _visit_arguments)
from ..ops import OpKind as K
from ..verifier import certify_causal_slice, derive_commit_bindings, verify_observations
from ..verifier_core import _field_getter, _verification_scope

_CE = TrainingOp.FusedLinearCrossEntropy
_TRAIN = (ExecutionMode.TRAIN_FWD_BWD, ExecutionMode.EVAL_LOSS_ONLY)
_COMMIT = (ExecutionMode.PREFILL_FOR_DECODE, ExecutionMode.PREFILL_CHUNK,
           ExecutionMode.DECODE_STEP, ExecutionMode.SPECULATIVE_VERIFY_TREE)
_OPAQUE = (K.CustomOp, K.DeferredCarrier, K.JoinReduce, K.RegionEpoch)
_RECURRENT = (K.GatedDeltaNet, K.RecurrentCell)
_POINT = (K.Linear, K.RMSNorm, K.RowReduce, K.PositionalEncode, K.CrossBlockMix,
          K.GatedLowRankMix, K.TopKRouter, K.GroupedMoE, K.ElementwiseAct, K.ShortlistGather,
          K.StochasticSelect, K.HyperConnection)


def _union(masks):
    return reduce(or_, masks, 0)


def _past(c, m, width=0):
    """Inclusive causal predecessors. A zero width is an unbounded prefix."""
    if not m:
        return 0
    if c.parents:
        result = 0
        for _ in range(min(c.n, width or c.n)):
            result |= m
            m = _union(1 << p for i, p in enumerate(c.parents) if p >= 0 and m >> i & 1)
            if not m:
                break
        return result
    if not width or width >= m.bit_length():
        return (1 << m.bit_length()) - 1
    # Double the covered lag interval, saturating at the certified width.
    covered = 1
    while covered < width:
        m |= m >> min(covered, width - covered)
        covered *= 2
    return m


def _transfer(op, attrs, d, c, pending=(), max_lag=None):
    """One exact or conservatively widened row footprint per input operand."""
    kind, m = op.op, _union(d)
    count = len(op.inputs)
    if kind is K.TreeVerifyCommit:
        return (m,) + (m | _union(pending),) * 4 + tuple(pending)
    if kind is _CE:
        aux = any(x != "byte_features" for x in op.inputs[2:])
        return (m,) + tuple(c.all if m or aux and x != "byte_features" else 0
                            for x in op.inputs[1:])
    if not m:
        return (0,) * count
    if kind in _OPAQUE or attrs.get("lpt") or attrs.get("fused_conv"):
        return (c.all,) * count
    if kind in _POINT:
        # All feature and lane axes are intact, including rotation groups,
        # deferred peaks, mixed carriers and the entire vocabulary dot.
        return (m,) * count
    if kind is K.EmbeddingLookup:
        return (_past(c, m) if len(op.weights) > 1 else m,)
    if kind in _RECURRENT:
        return (_past(c, m),) * count
    if kind is K.CausalConv:
        lag = max_lag if attrs["dynamic_taps"] else (attrs["taps"] - 1) * attrs.get("dilation", 1)
        return (_past(c, m, 0 if lag is None else lag + 1),) + (m,) * (count - 1)
    if kind is K.KVQuantCommit:
        return (*d, *((m,) * (count - 2)))
    if kind is K.GQAAttention:
        history = _past(c, m, attrs["window"])
        return (m, history, history) + (m,) * (count - 3)
    if kind is K.SparseIndexerAttention:
        q, k, v, block, raw = d
        prefix = _past(c, q)
        index = raw | prefix | _past(c, block, attrs["block_size"])
        return (q, prefix | k, prefix | v, q, index, m, m, m)
    raise ValueError("missing causal transfer rule")


def _commit_rows(slot, c):
    if c.mode not in _COMMIT:
        return 0
    if c.parents:
        # There is no trusted exclusion proof for any candidate.
        return c.all
    if slot.kind in ("conv_hist", "ring_fifo", "index_raw"):
        return c.tail(slot.shape[1])
    if slot.commit_rule in ("overwrite", "advance_length"):
        return c.tail(1)
    return c.all


def _writes(op, attrs, d, c, weights, coupled, locked_vocab):
    if not (m := _union(d)):
        return d
    if (op.op in _OPAQUE or op.op_id in coupled or attrs.get("lpt") or attrs.get("fused_conv")):
        return (c.all,) * len(d)
    if op.op in _RECURRENT:
        return (_past(c, m),) * len(d)
    if op.op is K.Linear and len(d) > 1:
        weight = weights[op.weights[0]]
        alignment = max(c.channel_align, CODEC_REGISTRY[attrs["codec"]].row_align)
        if (c.unproved_panels or weight.repack_role == "lm_head" or len(weight.shape) != 2
                or sum(attrs["segments"]) == locked_vocab):
            return (m,) * len(d)
        # Aligned boundaries disconnect the segment/block incidence graph.
        # Components depend on geometry alone, never on the requested rows.
        closed = []
        for stop, off in enumerate(accumulate(attrs["segments"]), 1):
            if off % alignment == 0 or stop == len(d):
                start = len(closed)
                closed.extend([_union(d[start:stop])] * (stop - start))
        return tuple(closed)
    return d


def _training_roots(tape, c, live):
    """Close the requested canonical weight writers over cotangent producers.

    Keep the ordered trunk VJPs at their canonical width. Only the fused
    output Linear has a proven sparse dY domain. Its weight adjoint saves
    X on exactly those rows, independently of other uses of X.
    """
    head = tape.forward_ops[-1]
    if c.mode == ExecutionMode.EVAL_LOSS_ONLY:
        return (), (), (), ()
    wanted = None if c.trainable is None else set(c.trainable)
    roots = tuple(w.name for w in tape.canonical_weights if wanted is None or w.name in wanted)
    # In the empty CE domain only auxiliary cotangents can reach the trunk.
    # Eliminate zero edges before tracing requested writers, including ties.
    reachable = {"d.loss"} if c.active or tape.loss.aux_losses else set()
    candidates, targets = [], set()
    for b in tape.backward_ops:
        if reachable.isdisjoint(b.grad_inputs):
            continue
        candidates.append(b)
        if b.op is _CE and not c.active:
            reachable.update(g for g in b.grad_outputs
                             if g not in ("d." + head.inputs[0], "d.byte_features"))
        else:
            reachable.update(b.grad_outputs)
            targets.update(t.canonical_weight for t in b.grad_weights)
    zeros = tuple(name for name in roots if name not in targets)
    targets.intersection_update(roots)
    gradients, active = set(), set()
    for b in reversed(candidates):
        if ((b.op is not _CE or c.active) and any(t.canonical_weight in targets for t in b.grad_weights)
                or any(x in gradients for x in b.grad_outputs)):
            active.add(b.fwd_op_id)
            gradients.update(b.grad_inputs)
    saved = defaultdict(int)
    for b in tape.backward_ops:
        if b.fwd_op_id in active:
            for x in b.saved:
                if b.op is _CE and not c.active and x in (head.inputs[0], "byte_features"):
                    continue
                saved[x] |= c.active if b.op is _CE and x == head.inputs[0] else c.all
                live[x] |= saved[x]
    for op in tape.forward_ops:
        if op.op_id in active and op.op is not _CE:
            for t in op.outputs:
                if t.name != head.inputs[0]:
                    live[t.name] = c.all
    return tuple(saved.items()), tuple(b.fwd_op_id for b in tape.backward_ops
                                       if b.fwd_op_id in active), roots, zeros


def _infer(spec, c, bindings, ops, tape=None, forward=None):
    training = c.mode in _TRAIN
    weights = {w.name: w for p in spec.weight_packs for w in p.weights}
    tensors = {t.name: t for op in ops for t in op.outputs}
    slots = {s.name: s for s in spec.state_slots}
    by_slot = {b.slot: b for b in bindings}
    commits = {b.slot: _commit_rows(slots[b.slot], c) for b in bindings}
    pending = tuple(commits[b.slot] for b in bindings for _ in b.values)
    live = dict(forward.rows) if forward else dict.fromkeys(tensors, c.all if c.full else 0)
    saved, vjp, roots, edges, zeros = (), (), (), (), ()
    loss = ops[-1].outputs[0].name if training else None
    checks = c.safety
    if c.finite_scope == "all":
        checks += tuple((t.name, 1 if t.name == loss else c.all) for op in ops
                        for t in op.outputs if t.dtype.startswith(("f", "bf")))
    if training:
        live[loss] = c.active
        edges = tuple((op.op_id, op.inputs, tuple(t.name for t in op.outputs)) for op in ops)
        if tape:
            saved, vjp, roots, zeros = _training_roots(tape, c, live)
    else:
        select = next((op for op in ops if op.op is K.StochasticSelect), None)
        if c.mode in (ExecutionMode.DECODE_STEP, ExecutionMode.SPECULATIVE_VERIFY_TREE):
            live[ops[-1].outputs[0].name] = c.all
        if select and (c.mode != ExecutionMode.PREFILL_CHUNK or c.final):
            for x in select.inputs:
                live[x] |= c.all if c.parents or c.mode == ExecutionMode.DECODE_STEP else c.tail(c.last)
    for name, mask in checks + c.values + c.diagnostics + c.aliases:
        if name != loss:
            live[name] |= mask
    reads, hidden, effects = {}, {}, {}
    lags, coupled = dict(c.max_lags), set(c.coupled)
    locked_vocab = spec.vocab if any(op.op is K.TreeVerifyCommit and dict(op.attrs)["coupled"]
                                     for op in ops) else None
    # A whole-group route ordering also fixes the consumer's reduction
    # participants. Otherwise a sliced expert could still reorder atomics.
    coupled_routes = {t.name for op in ops
                      if op.op is K.TopKRouter
                      and (op.op_id in coupled or dict(op.attrs).get("lpt"))
                      for t in op.outputs}
    coupled.update(op.op_id for op in ops
                   if op.op is K.GroupedMoE and coupled_routes.intersection(op.inputs))
    for op in reversed(ops):
        k, a = op.op_id, dict(op.attrs)
        if op.op is K.RegionEpoch and not a["disjoint_effects"]:
            for t in op.outputs:
                live[t.name] = c.all
        d = _writes(op, a, tuple(live[t.name] for t in op.outputs), c, weights, coupled, locked_vocab)
        for t, m in zip(op.outputs, d, strict=True):
            live[t.name] = m
        effects[k] = _union(d)
        if op.op is K.TreeVerifyCommit:
            effects[k] |= _union(commits.values())
        reads[k] = _transfer(op, a, d, c, pending, lags.get(k))
        if op.op is _CE and not c.active:
            effects[k] = _union(reads[k])
        for x, m in zip(op.inputs, reads[k], strict=True):
            if x in tensors:
                live[x] |= m
    return DemandCertificate(tuple(live.items()), tuple(reads.items()), tuple(commits.items()),
                             tuple(hidden.items()), tuple(effects.items()), checks,
                             saved, vjp, roots, edges,
                             sha256(repr(tape).encode()).hexdigest() if tape else "", zeros,
                             bool(tape and not c.active and not tape.loss.aux_losses))


def _solve(spec, contract, registry):
    if type(contract) is not ObservableContract or contract.mode not in _TRAIN:
        bindings, _ = verify_observations(spec, contract, registry=registry)
        return _infer(spec, contract, bindings, spec.ops), None
    bindings, forward_ops = verify_observations(spec, contract, _forward_only=True, registry=registry)
    # Derive the forward cone before AD. Build the canonical tape unchanged
    # so that all distinct accumulation edges and detached operands survive.
    # The joint pass can only add obligations to the forward certificate.
    forward = _infer(spec, contract, bindings, forward_ops)
    tape = build_training_graph(spec, batch_size=contract.streams, seq_len=contract.n, registry=registry)
    require(tape.forward_ops == forward_ops, "forward graph changed during differentiation")
    require(contract.trainable is None
            or set(contract.trainable) <= {w.name for w in tape.canonical_weights},
            "unknown canonical gradient root")
    return _infer(spec, contract, bindings, forward_ops, tape, forward), tape


def infer_causal_demands(spec: ModelSpec, contract: ObservableContract, *, registry=None) -> DemandCertificate:
    return _solve(spec, contract, registry)[0]


def _rectangles(op, masks, mode):
    widths = dict(op.attrs)["segments"]
    if len(masks) == 1:
        return (ProjectionRectangle(op.op_id, masks[0], 0, sum(widths)),)
    panels = []
    common = reduce(and_, masks) if mode == "row_first" else 0
    if common:
        panels.append(ProjectionRectangle(op.op_id, common, 0, sum(widths)))
    offset = 0
    for mask, width in zip(masks, widths, strict=True):
        rows = mask & ~common
        if rows:
            start = offset
            if panels and panels[-1].mask == rows and panels[-1].col_off + panels[-1].col_w == start:
                start = panels.pop().col_off
            panels.append(ProjectionRectangle(op.op_id, rows, start, offset + width - start))
        offset += width
    return tuple(panels)


def _history(spec, c):
    if not c.prefix_ro:
        return ()
    cap = spec.max_len
    return tuple(HistoryView(s.name, c.prefix, cap, min(s.shape[2], c.prefix),
                             min(s.shape[2], cap - c.prefix) if c.compact else s.shape[2], s.shape[0])
                 for s in spec.state_slots if s.kind in ("kv_linear", "kv_ring"))


def refine_suffix_kv_layout(spec: ModelSpec, contract: ObservableContract, *, registry=None) -> tuple[HistoryView, ...]:
    """Validate the immutable prefix and return the private ring map for each slot."""
    verify_observations(spec, contract, registry=registry)
    return _history(spec, contract)


def _storage(t, op, mask, c, training):
    """Keep original row IDs and feature strides, including holes and padding.

    The source verification width is a template. Extend its row axis for a
    longer prompt, enlarging the aligned stream stride when necessary.
    """
    unit = DTYPE_BYTES[t.dtype]
    matrix = op.op is K.Linear and len(t.shape) == 2
    if matrix or not t.shape or (training and t.name == "byte_features"):
        span = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.strides, strict=True))
        return unit * span, 1
    shape = (mask.bit_length(), *t.shape[2:])
    span = 1 + sum((n - 1) * s for n, s in zip(shape, t.strides[1:], strict=True))
    if c.streams > 1:
        span = max(span, t.strides[0])
    return unit * span, c.streams


def _rewrite(spec, c, cert, tape, mode):
    ops = tape.forward_ops if tape else spec.ops
    rows, reads, effects = dict(cert.rows), dict(cert.reads), dict(cert.effects)
    history = _history(spec, c)
    lengths = {v.slot: v.private_length for v in history}
    windows, rectangles, transfers, barriers, recipes = [], [], [], [], []
    shapes = {w.name: w.shape for pack in spec.weight_packs for w in pack.weights}
    state_reads, weights, episode, round_wipe = [], [], [], []
    indirect = defaultdict(list)
    for (k, x), m in cert.hidden:
        if m:
            indirect[k].append((x, m))

    def allocate(name, stride, streams, temp):
        size = ((stride + 63) // 64) * 64 * streams
        wipe = WipeSpan(name, 0, size)
        episode.append(wipe)
        if temp:
            round_wipe.append(wipe)

    touched = {name for o in ops if o.op is K.RecurrentCell and effects[o.op_id]
               for name in (*o.state_reads, *o.state_writes)}
    for slot in spec.state_slots:
        if tape or c.mode not in _COMMIT and slot.name not in touched:
            continue
        size = slot.nbytes // slot.shape[0]
        if slot.name in lengths:
            size = size // slot.shape[2] * lengths[slot.name]
        allocate("state:" + slot.name, size, slot.shape[0], slot.lifetime == "round_temp")

    for op in ops:
        k = op.op_id
        m = effects[k]
        if op.op is _CE and not c.active:
            # The empty reduction still publishes one initialized scalar.
            allocate("ssa:loss", DTYPE_BYTES[op.outputs[0].dtype], 1, True)
        if not m:
            continue
        windows.append(WorkWindow(k, (m & -m).bit_length() - 1, m.bit_length(), m,
                                  c.prefix, parents=c.parents))
        widths = ()
        if op.op is K.Linear:
            rectangles.extend(_rectangles(op, [rows[t.name] for t in op.outputs], mode))
            # A bias (and any following byte transform) isn't a segment.
            matrices = []
            for weight in op.weights:
                shape = shapes[weight]
                if len(shape) != 2:
                    break
                matrices.append(shape[0])
            widths = tuple(matrices)
        ranks = tuple(range(dict(op.attrs)["K"])) if op.op is K.GroupedMoE else ()
        source = op.inputs[0] if op.op is K.Linear else ""
        recipes.append(CausalOpRecipe(op, reads[k], ranks, source, widths))
        if op.op is not _CE or c.active:
            for weight in op.weights:
                weights.append((k, weight))
        if not tape and (c.prefix or c.parents or op.op is K.RecurrentCell):
            state_reads.extend((k, x) for x in op.state_reads)
        for t in op.outputs:
            if mask := rows[t.name]:
                allocate("ssa:" + t.name, *_storage(t, op, mask, c, tape), True)
        for i, mask in enumerate(reads[k]):
            if mask:
                edge = (k, i)
                transfers.append((edge, mask))
                if op.inputs[i] in rows:
                    barriers.append(edge)
        for x, mask in indirect.get(k, ()):
            transfers.append(((k, x), mask))
            barriers.append((k, x))
    allocations = tuple((w.allocation, w.stop) for w in episode)
    episode = tuple(episode)
    return CausalSlicePlan(c, cert, tuple(windows), tuple(rectangles), tuple(transfers),
                           tuple(barriers), tuple(state_reads), tuple(weights), allocations,
                           tuple(round_wipe), episode, episode, history, mode,
                           recipes=tuple(recipes), training_graph=tape)


@_verification_scope
def specialize_causal_slice(spec: ModelSpec, contract: ObservableContract, *,
                            split_mode="channel_first", registry=None) -> CausalSlicePlan:
    require(type(split_mode) is str and split_mode in ("channel_first", "row_first"),
            "invalid projection schedule")
    cert, tape = _solve(spec, contract, registry)
    return certify_causal_slice(spec, _rewrite(spec, contract, cert, tape, split_mode), registry=registry)


def specialize_training_causal_slice(spec: ModelSpec, contract: ObservableContract, *,
                                     split_mode="channel_first", registry=None) -> CausalSlicePlan:
    require(type(contract) is ObservableContract and contract.mode in _TRAIN,
            "training or loss-only contract required")
    return specialize_causal_slice(spec, contract, split_mode=split_mode, registry=registry)


_SEAL = token_bytes(32)


def _columns(record):
    return tuple(getattr(record, f.name) for f in fields(record))


def _model_stamp(spec):
    """Stream exact source fields in bounded chunks, including names and port order."""
    # Resolve the three repeated slotted layouts anew for every seal check.
    # For substituted records preserve the original per-instance field lookup.
    def reader(cls):
        get = _field_getter(tuple(f.name for f in fields(cls)))
        return lambda obj: get(obj) if type(obj) is cls else _columns(obj)

    weight, slot, binding = map(reader, (WeightSpec, StateSlot, CommitBinding))
    h = blake2b(key=_SEAL, digest_size=32)
    h.update(dumps((spec.name, spec.schema_version, spec.vocab, spec.d_model, spec.max_batch,
                    spec.max_len, spec.max_verify_m, repr(spec.contract)), 2))
    for p in spec.weight_packs:
        h.update(dumps((p.pack_id, p.scope, p.layout_tag, tuple(map(weight, p.weights))), 2))
    for s in spec.state_slots:
        h.update(dumps(slot(s), 2))
    for b in spec.commit_bindings:
        h.update(dumps(binding(b), 2))

    def operations(ops):
        h.update(dumps(tuple((op.op_id, op.op.value, op.inputs, op.weights, op.order.value,
                              op.state_reads, op.state_writes, op.attrs,
                              tuple((t.name, t.shape, t.strides, t.dtype, t.layout, t.space)
                                    for t in op.outputs)) for op in ops), 2))

    operations(spec.pre_ops)
    for v in spec.visits:
        h.update(dumps((v.visit_id, v.shared_pack_id, v.visit_pack_id, v.state_reads,
                        v.state_writes, v.sibling_epochs), 2))
        operations(v.ops)
    operations(spec.post_ops)
    return h.digest()


def _quotient_seal(spec, compact, table, contract, visit_args=()):
    source = _model_stamp(spec)
    target = source if compact is spec else _model_stamp(compact)
    scope = None if contract is None else (contract.mode.value, *_columns(contract)[1:])
    return blake2b(dumps((source, target, _columns(table), scope,
                          tuple(map(_columns, visit_args))), 2),
                   key=_SEAL, digest_size=32).digest()


@dataclass(frozen=True, slots=True)
class TemplateQuotient:
    """Analysis only. The source remains the execution graph."""
    spec: ModelSpec
    compact: ModelSpec
    table: VisitTemplateTable
    contract: ObservableContract | None
    _origin: bytes = field(repr=False, compare=False)
    visit_args: tuple[VisitArguments, ...] = ()

    @property
    def used_fallback(self):
        return self.table.used_fallback

    def checked(self, spec, contract=None):
        require(spec is self.spec and (contract is None or contract == self.contract)
                and type(self._origin) is bytes and type(self.table) is VisitTemplateTable
                and type(self.visit_args) is tuple and all(type(a) is VisitArguments for a in self.visit_args)
                and type(self.compact) is ModelSpec and compare_digest(self._origin,
                    _quotient_seal(self.spec, self.compact, self.table, self.contract, self.visit_args)),
                "detached template quotient")
        return self


def _template_domain(spec, contract):
    if contract is None:
        return True
    c = contract
    return (c.mode in _COMMIT and not c.parents and c.streams == 1 and bool(spec.post_ops)
            and c.mode is not ExecutionMode.SPECULATIVE_VERIFY_TREE
            and (c.n <= spec.max_verify_m or c.mode is ExecutionMode.PREFILL_FOR_DECODE)
            and not (c.coupled or c.max_lags or c.local_scan)
            and all(name == spec.post_ops[-1].outputs[0].name for name, _ in c.roots))


def _contract_visits(spec, table):
    """Reconnect carry and mix history. Preserve only representative state owners."""
    if table.key_count == table.visit_count:
        return spec
    keep = set(table.representatives)
    visits, dropped, packs, last_by_pack = [], set(), set(), {}
    history = [spec.pre_ops[-1].outputs[0].name]
    carry = history[0]
    for i, visit in enumerate(spec.visits):
        out = visit.ops[-1].outputs[0].name
        if i in keep:
            ops = []
            for op in visit.ops:
                if op.op is K.CrossBlockMix:
                    inputs = tuple(history[-len(op.inputs):])
                elif op.op is K.GatedLowRankMix:
                    if last_by_pack.get(visit.shared_pack_id) != op.inputs[-1]:
                        return None
                    inputs = op.inputs
                else:
                    inputs = tuple(history[-1] if x == carry else x for x in op.inputs)
                ops.append(op if inputs == op.inputs else replace(op, inputs=inputs))
            visits.append(replace(visit, ops=tuple(ops)))
            history.append(out)
            last_by_pack[visit.shared_pack_id] = out
            packs.update((visit.shared_pack_id, visit.visit_pack_id))
        else:
            dropped.update(visit.state_reads)
        carry = out
    slots = tuple(s for s in spec.state_slots if s.name not in dropped)
    # Pack retention is atomic. A tie on any member can require another pack.
    owners = {w.name: p.pack_id for p in spec.weight_packs for w in p.weights}
    by_id = {p.pack_id: p for p in spec.weight_packs}
    packs.discard(None)
    packs.update(p.pack_id for p in spec.weight_packs if p.scope == "head_embed")
    for ops in (spec.pre_ops, spec.post_ops, *(v.ops for v in visits)):
        packs.update(owners[name] for op in ops for name in op.weights)
    pending = list(packs)
    while pending:
        for w in by_id[pending.pop()].weights:
            if w.tied_to is not None and owners[w.tied_to] not in packs:
                packs.add(owners[w.tied_to])
                pending.append(owners[w.tied_to])
    weights = tuple(p for p in spec.weight_packs if p.pack_id in packs)
    commits = tuple(b for b in spec.commit_bindings if b.slot not in dropped)
    if any(o.op is K.StochasticSelect for o in visits[-1].ops):
        prev = spec.visits[-2].ops[-1]
        kept = visits[-2].ops[-1]
        commits = tuple(replace(b, producer=kept.op_id, values=(history[-2],))
                        if b.values == (prev.outputs[0].name,) else b for b in commits)
    end = spec.post_ops[-1]
    end = replace(end, inputs=(*end.inputs[:5], *(x for b in commits for x in b.values)),
                  state_writes=tuple(b.slot for b in commits))
    return replace(spec, visits=tuple(visits), state_slots=slots, weight_packs=weights,
                   commit_bindings=commits, post_ops=(*spec.post_ops[:-1], end))


def quotient_model_for_templates(spec: ModelSpec, contract=None, *, domain=b"", fallback_reason="",
                                 allow_pack_closure=False):
    """Verify before discarding anything, even when explicit bindings were supplied."""
    return _verified_quotient(spec, derive_commit_bindings(spec), contract, domain=domain,
                              fallback_reason=fallback_reason, allow_pack_closure=allow_pack_closure)


def _verified_quotient(spec, bindings, contract, *, domain=b"", fallback_reason="",
                       allow_pack_closure=False, table=None):
    compact = spec
    source = spec if spec.commit_bindings else replace(spec, commit_bindings=bindings)
    args = _visit_arguments(source, contract) if allow_pack_closure else ()
    # Fusion preserves local observations as exports. Slice proofs still require
    # the stricter terminal-only observation domain.
    scope = (replace(contract, safety=(), values=(), diagnostics=(), aliases=())
             if allow_pack_closure and contract is not None else contract)
    if fallback_reason or not _template_domain(spec, scope):
        table = VisitTemplateTable(len(spec.visits), fallback_reason=fallback_reason or "observation")
    else:
        if table is None:
            table = _index_verified_visits(source, domain)
        if allow_pack_closure and not table.used_fallback:
            table = _refine_visit_keys(source, table, args)
        if not table.used_fallback:
            compact = _contract_visits(source, table)
            if compact is None:
                compact = spec
                table = VisitTemplateTable(len(spec.visits), fallback_reason="nonlocal mix producer")
            elif args and compact is not source:
                # Reconnecting a carry must preserve its type and every
                # downstream condition consulted by the optional norm tail.
                ports = _visit_arguments(compact, contract)
                for j, i in enumerate(sorted(table.representatives)):
                    before = tuple(p[1:] or p for p in args[i].in_ports)
                    after = tuple(p[1:] or p for p in ports[j].in_ports)
                    if (before != after or ports[j].escape_mask != args[i].escape_mask
                            or ports[j].commit_mask != args[i].commit_mask
                            or dumps(_successor_norms(source, i), 2) != dumps(_successor_norms(compact, j), 2)):
                        compact = spec
                        table = VisitTemplateTable(len(spec.visits), fallback_reason="changed boundary")
                        break
    return TemplateQuotient(spec, compact, table, contract,
                            _quotient_seal(spec, compact, table, contract, args), args)


def _template_regions(spec, contract):
    """A two-head decoder has one score observation on each side of selection."""
    if not spec.visits or contract.mode in _TRAIN:
        return ((spec, contract),)
    last = spec.visits[-1]
    cuts = [i for i, op in enumerate(last.ops) if op.op is K.StochasticSelect]
    if not cuts:
        return ((spec, contract),)
    require(len(cuts) == 1 and len(last.ops[0].inputs) == 1, "ambiguous decoder boundary")
    head, body = last.ops[:cuts[0]+1], last.ops[cuts[0]+1:]
    hidden, token = head[0].inputs[0], head[-1].outputs[0].name
    ports = {hidden: "features", token: "tokens"}
    sink = spec.post_ops[-1]
    require(sink.op is K.TreeVerifyCommit and set(ports) <= {x for op in body for x in op.inputs},
            "missing decoder continuation")
    bindings = spec.commit_bindings or derive_commit_bindings(spec)

    def section(visits, pre, post, slots, choice):
        live = tuple(b for b in bindings if b.slot in slots)
        end = replace(sink, inputs=(choice, *sink.inputs[1:5], *(x for b in live for x in b.values)),
                      state_writes=tuple(b.slot for b in live))
        part = replace(spec, visits=visits, pre_ops=pre, post_ops=(*post, end),
                       state_slots=tuple(s for s in spec.state_slots if s.name in slots),
                       commit_bindings=())
        return replace(part, commit_bindings=derive_commit_bindings(part))

    suffix = set(last.state_reads)
    before = section(spec.visits[:-1], spec.pre_ops, head,
                     {s.name for s in spec.state_slots} - suffix, token)
    resumed = tuple(replace(o, inputs=tuple(ports.get(x, x) for x in o.inputs)) for o in body)
    # If the caller publishes the first decision, its SSA value belongs to
    # the first proof. The continuation needs its own local score observation.
    choice = sink.inputs[0]
    if choice == token:
        selectors = [o.outputs[0].name for o in spec.post_ops if o.op is K.StochasticSelect]
        require(len(selectors) == 1, "ambiguous continuation decision")
        choice = selectors[0]
    after = section((replace(last, ops=resumed),), (), spec.post_ops[:-1], suffix, choice)
    roots = ((token, contract.all), (hidden, contract.all))
    return ((before, replace(contract, values=contract.values + roots)), (after, contract))


@_verification_scope
def specialize_causal_slice_templates(spec, contract, *, quotient=None, split_mode="channel_first"):
    """Return (proof domain, certified plan) pairs. No compact plan executes on the source."""
    require(quotient is None or type(quotient) is TemplateQuotient, "invalid template quotient")
    q = quotient_model_for_templates(spec, contract) if quotient is None else quotient.checked(spec, contract)
    return _slice_quotient(q, split_mode)


def _slice_quotient(q, split_mode="channel_first"):
    """Internal continuation of quotient construction or seal verification."""
    spec, contract = q.spec, q.contract
    if q.used_fallback:
        return ((spec, specialize_causal_slice(spec, contract, split_mode=split_mode)),)
    return tuple((part, specialize_causal_slice(part, c, split_mode=split_mode))
                 for part, c in _template_regions(q.compact, contract))
