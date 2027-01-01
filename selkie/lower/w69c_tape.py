"""External bounded programs. No changes to CoreIR or ExecutionPlan identity."""
from dataclasses import dataclass, replace
from hashlib import sha256

from selkie.ir import AccessMode
from selkie.representation_contracts import (
    ControlCarrier, resolve_cache_policy, valid_cta_tape, ExecOffer, LayoutOffer, RepresentationDemand, RepresentationPlan,
    TAPE_ABI_VERSION, TAPE_MAX_BYTES, TAPE_MAX_OPS, TAPE_OP_BYTES,
    TapeOp, TapeOpcode as Op, digest_json, f1b_tape_checksum, fnv1a_u32_words,
    pack_flat_tape, unpack_flat_tape, validate_representation_plan, validate_tape_program,
)
from .execution_ir import BarrierKind, LaunchNode, StorageClass
from .execution_plan import ExecutionPlan, _plan_backing, verify_execution_plan, with_cache_policy


@dataclass(frozen=True, slots=True)
class LoopPlan:
    tape: bytes
    n_ops: int
    phases: tuple[ExecutionPlan, ...]
    header_pc: int
    latch_pc: int
    max_iters: int
    control_slot: int
    journal_slot: int
    result_slot: int
    binding_digest: str
    # Entry i supplies predicate i+1, sampled after the indicated instruction.
    predicate_producers: tuple[int, ...] = ()
    abi: int = TAPE_ABI_VERSION
    step_outcome_producer: str | None = None

    @property
    def fuel(self):
        return self.n_ops * (self.max_iters + 1)


@dataclass(frozen=True, slots=True)
class DeviceLoopPlan:
    plan: LoopPlan
    carrier: ControlCarrier
    fingerprint: str
    tape_digest: str
    plan_digest: str
    cache_policy: str = "default"
    step_outcome: tuple[str, int] | None = None


_FORWARD = {Op.JUMP, Op.SKIP_IF, Op.BR_TRUE, Op.EXIT_IF}
_PHASES = {Op.RUN, Op.PROPOSE, Op.VERIFY, Op.COMMIT, Op.REPAIR}
_ARITH = {Op.GEMV, Op.NORM, Op.RESCUE}
_JOURNAL = {Op.PROPOSE: (0, 1), Op.VERIFY: (1, 2), Op.COMMIT: (2, 3), Op.REPAIR: (3, 0)}


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _resources(plan, profile):
    slots = (plan.control_slot, plan.journal_slot, plan.result_slot)
    _check(all(type(s) is int and 0 <= s < 2**32 for s in slots) and len(set(slots)) == 3,
           "expected distinct private slots")
    _check(type(plan.phases) is tuple and type(plan.binding_digest) is str and plan.binding_digest,
           "missing binding identity")
    if not plan.phases:
        # Self-contained probe owns exactly these three zeroed, disjoint buffers.
        _check(slots == (0, 1, 2), "unknown probe slot")
        return
    first = plan.phases[0]
    for phase in plan.phases:
        verify_execution_plan(phase, profile=profile)
        _check(phase.slots == first.slots and phase.bucket_m == first.bucket_m
               and phase.rcb_slot == first.rcb_slot and phase.out_slot == first.out_slot
               and phase.out_slot not in (plan.control_slot, plan.journal_slot)
               and phase.ltw_slab_slot == -1 and not _plan_backing(phase),
               "incompatible phase allocations, alias or LTW")
        for i in slots:
            _check(i < len(phase.slots) and i != phase.rcb_slot and i in phase.wipe_slots,
                   "invalid private slot")
            s = phase.slots[i]
            _check(s.storage in (StorageClass.CTRL_IO, StorageClass.SCRATCH_TEMP,
                                 StorageClass.EPISODE_RW) and s.wipe_on_exit is True
                   and s.align >= 128 and s.nbytes >= 4 and s.nbytes % 4 == 0,
                   "expected writable aligned wiped loop storage")
        for e in phase.epochs:
            _check(not e.concurrent and not e.partition_proofs
                   and e.pre_barrier != BarrierKind.PDL_OVERLAP, "concurrent loop phase")
            for op in e.ops:
                _check(type(op) is LaunchNode and not op.pdl_overlap and op.conditional is None
                       and op.work_window is None, "expected serial non-nested loop launch")
                _check(all(b.slot_id != plan.result_slot and
                           (b.slot_id not in (phase.rcb_slot, plan.control_slot)
                            or b.access == AccessMode.READ)
                           for b in op.bindings), "phase aliases result or mutates control/seed")


def _phase_scratch_io(phase, journal_slot):
    """Return (read_before_write_scratch, written_scratch, writes_committed)."""
    written, needed = set(), set()
    writes_committed = False
    for e in phase.epochs:
        for op in e.ops:
            for b in op.bindings:
                slot = phase.slots[b.slot_id]
                if b.access != AccessMode.WRITE and slot.storage == StorageClass.SCRATCH_TEMP:
                    if b.slot_id != journal_slot and b.slot_id not in written:
                        needed.add(b.slot_id)
                if b.access != AccessMode.READ:
                    if slot.storage == StorageClass.SCRATCH_TEMP:
                        written.add(b.slot_id)
                    if slot.storage == StorageClass.EPISODE_RW or b.slot_id == phase.out_slot:
                        writes_committed = True
    return frozenset(needed), frozenset(written), writes_committed


def verify_loop_plan(plan: LoopPlan, *, profile=None) -> None:
    _check(type(plan) is LoopPlan and type(plan.tape) is bytes and len(plan.tape) == TAPE_MAX_BYTES
           and type(plan.abi) is int and plan.abi == TAPE_ABI_VERSION, "invalid tape ABI")
    _check(type(plan.n_ops) is int and 1 <= plan.n_ops <= TAPE_MAX_OPS
           and plan.n_ops * TAPE_OP_BYTES <= TAPE_MAX_BYTES and type(plan.max_iters) is int
           and 0 < plan.max_iters and plan.fuel < 2**64, "invalid bound or fuel overflow")
    ops = unpack_flat_tape(plan.tape, n_ops=plan.n_ops)
    validate_tape_program(ops, max_iters=plan.max_iters)
    _resources(plan, profile)
    h, l = plan.header_pc, plan.latch_pc
    back = [i for i, op in enumerate(ops) if op.code == Op.BRANCH_BACK]
    _check(type(h) is type(l) is int and (
        (back == [l] and 0 <= h < l and ops[l].target == h)
        or (not back and (h, l) == (-1, -1))), "invalid loop header or latch")
    producers = plan.predicate_producers
    _check(type(producers) is tuple and len(producers) <= 32 and all(
        type(i) is int and 0 <= i < len(ops) and ops[i].code in _ARITH | _PHASES
        for i in producers), "invalid predicate table")

    # Remove the unique latch edge. The remaining DAG admits a single forward
    # pass. Intersect defined predicates and initialized scratch; require identical journal state.
    phase_io = tuple(_phase_scratch_io(phase, plan.journal_slot) for phase in plan.phases)
    incoming = {0: (0, frozenset(), frozenset())}
    for pc, op in enumerate(ops):
        _check(pc in incoming, "unreachable instruction")
        journal, defined, init_scratch = incoming[pc]
        code = Op(op.code)
        if pc == h or pc == l or code == Op.HALT:
            _check(not journal, "unfinished journal at loop boundary")
        _check(not op.limit or code == Op.BRANCH_BACK, "unused limit")
        _check(not op.target or code in _FORWARD | {Op.BRANCH_BACK}, "unused target")
        _check(not op.pred or (code in {Op.SKIP_IF, Op.BR_TRUE, Op.EXIT_IF}
                               and op.pred in defined), "undefined predicate")
        _check((not op.phase or code in _PHASES | _ARITH)
               and (op.phase < len(plan.phases) if plan.phases else op.phase == 0),
               "invalid phase")
        if plan.phases and code in _PHASES:
            needed_s, written_s, writes_committed = phase_io[op.phase]
            _check(needed_s <= init_scratch, "phase reads uninitialized scratch across branch")
            if code in (Op.PROPOSE, Op.VERIFY):
                _check(not writes_committed, "PROPOSE/VERIFY phase mutates committed state")
            init_scratch = init_scratch | written_s
        if code in _JOURNAL:
            before, journal = _JOURNAL[code]
            _check(incoming[pc][0] == before, "invalid journal transition")
        if code == Op.HALT:
            _check(pc > l, "HALT bypasses latch")
            continue
        if code == Op.EXIT_IF:
            _check(h <= pc < l and op.target == l and not journal, "exit bypasses cleanup")
        if code in _FORWARD:
            _check(not any(skipped.code in (Op.BARRIER, Op.COMMIT, Op.REPAIR)
                           for skipped in ops[pc+1:op.target]), "branch skips mandatory cleanup")
        defined = defined.union(i + 1 for i, source in enumerate(producers) if source == pc)
        successors = [] if code == Op.JUMP else [pc + 1]
        if code in _FORWARD:
            successors.append(op.target)
        for target in successors:
            _check(not (pc < h < target or h <= pc < l < target), "branch bypasses loop boundary")
            prev_j, prev_p, prev_s = incoming.get(target, (journal, defined, init_scratch))
            _check(prev_j == journal, "incompatible journal join")
            incoming[target] = journal, prev_p & defined, prev_s & init_scratch


def verify_step_outcome(plan):
    """Prove one unconditional writer of the complete journal header per trip."""
    ops = unpack_flat_tape(plan.tape, n_ops=plan.n_ops)
    _check(plan.phases and plan.header_pc == 0 and plan.latch_pc == len(ops)-2
           and all(op.code in _PHASES | {Op.NOOP, Op.BARRIER} for op in ops[:-2]),
           "WHILE requires a fixed sequence of bound phases")
    _check(plan.phases[0].slots[plan.journal_slot].nbytes >= 16, "undersized StepOutcome")
    writers = []
    for op in ops[:-2]:
        if op.code not in _PHASES:
            continue
        phase = plan.phases[op.phase]
        for epoch in phase.epochs:
            for launch in epoch.ops:
                for b in launch.bindings:
                    if b.access == AccessMode.READ:
                        continue
                    if b.slot_id == plan.journal_slot:
                        _check(b.access == AccessMode.WRITE and not b.byte_offset and not b.spans
                               and (not b.nbytes or b.nbytes >= 16), "partial StepOutcome")
                        writers.append((launch.op_id, b.arg_index))
                    else:
                        _check(phase.slots[b.slot_id].storage == StorageClass.SCRATCH_TEMP,
                               "WHILE body cannot publish committed data before the latch")
    _check(len(writers) == 1 and writers[0][0] == plan.step_outcome_producer,
           "missing or ambiguous StepOutcome producer")
    return writers[0]


def lower_schedule_tape(plan: LoopPlan, *, profile=None,
                        representation=ControlCarrier.HOST_LOOP) -> DeviceLoopPlan:
    verify_loop_plan(plan, profile=profile)
    policies = {p.cache_policy for p in plan.phases}
    _check(len(policies) <= 1, "inconsistent phase cache policies")
    policy = next(iter(policies), "default")
    if isinstance(representation, RepresentationPlan):
        validate_representation_plan(representation)
        _check(representation.regime.bindings_digest == plan.binding_digest, "binding mismatch")
        choice = representation.choices[representation.selected_index]
        policy = resolve_cache_policy(choice.cache_policy, representation.backend)
        phases = tuple(with_cache_policy(p, policy, backend=representation.backend, profile=profile)
                       for p in plan.phases)
        binding = (phases[0].plan_digest if len(phases) == 1
                   else digest_json(tuple(p.plan_digest for p in phases))) if phases else plan.binding_digest
        plan = replace(plan, phases=phases, binding_digest=binding)
        representation = choice.control_carrier
        if representation in (ControlCarrier.CTA_TAPE_GLOBAL, ControlCarrier.CTA_TAPE_CONST):
            _check(valid_cta_tape(choice), "invalid CTA tape geometry")
    carrier = ControlCarrier(representation)
    producer = verify_step_outcome(plan) if carrier == ControlCarrier.COND_GRAPH else None
    _check(carrier != ControlCarrier.COOP_TAPE, "unsupported cooperative tape")
    if carrier in (ControlCarrier.CTA_TAPE_GLOBAL, ControlCarrier.CTA_TAPE_CONST):
        _check(not plan.phases, "CTA interpreter only supports built-in phases")
    fingerprint = profile.key.fingerprint_sha256() if profile is not None else "cpu-reference"
    tape_digest = sha256(plan.tape).hexdigest()
    identity = (plan.abi, fingerprint, carrier.name, tape_digest, plan.n_ops, plan.max_iters,
                plan.control_slot, plan.journal_slot, plan.result_slot, plan.binding_digest,
                tuple(p.plan_digest for p in plan.phases), plan.predicate_producers)
    if policy != "default":
        identity += (policy,)
    if plan.step_outcome_producer is not None:
        identity += (plan.step_outcome_producer,)
    return DeviceLoopPlan(plan, carrier, fingerprint, tape_digest, digest_json(identity), policy, producer)


def execution_offers(demand: RepresentationDemand, layout: LayoutOffer) -> tuple[ExecOffer, ...]:
    """No measured execution receipt in Phase A. Preserve the incumbent."""
    demand.to_dict()
    layout.to_dict()
    return ()


def production_checksum(status, iterations, committed_rows, emitted_tokens, pending_token):
    return fnv1a_u32_words((status, iterations, len(committed_rows), len(emitted_tokens),
                            pending_token, *committed_rows, *emitted_tokens))


def f1b_plan(max_iters):
    ops = (TapeOp(Op.GEMV), TapeOp(Op.NORM), TapeOp(Op.SKIP_IF, 4), TapeOp(Op.RESCUE),
           TapeOp(Op.BRANCH_BACK, limit=max_iters), TapeOp(Op.HALT))
    return LoopPlan(pack_flat_tape(ops), len(ops), (), 0, 4, max_iters, 0, 1, 2, "f1b")


@dataclass(frozen=True, slots=True)
class TapeResult:
    words: tuple[int, ...]
    iters: int
    taken: int

    @property
    def checksum(self):
        return f1b_tape_checksum(self.words, self.iters, self.taken)


_MASK = 0xffffffff


def _mix(x):
    x = (x ^ (x << 13)) & _MASK
    x ^= x >> 17
    return (x ^ (x << 5)) & _MASK


def interpret_tape(plan: LoopPlan, *, requested=None, early_exit=False, seed=0x651acf28):
    """F1B plus a built-in transactional phase (propose GEMV, verify norm)."""
    verify_loop_plan(plan)
    _check(not plan.phases, "external phases require backend bindings")
    ops = unpack_flat_tape(plan.tape, n_ops=plan.n_ops)
    count = plan.max_iters if requested is None else requested
    _check(type(count) is int and count >= 0, "invalid requested count")
    count = min(count, plan.max_iters)
    if early_exit:
        count = min(count, {4: 2, 16: 7}.get(plan.max_iters, 19))
    x = tuple(_mix((seed + i) * 1664525 + 1013904223) for i in range(256))
    pc = iters = taken = 0
    journal = None
    exiting = False
    predicates = {}
    if count == 0:
        return TapeResult(x, 0, 0)
    for _ in range(plan.fuel):
        op = ops[pc]
        code = Op(op.code)
        pred = predicates[op.pred] if op.pred else x[0] & 1
        next_pc = pc + 1
        if code in (Op.GEMV, Op.RUN, Op.PROPOSE):
            values = []
            for i, v in enumerate(x):
                w = (iters + 1) * 0x9e3779b9 + i * 0x85ebca6b
                dot = v * (w | 1) + x[(i + 37) & 255] * (w ^ 0xc2b2ae35)
                values.append(_mix(dot ^ (w + 1013904223)))
            if code == Op.PROPOSE:
                journal = tuple(values)
            else:
                x = tuple(values)
        elif code in (Op.NORM, Op.VERIFY):
            src = journal if code == Op.VERIFY else x
            energy = sum(v * v for v in src) & _MASK
            result = tuple(((v >> (1 + (energy >> 29))) + _mix(energy ^ (i * 0x27d4eb2d)))
                           & _MASK for i, v in enumerate(src))
            if code == Op.VERIFY:
                journal = result
            else:
                x = result
        elif code == Op.COMMIT:
            x = journal
        elif code == Op.REPAIR:
            journal = None
        elif code == Op.RESCUE:
            x = tuple(_mix(v * 1664525 + 1013904223 + i) for i, v in enumerate(x))
            taken += 1
        elif code == Op.JUMP or (code == Op.SKIP_IF and not pred) or (code == Op.BR_TRUE and pred):
            next_pc = op.target
        elif code == Op.EXIT_IF and pred:
            exiting, next_pc = True, op.target
        elif code == Op.BRANCH_BACK:
            iters += 1
            if not exiting and iters < min(count, op.limit):
                next_pc = op.target
        elif code == Op.HALT:
            return TapeResult(x, iters, taken)
        for i, source in enumerate(plan.predicate_producers, 1):
            if source == pc:
                predicates[i] = x[0] & 1
        pc = next_pc
    raise RuntimeError("tape instruction fuel exhausted")
