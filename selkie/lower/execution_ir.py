"""Immutable control, launch and byte-effect descriptors shared by tape passes."""
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
import struct
from typing import Literal

from ..contracts import require
from ..dsl import WorkWindow
from ..ir import AccessMode, Tcgen05Tile


RCB_SIZE = 256
RCB_ALIGN = 128
RCB_BUFFER_INDEX = 30
MAX_DATA_BINDINGS = 30
RCB_FLAG_COUPLED = 1
RCB_FLAG_LOGITS = 2
RCB_INACTIVE_ANC = -2
RCB_INACTIVE_TOKEN = -1
RCB_STRUCT_FORMAT = "<3Q10I8i8i8I8H20I"
_RCB = struct.Struct(RCB_STRUCT_FORMAT)
assert _RCB.size == RCB_SIZE
_BUCKETS = (1, 4, 8)


def _check_width(name, values, bits, signed=False):
    limit = 1 << (bits - int(signed))
    low = -limit if signed else 0
    require(all(type(x) is int and low <= x < limit for x in values),
            f"{name} outside {bits}-bit integer range")


@dataclass(frozen=True, slots=True)
class RoundControlBlock:
    """Little-endian, pointer-free record bound at buffer index 30."""
    pos: int = 0
    seed: int = 0
    ltw_epoch: int = 0
    active_M: int = 1
    bucket_M: int = 1
    tree_depth: int = 0
    conv_cursor: int = 0
    ring_cursor: int = 0
    kv_span: int = 0
    flash_splits: int = 20
    flags: int = 0
    max_ctx: int = 4096
    _rsv0: int = 0
    tokens: tuple[int, ...] = (RCB_INACTIVE_TOKEN,) * 8
    anc: tuple[int, ...] = (RCB_INACTIVE_ANC,) * 8
    row_pos: tuple[int, ...] = (0,) * 8
    tree_mask: tuple[int, ...] = (0,) * 8

    def __post_init__(self):
        _check_width("pos/seed/ltw_epoch", (self.pos, self.seed, self.ltw_epoch), 64)
        _check_width("RCB scalars", (self.active_M, self.bucket_M, self.tree_depth,
                     self.conv_cursor, self.ring_cursor, self.kv_span, self.flash_splits,
                     self.flags, self.max_ctx, self._rsv0), 32)
        require(self.bucket_M in _BUCKETS and 1 <= self.active_M <= self.bucket_M,
                "invalid active_M or bucket_M")
        require(self.ring_cursor < 1024 and self.max_ctx > 0, "invalid ring_cursor or max_ctx")
        for name, bits, signed in (("tokens", 32, True), ("anc", 32, True),
                                   ("row_pos", 32, False), ("tree_mask", 16, False)):
            values = getattr(self, name)
            require(type(values) is tuple and len(values) == 8, f"{name} requires eight rows")
            _check_width(name, values, bits, signed)
        require(all(x == RCB_INACTIVE_TOKEN for x in self.tokens[self.active_M:]),
                "invalid inactive token")
        require(all(x == RCB_INACTIVE_ANC for x in self.anc[self.active_M:]),
                "invalid inactive ancestor")

    def pack(self) -> bytes:
        return _RCB.pack(self.pos, self.seed, self.ltw_epoch, self.active_M, self.bucket_M,
                         self.tree_depth, self.conv_cursor, self.ring_cursor, self.kv_span,
                         self.flash_splits, self.flags, self.max_ctx, self._rsv0, *self.tokens,
                         *self.anc, *self.row_pos, *self.tree_mask, *((0,) * 20))

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "RoundControlBlock":
        require(isinstance(data, (bytes, bytearray, memoryview))
                and memoryview(data).nbytes == RCB_SIZE, "RCB must be exactly 256 bytes")
        values = _RCB.unpack(bytes(data))
        require(not any(values[45:]), "nonzero RCB padding")
        return cls(*values[:13], values[13:21], values[21:29], values[29:37], values[37:45])


def make_rcb(*, pos=0, active_M=1, bucket_M=1, tokens=(), anc=(), row_pos=(), tree_mask=(),
             **scalars) -> RoundControlBlock:
    """Accept short row vectors and discard stale data outside the active prefix."""
    require(type(pos) is int and type(active_M) is int and 1 <= active_M <= 8,
            "invalid pos or active_M")

    def padded(rows, fill):
        values = tuple(rows)
        require(len(values) <= 8, "RCB vector exceeds eight rows")
        prefix = values[:active_M]
        return prefix + (fill,) * (8 - len(prefix))

    cursor = pos & 1023
    require(scalars.setdefault("ring_cursor", cursor) == cursor, "ring_cursor disagrees with pos")
    return RoundControlBlock(pos=pos, active_M=active_M, bucket_M=bucket_M,
                             tokens=padded(tokens, RCB_INACTIVE_TOKEN),
                             anc=padded(anc, RCB_INACTIVE_ANC), row_pos=padded(row_pos, 0),
                             tree_mask=padded(tree_mask, 0), **scalars)


class StorageClass(Enum):
    WEIGHT_RO = 0
    EPISODE_RW = 1
    SCRATCH_TEMP = 2
    LTW_SLAB = 3
    CTRL_IO = 4


class BarrierKind(Enum):
    NONE = 0
    EXEC_WAR = 1
    DEVICE_RAW = 2
    BLIT_TO_DISPATCH = 3
    PDL_OVERLAP = 4


class GridPolicy(Enum):
    """Runtime grid overrides. DEFAULT preserves the legacy runner's name hints."""
    DEFAULT = "default"
    FIXED = "fixed"
    FLASH_SPLITS_X = "flash_splits_x"
    BOUNDED_ACTIVE_M_X = "bounded_active_m_x"
    BOUNDED_ACTIVE_M_Y = "bounded_active_m_y"
    BOUNDED_BMA_GROUPS_Y = "bounded_bma_groups_y"


@dataclass(frozen=True, slots=True)
class BufferSlot:
    slot_id: int
    name: str
    storage: StorageClass
    nbytes: int
    align: int = 128
    dtype: str = "uint8"
    shape: tuple[int, ...] = ()
    wipe_on_exit: bool = True


@dataclass(frozen=True, slots=True)
class ByteSpan:
    """Sub-binding half-open byte effect [lo, hi) relative to binding.byte_offset."""
    lo: int
    hi: int
    access: AccessMode
    partition: tuple[str, int] | None = None


@dataclass(frozen=True, slots=True)
class BufferBinding:
    """A zero length covers the slot tail, except for a single LTW counter line."""
    arg_index: int
    slot_id: int
    byte_offset: int
    access: AccessMode
    nbytes: int = 0
    spans: tuple[ByteSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class PartitionProof:
    """Verified disjoint-ownership certificate for overlapping partitioned ByteSpan effects."""
    domain: str
    slot_id: int
    base_offset: int
    nbytes: int
    grain_bytes: int
    partition_ids: tuple[int, ...]
    element_owners: tuple[int, ...]
    source_op_id: str = ""
    cutoff: int | None = None
    route_experts: tuple[int, ...] = ()
    run_starts: tuple[int, ...] = ()
    run_lengths: tuple[int, ...] = ()
    inverse_perm: tuple[int, ...] = ()
    run_experts: tuple[int, ...] = ()
    # For a runtime classifier, prove the predicate for every possible
    # nonempty run length instead of predicting any particular row's owner.
    run_length_owners: tuple[int, ...] = ()


def _name(value):
    return type(value) is str and bool(value.strip())


def _positive(value):
    return type(value) is int and value > 0


def _valid_partition(partition):
    return partition is None or (
        type(partition) is tuple and len(partition) == 2 and _name(partition[0])
        and type(partition[1]) is int and partition[1] >= 0)


def expand_binding_effects(
    slot: BufferSlot, binding: BufferBinding,
) -> tuple[tuple[int, int, AccessMode, tuple[str, int] | None], ...]:
    """Resolve a single argument to checked, absolute half-open byte intervals."""
    require(type(binding) is BufferBinding and type(binding.access) is AccessMode
            and type(binding.spans) is tuple, "invalid binding or spans")
    offset, length = binding.byte_offset, binding.nbytes
    require(type(offset) is int and 0 <= offset < slot.nbytes, "invalid binding offset")
    require(type(length) is int and 0 <= length <= slot.nbytes - offset,
            "invalid binding nbytes")
    slab = slot.storage is StorageClass.LTW_SLAB
    if slab and binding.access is AccessMode.ATOMIC_ADD:
        bound = offset + (length or 128)
        require(offset % 128 == bound % 128 == 0 and bound <= slot.nbytes,
                "invalid size, unaligned or out-of-bounds LTW counter")
    else:
        bound = offset + length if length else slot.nbytes
    if not binding.spans:
        return ((offset, bound, binding.access, None),)

    effects = []
    for span in binding.spans:
        require(type(span) is ByteSpan and type(span.lo) is int and type(span.hi) is int
                and 0 <= span.lo < span.hi and type(span.access) is AccessMode,
                "invalid byte span")
        start, end = offset + span.lo, offset + span.hi
        require(end <= bound, "byte span outside binding")
        require(slot.storage is not StorageClass.WEIGHT_RO or span.access is AccessMode.READ,
                "write to read-only weight")
        require(binding.access is AccessMode.WRITE or span.access is AccessMode.READ
                or span.access is binding.access, "span exceeds binding access")
        if slab and span.access is AccessMode.ATOMIC_ADD:
            require(start % 128 == end % 128 == 0, "unaligned LTW counter span")
        require(_valid_partition(span.partition), "invalid span partition")
        effects.append((start, end, span.access, span.partition))
    return tuple(effects)


def verify_partition_proof(
    proof: PartitionProof, slot: BufferSlot, *, line_bytes: int = 128,
    prior_op_ids: set[str] | frozenset[str] | None = None,
) -> None:
    """Check line-aligned exclusive ownership and any route classification witness."""
    require(type(proof) is PartitionProof and _name(proof.domain)
            and type(slot) is BufferSlot and type(slot.slot_id) is int and _positive(slot.nbytes)
            and type(proof.slot_id) is int and 0 <= proof.slot_id == slot.slot_id,
            "invalid partition domain or slot")
    require(type(proof.base_offset) is int and proof.base_offset >= 0
            and _positive(proof.nbytes) and proof.base_offset + proof.nbytes <= slot.nbytes
            and _positive(proof.grain_bytes) and proof.nbytes % proof.grain_bytes == 0
            and _positive(line_bytes) and proof.base_offset % line_bytes == 0
            and proof.grain_bytes % line_bytes == 0, "invalid partition bounds or alignment")
    require(type(proof.partition_ids) is tuple and len(proof.partition_ids) >= 2
            and all(type(i) is int and i >= 0 for i in proof.partition_ids),
            "invalid partition IDs")
    ids = set(proof.partition_ids)
    n = proof.nbytes // proof.grain_bytes
    require(type(proof.run_length_owners) is tuple, "invalid run length proof")
    require(len(ids) == len(proof.partition_ids) and type(proof.element_owners) is tuple
            and len(proof.element_owners) == (0 if proof.run_length_owners else n)
            and all(type(i) is int and (i == -1 or i in ids) for i in proof.element_owners),
            "duplicate partition ID or invalid element ownership")
    require(prior_op_ids is None or type(prior_op_ids) in (set, frozenset),
            "expected prior operation ID set")
    require(type(proof.source_op_id) is str and (not proof.source_op_id or (
        _name(proof.source_op_id) and prior_op_ids is not None and proof.source_op_id in prior_op_ids)),
        "partition producer must precede use")

    witness = (proof.route_experts, proof.run_starts, proof.run_lengths,
               proof.inverse_perm, proof.run_experts)
    require(all(type(xs) is tuple and all(type(i) is int and i >= 0 for i in xs)
                for xs in witness), "invalid classification witness")
    if proof.run_length_owners:
        # The producer partitions the rows into contiguous runs. Both
        # consumers use that same classification, including the final tail.
        require(proof.source_op_id and not any(witness) and proof.partition_ids == (0, 1)
                and type(proof.cutoff) is int and 1 <= proof.cutoff <= 16
                and len(proof.run_length_owners) == n and n >= 1
                and all(type(owner) is int and owner == int(length > proof.cutoff)
                        for length, owner in enumerate(proof.run_length_owners, 1)),
                "invalid runtime classification proof")
        return
    if proof.cutoff is None and not any(witness):
        require(all(owner in ids for owner in proof.element_owners)
                and len(set(proof.element_owners)) >= 2,
                "vacuous or incomplete partition ownership")
        return
    require(type(proof.cutoff) is int and 1 <= proof.cutoff <= 16 and len(ids) == 2
            and len(proof.route_experts) == len(proof.inverse_perm) == n
            and len(set(proof.inverse_perm)) == n and max(proof.inverse_perm) < n
            and len(proof.run_starts) == len(proof.run_lengths) == len(proof.run_experts) >= 1,
            "invalid classification cutoff, permutation or run count")
    cursor = 0
    owners = {}
    seen_experts = set()
    for start, length, expert in zip(proof.run_starts, proof.run_lengths, proof.run_experts):
        require(start == cursor and length > 0 and start + length <= n
                and expert not in seen_experts,
                "invalid or non-maximal classification run bounds")
        seen_experts.add(expert)
        cursor += length
        large = length > proof.cutoff
        for pos in range(start, cursor):
            route = proof.inverse_perm[pos]
            owner = proof.element_owners[route]
            require(proof.route_experts[route] == expert and owner != -1
                    and owners.setdefault(large, owner) == owner,
                    "inconsistent classification expert or owner")
    require(cursor == n and len(set(owners.values())) == len(owners),
            "incomplete or overlapping classification")


def _span_partition_certified(slot_id, lo, hi, partition, proofs):
    if partition is None or not _valid_partition(partition):
        return False
    proof = proofs.get((partition[0], slot_id))
    if not (proof is not None and partition[1] in proof.partition_ids
            and proof.base_offset <= lo < hi <= proof.base_offset + proof.nbytes
            and (lo - proof.base_offset) % proof.grain_bytes == 0
            and (hi - proof.base_offset) % proof.grain_bytes == 0):
        return False
    if proof.run_length_owners:
        return False
    first = (lo - proof.base_offset) // proof.grain_bytes
    stop = (hi - proof.base_offset) // proof.grain_bytes
    owners = proof.element_owners
    return first < stop <= len(owners) and all(owners[i] == partition[1] for i in range(first, stop))


def _disjoint_by_proof(slot_id, lo1, hi1, p1, lo2, hi2, p2, proofs):
    return (p1 is not None and p2 is not None and p1[0] == p2[0] and p1[1] != p2[1]
            and _span_partition_certified(slot_id, lo1, hi1, p1, proofs)
            and _span_partition_certified(slot_id, lo2, hi2, p2, proofs))


@dataclass(frozen=True, slots=True)
class CudaResources:
    arch: str
    static_smem: int
    dynamic_smem: int
    tile: Tcgen05Tile | None = None


@dataclass(frozen=True)
class BoundedConditional:
    kind: Literal["IF", "WHILE"]
    first_row: int
    max_iters: int
    counter_slot: int
    predicate: Literal["rcb_active_m", "device_counter"] = "rcb_active_m"

    def __post_init__(self):
        # Static isolation requires exactly the serialized fields in instance
        # storage. Inherit the default from the class, with no extra slot.
        require(type(self.predicate) is str and self.predicate in ("rcb_active_m", "device_counter"),
                "invalid conditional predicate")
        if self.predicate == "rcb_active_m":
            object.__delattr__(self, "predicate")

    def __getattribute__(self, name):
        # ExecutionPlan serializes fields(instance). Keep its four-field wire
        # format for legacy predicates, while fields(type) retains the full ABI.
        value = object.__getattribute__(self, name)
        if name == "__dataclass_fields__" and "predicate" not in vars(self):
            return {k: v for k, v in value.items() if k != "predicate"}
        return value

    def __repr__(self):
        # Graph cache keys include the descriptor repr.
        args = ", ".join(f"{f.name}={getattr(self, f.name)!r}" for f in fields(self))
        return f"BoundedConditional({args})"

    def __getstate__(self):
        return [getattr(self, f.name) for f in fields(self)]

    def __setstate__(self, state):
        self.__init__(*state)

    def trip_count(self, rcb: RoundControlBlock) -> int:
        require(type(self.predicate) is str and self.predicate in ("rcb_active_m", "device_counter"),
                "invalid conditional predicate")
        if self.predicate == "device_counter":
            return self.max_iters
        require(type(rcb) is RoundControlBlock, "expected trusted round controls")
        return min(self.max_iters, max(0, rcb.active_M - self.first_row))


@dataclass(frozen=True, slots=True)
class KernelArtifactRef:
    kernel_id: str
    entry_name: str
    source_key: str
    msl_source: str = ""
    support_icb: bool = True
    required_threads: tuple[int, int, int] = (0, 0, 0)
    max_buffers: int = 31
    # Runtime classification contracts, supplied by the trusted MSL emitter.
    classify_cutoff: int | None = None
    run_owner: int | None = None
    cuda: CudaResources | None = None


@dataclass(frozen=True, slots=True)
class LaunchNode:
    op_id: str
    kernel_id: str
    grid: tuple[int, int, int]
    threads: tuple[int, int, int]
    tg_mem_bytes: int
    bindings: tuple[BufferBinding, ...]
    uses_rcb: bool = True
    pdl_overlap: bool = False
    contention_relief: bool = False
    dispatch_threads: bool = False
    tg_mem_index: int = 0
    grid_policy: GridPolicy = GridPolicy.DEFAULT
    work_window: WorkWindow | None = None
    conditional: BoundedConditional | None = None


@dataclass(frozen=True, slots=True)
class FillNode:
    op_id: str
    slot_id: int
    offset: int
    nbytes: int
    value: int = 0
    work_window: WorkWindow | None = None


@dataclass(frozen=True, slots=True)
class CopyNode:
    op_id: str
    src_slot: int
    src_off: int
    dst_slot: int
    dst_off: int
    nbytes: int
    work_window: WorkWindow | None = None


@dataclass(frozen=True, slots=True)
class EpochStep:
    epoch_id: int
    concurrent: bool
    pre_barrier: BarrierKind
    barrier_slots: tuple[int, ...]
    ops: tuple[LaunchNode | FillNode | CopyNode, ...]
    partition_proofs: tuple[PartitionProof, ...] = ()


def _interval_lookup(intervals):
    """Index a union without merging the original, independently retired accesses."""
    starts, ends = [], []
    for lo, hi in sorted(intervals):
        if ends and lo <= ends[-1]:
            ends[-1] = max(hi, ends[-1])
        else:
            starts.append(lo)
            ends.append(hi)

    def overlaps(lo, hi):
        i = bisect_left(starts, hi)
        return i > 0 and lo < ends[i - 1]

    return overlaps


_ADDRESS_SPACE = 1 << 64


def _byte_ranges(node, lo, hi, value=None, left=0, right=_ADDRESS_SPACE):
    """Query (None) or assign a half-open interval in a sparse 64-bit radix tree.

    Uniform subtrees are booleans. An overwrite retires a covered subtree in
    one operation, and only the two boundary paths can require descent.
    """
    if type(node) is bool and (value is None or node is value):
        return node
    if lo <= left and right <= hi:
        return True if value is None else value
    a, b = (node, node) if type(node) is bool else node
    mid = (left + right) // 2
    if value is None:
        return ((lo < mid and _byte_ranges(a, lo, hi, None, left, mid))
                or (hi > mid and _byte_ranges(b, lo, hi, None, mid, right)))
    if lo < mid:
        a = _byte_ranges(a, lo, hi, value, left, mid)
    if hi > mid:
        b = _byte_ranges(b, lo, hi, value, mid, right)
    return a if a is b else (a, b)


class _Ranges(list):
    """Keep the common ascending, disjoint staging ranges searchable."""
    ordered = True
    indexed = 0
    tree = False

    def append(self, interval):
        if self and interval[0] < self[-1][1]:
            self.ordered = False
        super().append(interval)

    def extend(self, intervals):
        for interval in intervals:
            self.append(interval)

    def overlaps(self, lo, hi):
        if not self.ordered:
            # Broadcast readers in a wide wave often bind the same bytes.
            # A hit on the latest binding needs no index construction.
            if self and lo < self[-1][1] and self[-1][0] < hi:
                return True
            # Avoid paying for an index on small lists or never-queried stages.
            if len(self) <= 16:
                return any(lo < end and start < hi for start, end in self)
            for i in range(self.indexed, len(self)):
                if not i or self[i] != self[i - 1]:
                    self.tree = _byte_ranges(self.tree, *self[i], True)
            self.indexed = len(self)
            return _byte_ranges(self.tree, lo, hi)
        i = bisect_left(self, (hi,))
        return i > 0 and lo < self[i - 1][1]


class BufferEffects:
    """Half-open byte intervals for one operation, epoch or outstanding stage."""

    def __init__(self):
        self.reads: dict[int, list[tuple[int, int]]] = {}
        self.writes: dict[int, list[tuple[int, int]]] = {}

    def add_binding(self, slot: BufferSlot, binding: BufferBinding, *, expanded=None):
        for start, end, mode, part in expand_binding_effects(slot, binding):
            ranges = self.reads if mode is AccessMode.READ else self.writes
            ranges.setdefault(slot.slot_id, []).append((start, end))
            if expanded is not None:
                expanded.append((slot.slot_id, start, end, mode, part))

    def extend(self, other):
        for target, source in ((self.reads, other.reads), (self.writes, other.writes)):
            for slot, intervals in source.items():
                target.setdefault(slot, _Ranges()).extend(intervals)

    def remap(self, backing):
        """Merge checked logical intervals by allocation, preserving access mode."""
        if not backing:
            return self
        result = BufferEffects()
        for target, source in ((result.reads, self.reads), (result.writes, self.writes)):
            for slot, intervals in source.items():
                target.setdefault(backing.get(slot, slot), _Ranges()).extend(intervals)
        return result

    def hazards(self, prior):
        """Return slots with outstanding write and read hazards respectively."""
        def intersects(left, right):
            if len(left) > len(right):
                left, right = right, left
            if isinstance(right, _Ranges):
                return any(right.overlaps(lo, hi) for lo, hi in left)
            if len(left) == 1:
                lo, hi = left[0]
                return any(lo < end and start < hi for start, end in right)
            overlaps = _interval_lookup(left)
            return any(overlaps(lo, hi) for lo, hi in right)

        def overlap(current, previous):
            return {slot for slot in current.keys() & previous.keys()
                    if intersects(current[slot], previous[slot])}

        return (overlap(self.reads, prior.writes) | overlap(self.writes, prior.writes),
                overlap(self.writes, prior.reads))

    def retire_overlapping(self, consumer):
        """Retire only outstanding intervals that actually conflict with consumer."""
        def prune(outstanding, accessed):
            for slot in list(outstanding.keys() & accessed.keys()):
                overlaps = _interval_lookup(accessed[slot])
                kept = [(start, end) for start, end in outstanding[slot]
                        if not overlaps(start, end)]
                if kept:
                    outstanding[slot] = kept
                else:
                    del outstanding[slot]

        all_accessed = BufferEffects()
        all_accessed.extend(consumer)
        combined = {slot: all_accessed.reads.get(slot, []) + all_accessed.writes.get(slot, [])
                    for slot in all_accessed.reads.keys() | all_accessed.writes.keys()}
        prune(self.writes, combined)
        prune(self.reads, consumer.writes)


@dataclass(frozen=True, slots=True)
class RuntimePair:
    """The two full-domain writes justified by one visible classifier."""
    epoch_id: int
    source_op_id: str
    domain: str
    slot_id: int
    writers: tuple[str, str]
    lo: int
    hi: int

    def check_scope(self, epoch_id, proofs):
        proof = proofs.get((self.domain, self.slot_id))
        require(self.epoch_id == epoch_id and proof is not None and proof.run_length_owners
                and self.source_op_id == proof.source_op_id and self.lo == proof.base_offset
                and self.hi == self.lo + proof.nbytes, "stale runtime authorization")

    def matches(self, op_id, slot_id, lo, hi, mode, part):
        return (mode is AccessMode.WRITE and part is not None and _valid_partition(part)
                and part[0] == self.domain
                and slot_id == self.slot_id and lo == self.lo and hi == self.hi
                and part[1] in (0, 1) and self.writers[part[1]] == op_id)


def _partition_slot(slots, slot_id):
    require(type(slot_id) is int and slot_id >= 0
            and (slot_id in slots if isinstance(slots, Mapping) else slot_id < len(slots)),
            "invalid slot index")
    return slots[slot_id]


def epoch_partition_proofs(slots, epoch, *, line_bytes=128, prior_op_ids=None):
    require(type(epoch.partition_proofs) is tuple, "expected partition proof tuple")
    proofs = {}
    for proof in epoch.partition_proofs:
        require(type(proof) is PartitionProof, "invalid partition proof")
        verify_partition_proof(proof, _partition_slot(slots, proof.slot_id), line_bytes=line_bytes,
                               prior_op_ids=prior_op_ids)
        key = proof.domain, proof.slot_id
        require(key not in proofs, "duplicate partition proof")
        proofs[key] = proof
    return proofs


def _backing_proofs(proofs, backing):
    """Index certified domains by allocation without extending their logical scope."""
    if not backing or not proofs:
        return proofs
    result = {}
    for (domain, slot), proof in proofs.items():
        key = domain, backing.get(slot, slot)
        require(key not in result, "duplicate partition proof on aliased slots")
        result[key] = proof
    return result


class RuntimeOwners:
    """Track producer visibility and the lifetime of classified run metadata."""

    def __init__(self, slots, kernels, line_bytes=128, *, rcb_slot=None, backing=None):
        self.slots = slots
        self.kernels = kernels if isinstance(kernels, Mapping) else {k.kernel_id: k for k in kernels}
        self.line_bytes = line_bytes
        self.rcb_slot = rcb_slot
        self.backing = backing
        self.pending_compute = set()
        self.pending_blit = set()
        self.visible = set()
        self.classifiers = {}
        self.proofs = {}

    def step(self, epoch: EpochStep) -> frozenset[RuntimePair]:
        """Advance in tape order. Authorizations apply only to this epoch."""
        require(type(epoch) is EpochStep and epoch.ops, "invalid or empty epoch")
        compute = type(epoch.ops[0]) is LaunchNode
        if compute:
            if epoch.pre_barrier is BarrierKind.BLIT_TO_DISPATCH:
                self.visible.update(self.pending_blit)
                self.pending_blit.clear()
            if epoch.pre_barrier in (BarrierKind.DEVICE_RAW, BarrierKind.BLIT_TO_DISPATCH):
                self.visible.update(self.pending_compute)
                self.pending_compute.clear()
        pending = self.pending_compute if compute else self.pending_blit
        classifier = False
        for op in epoch.ops:
            require(_name(op.op_id) and op.op_id not in self.visible
                    and op.op_id not in self.pending_compute and op.op_id not in self.pending_blit,
                    "invalid or duplicate operation")
            pending.add(op.op_id)
            if compute:
                require(type(op) is LaunchNode and _name(op.kernel_id) and op.kernel_id in self.kernels,
                        "unknown launch kernel")
                classifier |= self.kernels[op.kernel_id].classify_cutoff is not None
            else:
                require(type(op) in (FillNode, CopyNode), "mixed blit and launch epoch")
        self.proofs = epoch_partition_proofs(self.slots, epoch, line_bytes=self.line_bytes,
                                             prior_op_ids=self.visible)
        self.backing_proofs = _backing_proofs(self.proofs, self.backing)
        runtime = {key: p for key, p in self.proofs.items() if p.run_length_owners}
        if not (runtime or self.classifiers or classifier):
            return frozenset()

        writes = BufferEffects()
        launches = []
        for op in epoch.ops:
            if type(op) is LaunchNode:
                current = BufferEffects()
                spans = []
                for binding in op.bindings:
                    current.add_binding(_partition_slot(self.slots, binding.slot_id), binding,
                                        expanded=spans)
                if op.uses_rcb and self.rcb_slot is not None:
                    current.add_binding(self.slots[self.rcb_slot],
                                        BufferBinding(RCB_BUFFER_INDEX, self.rcb_slot, 0, AccessMode.READ))
                launches.append((op, current, spans))
                for slot, ranges in current.writes.items():
                    writes.writes.setdefault(slot, []).extend(ranges)
            else:
                slot, lo = (op.slot_id, op.offset) if type(op) is FillNode else (op.dst_slot, op.dst_off)
                writes.writes.setdefault(slot, []).append((lo, lo + op.nbytes))

        # Invalidate on writes to any input or output, including a clobber
        # by a sibling of the two masked writers.
        writes = writes.remap(self.backing)
        for slot, (_, _, _, classified) in tuple(self.classifiers.items()):
            if any(writes.hazards(classified)):
                del self.classifiers[slot]
        for op, current, _ in launches:
            kernel = self.kernels[op.kernel_id]
            cutoff = kernel.classify_cutoff
            if cutoff is not None:
                require(type(cutoff) is int and 1 <= cutoff <= 16 and kernel.run_owner is None
                        and op.conditional is None
                        and not epoch.concurrent and len(epoch.ops) == 1 and current.reads and current.writes,
                        "expected a serial run classifier")
                # Check writer provenance on the original slot, but invalidate
                # the classifier on writes through any alias of its inputs or outputs.
                classified = current.remap(self.backing)
                for slot in current.writes:
                    self.classifiers[slot] = op.op_id, cutoff, current, classified

        pairs = set()
        for key, proof in runtime.items():
            require(compute and epoch.concurrent and self.classifiers.get(proof.slot_id, ())[:2]
                    == (proof.source_op_id, proof.cutoff), "missing or stale runtime classifier")
            classified = self.classifiers[proof.slot_id][2]
            writers = {}
            for op, current, spans in launches:
                for slot, lo, hi, mode, tag in spans:
                    if tag is None or (tag[0], slot) != key:
                        continue
                    owner = self.kernels[op.kernel_id].run_owner
                    require(type(owner) is int and owner == tag[1] and owner not in writers
                            and slot in current.hazards(classified)[0]
                            and mode is AccessMode.WRITE and lo == proof.base_offset
                            and hi == lo + proof.nbytes, "wrong runtime partition writer")
                    writers[owner] = op.op_id
            require(set(writers) == set(proof.partition_ids) and writers[0] != writers[1],
                    "incomplete runtime partition")
            pairs.add(RuntimePair(epoch.epoch_id, proof.source_op_id, proof.domain, proof.slot_id,
                                  (writers[0], writers[1]), proof.base_offset,
                                  proof.base_offset + proof.nbytes))
        return frozenset(pairs)
