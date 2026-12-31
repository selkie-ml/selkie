"""Immutable control, launch and byte-effect descriptors shared by tape passes."""
from dataclasses import dataclass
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
                and type(proof.cutoff) is int and 1 <= proof.cutoff <= 8
                and len(proof.run_length_owners) == n and n > proof.cutoff
                and all(type(owner) is int and owner == int(length > proof.cutoff)
                        for length, owner in enumerate(proof.run_length_owners, 1)),
                "invalid runtime classification proof")
        return
    if proof.cutoff is None and not any(witness):
        require(all(owner in ids for owner in proof.element_owners)
                and len(set(proof.element_owners)) >= 2,
                "vacuous or incomplete partition ownership")
        return
    require(type(proof.cutoff) is int and 1 <= proof.cutoff <= 8 and len(ids) == 2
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
    if proof.cutoff is None:
        first = (lo - proof.base_offset) // proof.grain_bytes
        stop = (hi - proof.base_offset) // proof.grain_bytes
        return partition[1] in proof.element_owners[first:stop]
    return True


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


@dataclass(frozen=True, slots=True)
class BoundedConditional:
    kind: Literal["IF", "WHILE"]
    first_row: int
    max_iters: int
    counter_slot: int

    def trip_count(self, rcb: RoundControlBlock) -> int:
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
