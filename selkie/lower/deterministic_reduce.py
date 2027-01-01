"""Fixed logical row tiles and a bucket-independent FP32 reduction tree."""
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..contracts import require
from ..ir import AccessMode
from ..numcheck.oracle import ulp_distance
from .execution_ir import BarrierKind, StorageClass


@dataclass(frozen=True, slots=True)
class CanonicalMTreeSpec:
    leaf_m: int = 128
    arity: int = 2
    acc_dtype: str = "f32"

    def __post_init__(self):
        self.validate()

    def validate(self):
        require(type(self.leaf_m) is int and self.leaf_m > 0, "invalid leaf_m")
        require(type(self.arity) is int and self.arity >= 2
                and self.arity & (self.arity - 1) == 0, "arity must be a power of two >= 2")
        require(type(self.acc_dtype) is str and self.acc_dtype == "f32",
                "canonical reduction requires f32")


def canonicalize_signed_zero_f32(arr):
    return np.asarray(np.asarray(arr, dtype=np.float32) + np.float32(0.0))


def _check_extent(full_m, active_m):
    require(type(full_m) is int and type(active_m) is int and 0 <= active_m <= full_m,
            "expected 0 <= active_m <= full_m")


def mask_inactive_rows(arr, active_m, axis=0):
    """Select zero before arithmetic, even when inactive storage contains NaNs."""
    arr = np.asarray(arr, dtype=np.float32)
    require(type(axis) is int and -arr.ndim <= axis < arr.ndim, "invalid row axis")
    _check_extent(arr.shape[axis], active_m)
    shape = [1] * arr.ndim
    shape[axis] = arr.shape[axis]
    mask = np.arange(arr.shape[axis]).reshape(shape) < active_m
    return np.where(mask, arr, np.float32(0.0))


def _bits(arr):
    return np.asarray(arr, dtype=np.float32).view(np.uint32)


def is_zero_ulp_equal_f32(a, b) -> bool:
    return np.array_equal(_bits(a), _bits(b))


def max_ulp_diff_f32(a, b) -> int:
    """Numerical ULP distance. Raw equality separately preserves zero signs."""
    left, right = np.asarray(a, np.float32), np.asarray(b, np.float32)
    require(left.shape == right.shape, "shape mismatch in ULP comparison")
    return ulp_distance(left, right)


@dataclass(frozen=True, slots=True)
class LeafTileDescriptor:
    leaf_idx: int
    row_start: int
    row_stop: int
    active_stop: int
    out_slot: int
    worker_id: int
    access: AccessMode = AccessMode.WRITE
    storage_class: ClassVar[StorageClass] = StorageClass.SCRATCH_TEMP


@dataclass(frozen=True, slots=True)
class TreeMergeNode:
    level: int
    node_idx: int
    child_slots: tuple[int, ...]
    out_slot: int
    access: AccessMode = AccessMode.WRITE
    storage_class: ClassVar[StorageClass] = StorageClass.SCRATCH_TEMP


@dataclass(frozen=True, slots=True)
class CanonicalMTreeSchedule:
    """Leaves are indexed by logical tile. Only dispatch follows leaf_order."""
    spec: CanonicalMTreeSpec
    full_m: int
    active_m: int
    split_factor: int
    leaf_order: tuple[int, ...]
    leaves: tuple[LeafTileDescriptor, ...]
    merge_levels: tuple[tuple[TreeMergeNode, ...], ...]
    level_barriers: tuple[BarrierKind, ...]
    output_slot: int | None


def _permutation(n, order, seed=0):
    require(order is None or type(order) in (str, tuple), "invalid leaf order")
    if order is None or order == "forward":
        return tuple(range(n))
    if order == "reversed":
        return tuple(reversed(range(n)))
    if order == "shuffled":
        require(type(seed) is int and seed >= 0, "invalid shuffle seed")
        return tuple(np.random.default_rng(seed).permutation(n).tolist())
    require(type(order) is tuple and len(order) == n and all(type(i) is int for i in order)
            and set(order) == set(range(n)), "invalid leaf permutation")
    return order


def build_canonical_m_tree_schedule(full_m, active_m, *, spec=CanonicalMTreeSpec(),
                                    split_factor=1, leaf_order=None):
    _check_extent(full_m, active_m)
    require(type(spec) is CanonicalMTreeSpec, "invalid reduction spec")
    require(type(split_factor) is int and split_factor > 0, "invalid split_factor")
    n = (full_m + spec.leaf_m - 1) // spec.leaf_m
    order = _permutation(n, leaf_order)
    workers = {i: rank % split_factor for rank, i in enumerate(order)}
    leaves = []
    for i in range(n):
        start = i * spec.leaf_m
        stop = min(start + spec.leaf_m, full_m)
        leaves.append(LeafTileDescriptor(i, start, stop, max(start, min(stop, active_m)),
                                         i, workers[i]))

    # Each level owns a fresh contiguous range, including pass-through nodes.
    slots = tuple(range(n))
    levels = []
    next_slot = n
    while len(slots) > 1:
        nodes = tuple(TreeMergeNode(len(levels), j, slots[k:k + spec.arity], next_slot + j)
                      for j, k in enumerate(range(0, len(slots), spec.arity)))
        levels.append(nodes)
        slots = tuple(node.out_slot for node in nodes)
        next_slot += len(nodes)
    return CanonicalMTreeSchedule(spec, full_m, active_m, split_factor, order, tuple(leaves),
                                  tuple(levels), (BarrierKind.DEVICE_RAW,) * len(levels),
                                  slots[0] if slots else None)


def verify_canonical_m_tree_schedule(schedule, *, spec=None):
    require(type(schedule) is CanonicalMTreeSchedule, "invalid reduction schedule")
    tree = schedule.spec
    require(type(tree) is CanonicalMTreeSpec and (spec is None or tree == spec),
            "unexpected reduction spec")
    tree.validate()
    _check_extent(schedule.full_m, schedule.active_m)
    require(type(schedule.split_factor) is int and schedule.split_factor > 0,
            "invalid split_factor")
    n = (schedule.full_m + tree.leaf_m - 1) // tree.leaf_m
    require(type(schedule.leaves) is tuple and len(schedule.leaves) == n
            and type(schedule.leaf_order) is tuple,
            "invalid leaf coverage or order")
    order = _permutation(n, schedule.leaf_order)
    for rank, i in enumerate(order):
        leaf = schedule.leaves[i]
        start = i * tree.leaf_m
        stop = min(start + tree.leaf_m, schedule.full_m)
        require(type(leaf) is LeafTileDescriptor and all(type(k) is int for k in (
                leaf.leaf_idx, leaf.row_start, leaf.row_stop, leaf.active_stop, leaf.worker_id))
                and leaf.leaf_idx == i
                and (leaf.row_start, leaf.row_stop) == (start, stop)
                and leaf.active_stop == max(start, min(stop, schedule.active_m)),
                "invalid fixed leaf coverage")
        require(leaf.worker_id == rank % schedule.split_factor, "invalid worker assignment")
        require(leaf.access is AccessMode.WRITE and leaf.storage_class is StorageClass.SCRATCH_TEMP
                and type(leaf.out_slot) is int and leaf.out_slot == i,
                "leaves require disjoint canonical scratch writes")

    require(type(schedule.merge_levels) is tuple
            and schedule.level_barriers == (BarrierKind.DEVICE_RAW,) * len(schedule.merge_levels),
            "missing DEVICE_RAW between reduction stages")
    slots = tuple(range(n))
    for level, nodes in enumerate(schedule.merge_levels):
        require(type(nodes) is tuple and len(slots) > 1
                and len(nodes) == (len(slots) + tree.arity - 1) // tree.arity,
                "invalid merge level width")
        outputs = set()
        inputs = set(slots)
        for j, node in enumerate(nodes):
            k = j * tree.arity
            require(type(node) is TreeMergeNode and type(node.child_slots) is tuple
                    and all(type(s) is int for s in node.child_slots)
                    and (node.level, node.node_idx) == (level, j)
                    and node.child_slots == slots[k:k + tree.arity],
                    "expected bottom-up adjacent child slots")
            require(node.access is AccessMode.WRITE and node.storage_class is StorageClass.SCRATCH_TEMP
                    and type(node.out_slot) is int and node.out_slot >= 0
                    and node.out_slot not in inputs and node.out_slot not in outputs,
                    "merges require disjoint scratch writes")
            outputs.add(node.out_slot)
        slots = tuple(node.out_slot for node in nodes)
    require(len(slots) <= 1 and (schedule.output_slot is None if not slots else
            type(schedule.output_slot) is int and schedule.output_slot == slots[0]),
            "incorrect reduction root")


def canonical_m_tree_reduce_leaves_f32(leaves, *, spec=CanonicalMTreeSpec()) -> np.ndarray:
    """Fold each adjacent group left to right. A singleton passes through."""
    require(type(spec) is CanonicalMTreeSpec, "invalid reduction spec")
    with np.errstate(over="ignore", invalid="ignore"):
        level = [canonicalize_signed_zero_f32(leaf) for leaf in leaves]
        require(level and all(x.shape == level[0].shape and np.isfinite(x).all() for x in level),
                "expected nonempty, equal-shaped finite f32 leaves")
        while len(level) > 1:
            merged = []
            for k in range(0, len(level), spec.arity):
                acc = level[k]
                for child in level[k + 1:k + spec.arity]:
                    np.add(acc, child, out=acc)
                require(np.isfinite(acc).all(), "nonfinite f32 merge")
                merged.append(canonicalize_signed_zero_f32(acc))
            level = merged
    return level[0]


def _reduce_rows(values, x, active_m, full_m, spec, split_factor, leaf_order, seed):
    full_m = values.shape[0] if full_m is None else full_m
    _check_extent(full_m, active_m)
    require(full_m <= len(values), "full_m exceeds row buffer")
    require(type(spec) is CanonicalMTreeSpec, "invalid reduction spec")
    if type(leaf_order) is str and leaf_order == "shuffled":
        n = (full_m + spec.leaf_m - 1) // spec.leaf_m
        leaf_order = _permutation(n, leaf_order, seed)
    schedule = build_canonical_m_tree_schedule(full_m, active_m, spec=spec,
                                               split_factor=split_factor, leaf_order=leaf_order)
    verify_canonical_m_tree_schedule(schedule, spec=spec)
    values = mask_inactive_rows(values[:full_m], active_m)
    shape = values.shape[1:]
    if x is not None:
        x = mask_inactive_rows(x[:full_m], active_m)
        shape += x.shape[1:]
        product = np.empty(shape, np.float32)
    if not schedule.leaves:
        return np.zeros(shape, np.float32), schedule
    slots = [None] * len(schedule.leaves)
    with np.errstate(over="ignore", invalid="ignore"):
        for i in schedule.leaf_order:
            tile = schedule.leaves[i]
            acc = np.zeros(shape, np.float32)
            for r in range(tile.row_start, tile.active_stop):
                row = values[r]
                if x is not None:
                    row = np.multiply.outer(row, x[r], out=product)
                np.add(acc, row, out=acc)
            slots[tile.out_slot] = canonicalize_signed_zero_f32(acc)
    return canonical_m_tree_reduce_leaves_f32(slots, spec=spec), schedule


def canonical_m_tree_dw(
    dy, x, *, active_m, full_m=None, spec=CanonicalMTreeSpec(), split_factor=1, leaf_order=None, seed=0,
) -> tuple[np.ndarray, CanonicalMTreeSchedule]:
    """Compute dy.T @ x with sequential FP32 outer products within each tile."""
    dy, x = np.asarray(dy), np.asarray(x)
    require(dy.ndim == x.ndim == 2 and len(dy) == len(x), "expected two matrices with equal M")
    return _reduce_rows(dy, x, active_m, full_m, spec, split_factor, leaf_order, seed)


def canonical_m_tree_sum(
    values, *, active_m, full_m=None, spec=CanonicalMTreeSpec(), split_factor=1, leaf_order=None, seed=0,
) -> tuple[np.ndarray, CanonicalMTreeSchedule]:
    """Sum scalars or tensors over their leading row dimension."""
    values = np.asarray(values)
    require(values.ndim >= 1, "expected a row dimension")
    return _reduce_rows(values, None, active_m, full_m, spec, split_factor, leaf_order, seed)
